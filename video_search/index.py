"""Persistent NumPy vector index and temporal search over extracted video frames."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Callable

import numpy as np

from video_search.embedder import Embedder, MultimodalEmbedder, l2_normalize
from yt_frames.extractor import format_timestamp_hms

INDEX_DIR_NAME = ".search_index"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True, slots=True)
class IndexedFrame:
    """Metadata stored per indexed video frame."""

    index: int
    timestamp_s: float
    timestamp: str
    file: str


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A single frame matched by a text or image query."""

    rank: int
    score: float
    index: int
    timestamp_s: float
    timestamp: str
    file: str
    frame_path: Path
    youtube_url_at_t: str | None


@dataclass(frozen=True, slots=True)
class TimeSpanHit:
    """Consecutive matching frames merged into a contiguous time range."""

    start_s: float
    end_s: float
    start_timestamp: str
    end_timestamp: str
    peak_score: float
    mean_score: float
    frame_count: int
    best_frame: SearchHit
    youtube_url_at_start: str | None


@dataclass(frozen=True, slots=True)
class SearchResponse:
    """Full search result containing ranked frame hits and merged time spans."""

    query_type: str
    query: str
    model: str
    total_frames: int
    elapsed_ms: float
    hits: list[SearchHit]
    spans: list[TimeSpanHit]


def _load_frame_records(frames_dir: Path) -> tuple[dict, list[IndexedFrame]]:
    """Read frame metadata from manifest.json or fall back to scanning image files."""
    manifest_path = frames_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        records: list[IndexedFrame] = []
        for entry in manifest.get("frames", []):
            file_name = str(entry["file"])
            if (frames_dir / file_name).is_file():
                ts_s = float(entry["timestamp_s"])
                records.append(
                    IndexedFrame(
                        index=int(entry["index"]),
                        timestamp_s=ts_s,
                        timestamp=str(entry.get("timestamp") or format_timestamp_hms(ts_s)),
                        file=file_name,
                    )
                )
        video_meta = {
            "video_id": manifest.get("video_id"),
            "title": manifest.get("title"),
            "source_url": manifest.get("source_url"),
            "interval_s": manifest.get("interval_s", 1.0),
        }
        return video_meta, records

    # Fallback: scan image files directly when no manifest.json is present
    image_files = sorted(
        p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    records = [
        IndexedFrame(
            index=idx + 1,
            timestamp_s=float(idx),
            timestamp=format_timestamp_hms(float(idx)),
            file=path.name,
        )
        for idx, path in enumerate(image_files)
    ]
    return {"video_id": frames_dir.name, "title": frames_dir.name, "source_url": None, "interval_s": 1.0}, records


def _youtube_link_at(source_url: str | None, timestamp_s: float) -> str | None:
    if not source_url:
        return None
    sec = max(0, int(round(timestamp_s)))
    sep = "&" if "?" in source_url else "?"
    return f"{source_url}{sep}t={sec}s"


def merge_hits_into_spans(
    hits: list[SearchHit],
    merge_gap_s: float = 2.0,
    source_url: str | None = None,
) -> list[TimeSpanHit]:
    """Group nearby timestamp hits into contiguous scene spans."""
    if not hits:
        return []

    by_time = sorted(hits, key=lambda h: h.timestamp_s)
    groups: list[list[SearchHit]] = [[by_time[0]]]
    for hit in by_time[1:]:
        if hit.timestamp_s - groups[-1][-1].timestamp_s <= merge_gap_s:
            groups[-1].append(hit)
        else:
            groups.append([hit])

    spans: list[TimeSpanHit] = []
    for group in groups:
        best = max(group, key=lambda h: h.score)
        start_s = group[0].timestamp_s
        end_s = group[-1].timestamp_s
        mean_score = sum(h.score for h in group) / len(group)
        spans.append(
            TimeSpanHit(
                start_s=start_s,
                end_s=end_s,
                start_timestamp=format_timestamp_hms(start_s),
                end_timestamp=format_timestamp_hms(end_s),
                peak_score=best.score,
                mean_score=round(mean_score, 4),
                frame_count=len(group),
                best_frame=best,
                youtube_url_at_start=_youtube_link_at(source_url, start_s),
            )
        )

    spans.sort(key=lambda s: s.peak_score, reverse=True)
    return spans


class FrameIndex:
    """In-directory vector index (`embeddings.npy` + `metadata.json`) for fast frame search."""

    def __init__(
        self,
        frames_dir: Path,
        embeddings: np.ndarray,
        frames: list[IndexedFrame],
        video_meta: dict,
        model: str,
    ) -> None:
        self.frames_dir = frames_dir
        self.embeddings = l2_normalize(embeddings) if len(embeddings) else embeddings
        self.frames = frames
        self.video_meta = video_meta
        self.model = model

    @classmethod
    def index_dir_for(cls, frames_dir: Path) -> Path:
        return frames_dir / INDEX_DIR_NAME

    @classmethod
    def exists(cls, frames_dir: str | Path) -> bool:
        idx_dir = cls.index_dir_for(Path(frames_dir))
        return (idx_dir / "embeddings.npy").is_file() and (idx_dir / "metadata.json").is_file()

    @classmethod
    def load(cls, frames_dir: str | Path) -> FrameIndex:
        """Load an existing frame index from disk."""
        root = Path(frames_dir)
        idx_dir = cls.index_dir_for(root)
        emb_path = idx_dir / "embeddings.npy"
        meta_path = idx_dir / "metadata.json"
        if not emb_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(
                f"No search index found in {root}. Run 'video-search index {root}' first."
            )

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        embeddings = np.load(emb_path)
        frames = [IndexedFrame(**f) for f in meta["frames"]]
        return cls(
            frames_dir=root,
            embeddings=embeddings,
            frames=frames,
            video_meta=meta.get("video_meta", {}),
            model=str(meta["model"]),
        )

    def save(self) -> Path:
        """Persist embeddings and frame metadata to `<frames_dir>/.search_index/`."""
        idx_dir = self.index_dir_for(self.frames_dir)
        idx_dir.mkdir(parents=True, exist_ok=True)
        np.save(idx_dir / "embeddings.npy", self.embeddings.astype(np.float32, copy=False))
        meta = {
            "model": self.model,
            "dim": int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 else 0,
            "frame_count": len(self.frames),
            "video_meta": self.video_meta,
            "frames": [asdict(f) for f in self.frames],
        }
        (idx_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return idx_dir

    @classmethod
    def build(
        cls,
        frames_dir: str | Path,
        embedder: Embedder | None = None,
        model: str = "siglip2",
        batch_size: int = 32,
        rebuild: bool = False,
        progress_cb: Callable[[str], None] | None = None,
    ) -> FrameIndex:
        """Build (or incrementally update) the vector index for a frames directory."""
        root = Path(frames_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"Frames directory does not exist: {root}")

        active_embedder = embedder or MultimodalEmbedder(model=model)
        video_meta, records = _load_frame_records(root)
        if not records:
            raise ValueError(f"No extracted frames found in {root}")

        cached_vectors: dict[str, np.ndarray] = {}
        if not rebuild and cls.exists(root):
            existing = cls.load(root)
            if existing.model == active_embedder.model_id and len(existing.frames) == len(existing.embeddings):
                for frame, vec in zip(existing.frames, existing.embeddings):
                    cached_vectors[frame.file] = vec

        missing_records = [r for r in records if r.file not in cached_vectors]
        if progress_cb:
            if not missing_records:
                progress_cb(
                    f"Index already up to date ({len(records)} frames, model={active_embedder.model_id})"
                )
            else:
                progress_cb(
                    f"Embedding {len(missing_records)}/{len(records)} frames with {active_embedder.model_id}..."
                )

        if missing_records:
            new_paths = [root / r.file for r in missing_records]
            new_vecs = active_embedder.embed_images(new_paths, batch_size=batch_size)
            for rec, vec in zip(missing_records, new_vecs):
                cached_vectors[rec.file] = vec

        matrix = np.vstack([cached_vectors[r.file] for r in records]).astype(np.float32)
        index = cls(
            frames_dir=root,
            embeddings=matrix,
            frames=records,
            video_meta=video_meta,
            model=active_embedder.model_id,
        )
        index.save()
        return index

    def _search_vector(
        self,
        query_vec: np.ndarray,
        query_type: str,
        query_label: str,
        top_k: int | None = 10,
        min_score: float | None = None,
        merge_gap_s: float = 2.0,
        elapsed_ms: float = 0.0,
    ) -> SearchResponse:
        if len(self.frames) == 0:
            return SearchResponse(
                query_type=query_type,
                query=query_label,
                model=self.model,
                total_frames=0,
                elapsed_ms=elapsed_ms,
                hits=[],
                spans=[],
            )

        q = l2_normalize(query_vec).reshape(-1)
        scores = self.embeddings @ q

        order = np.argsort(-scores)
        if min_score is not None:
            order = [int(i) for i in order if float(scores[i]) >= min_score]
        else:
            order = [int(i) for i in order]

        if top_k is not None and top_k > 0:
            order = order[:top_k]

        source_url = self.video_meta.get("source_url")
        hits: list[SearchHit] = []
        for rank, row_idx in enumerate(order, start=1):
            rec = self.frames[row_idx]
            hits.append(
                SearchHit(
                    rank=rank,
                    score=round(float(scores[row_idx]), 4),
                    index=rec.index,
                    timestamp_s=rec.timestamp_s,
                    timestamp=rec.timestamp,
                    file=rec.file,
                    frame_path=self.frames_dir / rec.file,
                    youtube_url_at_t=_youtube_link_at(source_url, rec.timestamp_s),
                )
            )

        spans = merge_hits_into_spans(hits, merge_gap_s=merge_gap_s, source_url=source_url)
        return SearchResponse(
            query_type=query_type,
            query=query_label,
            model=self.model,
            total_frames=len(self.frames),
            elapsed_ms=round(elapsed_ms, 2),
            hits=hits,
            spans=spans,
        )

    def search_text(
        self,
        query: str,
        embedder: Embedder | None = None,
        top_k: int | None = 10,
        min_score: float | None = None,
        merge_gap_s: float = 2.0,
    ) -> SearchResponse:
        """Find frames and timestamps matching a natural-language text query."""
        text = query.strip()
        if not text:
            raise ValueError("Text query cannot be empty")
        t0 = time.perf_counter()
        active_embedder = embedder or MultimodalEmbedder(model=self.model)
        q_vec = active_embedder.embed_texts([text])[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return self._search_vector(
            query_vec=q_vec,
            query_type="text",
            query_label=text,
            top_k=top_k,
            min_score=min_score,
            merge_gap_s=merge_gap_s,
            elapsed_ms=elapsed_ms,
        )

    def search_image(
        self,
        image_path: str | Path,
        embedder: Embedder | None = None,
        top_k: int | None = 10,
        min_score: float | None = None,
        merge_gap_s: float = 2.0,
    ) -> SearchResponse:
        """Find frames and timestamps visually similar to a query image."""
        img = Path(image_path)
        if not img.is_file():
            raise FileNotFoundError(f"Query image not found: {img}")
        t0 = time.perf_counter()
        active_embedder = embedder or MultimodalEmbedder(model=self.model)
        q_vec = active_embedder.embed_images([img])[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return self._search_vector(
            query_vec=q_vec,
            query_type="image",
            query_label=str(img),
            top_k=top_k,
            min_score=min_score,
            merge_gap_s=merge_gap_s,
            elapsed_ms=elapsed_ms,
        )


def index_frames(
    frames_dir: str | Path,
    model: str = "siglip2",
    batch_size: int = 32,
    rebuild: bool = False,
    embedder: Embedder | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> FrameIndex:
    """Convenience helper to build or update a frame search index."""
    return FrameIndex.build(
        frames_dir=frames_dir,
        embedder=embedder,
        model=model,
        batch_size=batch_size,
        rebuild=rebuild,
        progress_cb=progress_cb,
    )


def search_frames(
    frames_dir: str | Path,
    *,
    text: str | None = None,
    image: str | Path | None = None,
    model: str = "siglip2",
    top_k: int | None = 10,
    min_score: float | None = None,
    merge_gap_s: float = 2.0,
    auto_index: bool = True,
    embedder: Embedder | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> SearchResponse:
    """Search extracted frames by text or image, auto-indexing if needed."""
    if bool(text) == bool(image):
        raise ValueError("Provide exactly one of 'text' or 'image'.")

    root = Path(frames_dir)
    if auto_index and not FrameIndex.exists(root):
        idx = FrameIndex.build(
            root,
            embedder=embedder,
            model=model,
            progress_cb=progress_cb,
        )
    else:
        idx = FrameIndex.load(root)
        if embedder is None:
            embedder = MultimodalEmbedder(model=idx.model)

    if text is not None:
        return idx.search_text(
            text,
            embedder=embedder,
            top_k=top_k,
            min_score=min_score,
            merge_gap_s=merge_gap_s,
        )
    assert image is not None
    return idx.search_image(
        image,
        embedder=embedder,
        top_k=top_k,
        min_score=min_score,
        merge_gap_s=merge_gap_s,
    )
