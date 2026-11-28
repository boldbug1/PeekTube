"""Unit tests for multimodal frame indexing, temporal span merging, and CLI."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from video_search.cli import main as cli_main
from video_search.embedder import l2_normalize, resolve_preset
from video_search.index import FrameIndex, SearchHit, merge_hits_into_spans, search_frames


class _FakeEmbedder:
    """Deterministic lightweight embedder mapping red/green/blue images & words into 3D."""

    def __init__(self, model_id: str = "fake-clip") -> None:
        self._model_id = model_id
        self.image_calls = 0
        self.text_calls = 0

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed_images(self, image_paths, batch_size: int = 32) -> np.ndarray:
        self.image_calls += len(image_paths)
        vecs = []
        for path in image_paths:
            with Image.open(path) as img:
                rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
                mean_rgb = rgb.mean(axis=(0, 1))
            vecs.append(mean_rgb)
        return l2_normalize(np.vstack(vecs))

    def embed_texts(self, texts) -> np.ndarray:
        self.text_calls += len(texts)
        vecs = []
        for text in texts:
            t = text.lower()
            if "smiling male" in t or "red" in t:
                vecs.append([1.0, 0.0, 0.0])
            elif "car" in t or "green" in t:
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return l2_normalize(np.vstack(vecs))


def _write_color_frame(path: Path, rgb: tuple[int, int, int]) -> None:
    Image.new("RGB", (32, 32), color=rgb).save(path, format="JPEG")


class TestSearchIndex(unittest.TestCase):
    def test_resolve_preset(self) -> None:
        self.assertEqual(resolve_preset("siglip2").dim, 768)
        self.assertEqual(resolve_preset("clip").dim, 512)
        with self.assertRaises(ValueError):
            resolve_preset("unknown-model")

    def test_merge_hits_into_spans(self) -> None:
        hits = [
            SearchHit(1, 0.92, 11, 10.0, "00:00:10", "f10.jpg", Path("f10.jpg"), None),
            SearchHit(2, 0.89, 12, 11.0, "00:00:11", "f11.jpg", Path("f11.jpg"), None),
            SearchHit(3, 0.85, 25, 24.0, "00:00:24", "f24.jpg", Path("f24.jpg"), None),
        ]
        spans = merge_hits_into_spans(hits, merge_gap_s=2.0, source_url="https://youtu.be/abc")
        self.assertEqual(len(spans), 2)
        self.assertEqual((spans[0].start_s, spans[0].end_s), (10.0, 11.0))
        self.assertEqual(spans[0].youtube_url_at_start, "https://youtu.be/abc?t=10s")
        self.assertEqual((spans[1].start_s, spans[1].end_s), (24.0, 24.0))

    def test_build_incremental_and_text_image_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "frames"
            frames_dir.mkdir()
            colors = [
                (10, 10, 250),   # 0s: blue
                (250, 10, 10),   # 1s: red -> matches "smiling male"
                (240, 20, 10),   # 2s: red -> matches "smiling male"
                (10, 250, 10),   # 3s: green -> matches "car"
            ]
            manifest_frames = []
            for idx, color in enumerate(colors, start=1):
                fname = f"frame_{idx:06d}_{idx-1:05d}s.jpg"
                _write_color_frame(frames_dir / fname, color)
                manifest_frames.append(
                    {
                        "index": idx,
                        "timestamp_s": float(idx - 1),
                        "timestamp": f"00:00:0{idx - 1}",
                        "file": fname,
                    }
                )
            (frames_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "video_id": "vid123",
                        "title": "Demo",
                        "source_url": "https://www.youtube.com/watch?v=vid123",
                        "frames": manifest_frames,
                    }
                ),
                encoding="utf-8",
            )

            embedder = _FakeEmbedder()
            idx1 = FrameIndex.build(frames_dir, embedder=embedder)
            self.assertEqual(embedder.image_calls, 4)
            self.assertTrue(FrameIndex.exists(frames_dir))

            # Incremental rebuild should reuse cached embeddings
            idx2 = FrameIndex.build(frames_dir, embedder=embedder)
            self.assertEqual(embedder.image_calls, 4)
            self.assertEqual(len(idx2.frames), 4)

            # Text search for "smiling male" returns 1s and 2s merged into one span
            text_resp = search_frames(
                frames_dir,
                text="smiling male",
                top_k=5,
                min_score=0.8,
                embedder=embedder,
            )
            self.assertEqual([h.timestamp_s for h in text_resp.hits], [1.0, 2.0])
            self.assertEqual(len(text_resp.spans), 1)
            self.assertEqual((text_resp.spans[0].start_s, text_resp.spans[0].end_s), (1.0, 2.0))
            self.assertEqual(
                text_resp.hits[0].youtube_url_at_t,
                "https://www.youtube.com/watch?v=vid123&t=1s",
            )

            # Image search using a green reference image returns 3s
            query_img = Path(tmp) / "query_green.jpg"
            _write_color_frame(query_img, (0, 255, 0))
            img_resp = search_frames(
                frames_dir,
                image=query_img,
                top_k=1,
                embedder=embedder,
            )
            self.assertEqual(img_resp.hits[0].timestamp_s, 3.0)
            self.assertEqual(img_resp.hits[0].file, "frame_000004_00003s.jpg")
            self.assertGreater(img_resp.hits[0].score, 0.99)

            # Loaded index without explicit embedder records its model_id
            loaded = FrameIndex.load(frames_dir)
            self.assertEqual(loaded.model, "fake-clip")
            self.assertEqual(idx1.embeddings.shape, (4, 3))

    def test_cli_json_output_without_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "raw_frames"
            frames_dir.mkdir()
            _write_color_frame(frames_dir / "a.jpg", (255, 0, 0))
            _write_color_frame(frames_dir / "b.jpg", (0, 0, 255))

            embedder = _FakeEmbedder("siglip2")
            FrameIndex.build(frames_dir, embedder=embedder)

            with unittest.mock.patch("video_search.cli.search_frames") as mock_search:
                mock_search.return_value = FrameIndex.load(frames_dir).search_text(
                    "smiling male", embedder=embedder, top_k=1
                )
                rc = cli_main(["text", str(frames_dir), "smiling male", "--json", "-q"])
                self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
