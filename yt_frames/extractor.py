"""Fast FFmpeg frame extraction with parallel chunk workers and fallback support."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Callable

from yt_frames.youtube import (
    VideoInfo,
    build_format_selector,
    ensure_binary,
    extract_start_from_url,
    parse_duration,
    parse_timestamp,
    probe_video,
)

SUPPORTED_FORMATS = {"jpg", "webp", "png"}
RANGE_SEEK_PROTOCOLS = {"http", "https"}


@dataclass(frozen=True, slots=True)
class ChunkPlan:
    """A single time-bounded extraction slice."""

    index: int
    start_s: float
    duration_s: float


@dataclass(frozen=True, slots=True)
class FrameEntry:
    """Metadata for a single extracted frame."""

    index: int
    timestamp_s: float
    timestamp: str
    file: str


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Summary and manifest data returned after extraction completes."""

    video_id: str
    title: str
    source_url: str
    output_dir: Path
    manifest_path: Path
    mode: str
    workers_used: int
    start_s: float
    duration_s: float
    interval_s: float
    width: int | None
    height: int | None
    vcodec: str | None
    image_format: str
    frame_count: int
    elapsed_s: float
    frames: list[FrameEntry]


def format_timestamp_hms(seconds: float) -> str:
    """Format seconds as HH:MM:SS (or HH:MM:SS.mmm when fractional)."""
    total_ms = round(seconds * 1000)
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    secs, ms = divmod(rem_ms, 1000)
    if ms == 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def format_ffmpeg_headers(headers: dict[str, str]) -> str:
    """Serialize HTTP headers for FFmpeg's -headers option."""
    if not headers:
        return ""
    return "".join(f"{k}: {v}\r\n" for k, v in headers.items())


def compute_window(
    total_duration: float | None,
    start_s: float,
    duration_s: float | None,
    is_live: bool,
) -> tuple[float, float]:
    """Resolve and clamp the [start_s, start_s + effective_duration] extraction window."""
    if start_s < 0:
        raise ValueError(f"start_s must be >= 0, got {start_s}")
    if is_live and duration_s is None:
        raise ValueError("Livestreams require an explicit duration (cannot use 'full').")
    if total_duration is None and duration_s is None:
        raise ValueError("Video duration is unknown; please specify an explicit duration.")

    if total_duration is not None:
        if start_s >= total_duration:
            raise ValueError(
                f"Start time ({start_s:.2f}s) is at or beyond video duration ({total_duration:.2f}s)."
            )
        remaining = total_duration - start_s
        effective_duration = remaining if duration_s is None else min(duration_s, remaining)
    else:
        effective_duration = float(duration_s)  # type: ignore[arg-type]

    if effective_duration <= 0:
        raise ValueError(f"Effective extraction duration must be > 0, got {effective_duration}")
    return start_s, effective_duration


def choose_worker_count(
    duration_s: float,
    protocol: str,
    requested_workers: int | None,
) -> int:
    """Select an optimal worker count based on stream protocol, duration, and CPU cores."""
    if requested_workers is not None:
        if requested_workers < 1:
            raise ValueError(f"workers must be >= 1, got {requested_workers}")
        if protocol.lower() not in RANGE_SEEK_PROTOCOLS:
            return 1
        return requested_workers

    if protocol.lower() not in RANGE_SEEK_PROTOCOLS:
        return 1
    if duration_s <= 45.0:
        return 1

    cpu_count = os.cpu_count() or 4
    if duration_s <= 180.0:
        return min(4, cpu_count)
    return min(6, cpu_count)


def plan_chunks(
    start_s: float,
    duration_s: float,
    interval_s: float,
    workers: int,
    min_chunk_s: float = 20.0,
) -> list[ChunkPlan]:
    """Split [start_s, start_s + duration_s) into interval-aligned non-overlapping chunks."""
    if workers <= 1 or duration_s < min_chunk_s * 2:
        return [ChunkPlan(index=0, start_s=start_s, duration_s=duration_s)]

    total_units = duration_s / interval_s
    whole_units = int(math.floor(total_units))
    effective_workers = min(workers, max(1, whole_units // max(1, int(min_chunk_s / interval_s))))
    if effective_workers <= 1:
        return [ChunkPlan(index=0, start_s=start_s, duration_s=duration_s)]

    remainder = duration_s - whole_units * interval_s
    base_units, extra_units = divmod(whole_units, effective_workers)

    chunks: list[ChunkPlan] = []
    cursor = start_s
    for idx in range(effective_workers):
        units = base_units + (1 if idx < extra_units else 0)
        chunk_dur = units * interval_s
        if idx == effective_workers - 1 and remainder > 1e-6:
            chunk_dur += remainder
        chunks.append(ChunkPlan(index=idx, start_s=cursor, duration_s=chunk_dur))
        cursor += chunk_dur
    return chunks


def _codec_args_for_format(image_format: str) -> list[str]:
    if image_format == "jpg":
        return ["-q:v", "3"]
    if image_format == "webp":
        return ["-c:v", "libwebp", "-quality", "80"]
    if image_format == "png":
        return ["-compression_level", "3"]
    raise ValueError(f"Unsupported image format: {image_format}")


def _fps_filter_expr(interval_s: float) -> str:
    if abs(interval_s - 1.0) < 1e-9:
        return "fps=1"
    return f"fps=1/{interval_s:g}"


def _run_ffmpeg_slice(
    ffmpeg_bin: str,
    input_source: str,
    output_pattern: Path,
    start_s: float | None,
    duration_s: float | None,
    interval_s: float,
    image_format: str,
    headers_str: str = "",
) -> None:
    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y"]
    if headers_str:
        cmd.extend(["-headers", headers_str])
    if start_s is not None and start_s > 0:
        cmd.extend(["-ss", f"{start_s:.6f}"])
    cmd.extend(["-i", input_source])
    if duration_s is not None:
        cmd.extend(["-t", f"{duration_s:.6f}"])
    cmd.extend(
        [
            "-an",
            "-vf",
            _fps_filter_expr(interval_s),
            *_codec_args_for_format(image_format),
            str(output_pattern),
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"ffmpeg failed (exit {proc.returncode}): {err}")


def _frame_filename(global_index: int, timestamp_s: float, image_format: str) -> str:
    rounded = round(timestamp_s, 3)
    if abs(rounded - round(rounded)) < 1e-6:
        ts_tag = f"{int(round(rounded)):05d}s"
    else:
        ts_tag = f"{rounded:09.3f}s"
    return f"frame_{global_index:06d}_{ts_tag}.{image_format}"


def _prepare_output_dir(output_dir: Path, overwrite: bool, image_format: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = list(output_dir.glob(f"frame_*.{image_format}"))
    if existing and not overwrite:
        raise FileExistsError(
            f"Output directory {output_dir} already contains extracted frames. "
            "Pass overwrite=True (or --overwrite) to replace them."
        )
    if overwrite:
        for file_path in output_dir.glob("frame_*.*"):
            file_path.unlink()
        manifest = output_dir / "manifest.json"
        if manifest.exists():
            manifest.unlink()


def _collect_and_finalize_frames(
    chunk_outputs: list[tuple[ChunkPlan, list[Path]]],
    output_dir: Path,
    interval_s: float,
    image_format: str,
) -> list[FrameEntry]:
    entries: list[FrameEntry] = []
    global_idx = 1

    for chunk, files in sorted(chunk_outputs, key=lambda item: item[0].index):
        for local_idx, src_path in enumerate(files):
            timestamp_s = round(chunk.start_s + local_idx * interval_s, 3)
            target_name = _frame_filename(global_idx, timestamp_s, image_format)
            target_path = output_dir / target_name
            shutil.move(str(src_path), str(target_path))
            entries.append(
                FrameEntry(
                    index=global_idx,
                    timestamp_s=timestamp_s,
                    timestamp=format_timestamp_hms(timestamp_s),
                    file=target_name,
                )
            )
            global_idx += 1

    return entries


def _extract_direct(
    ffmpeg_bin: str,
    info: VideoInfo,
    chunks: list[ChunkPlan],
    temp_dir: Path,
    interval_s: float,
    image_format: str,
    progress_cb: Callable[[str], None] | None,
) -> list[tuple[ChunkPlan, list[Path]]]:
    headers_str = format_ffmpeg_headers(info.http_headers)

    def run_chunk(chunk: ChunkPlan) -> tuple[ChunkPlan, list[Path]]:
        pattern = temp_dir / f"c{chunk.index:03d}_%06d.{image_format}"
        _run_ffmpeg_slice(
            ffmpeg_bin=ffmpeg_bin,
            input_source=info.stream_url,
            output_pattern=pattern,
            start_s=chunk.start_s,
            duration_s=chunk.duration_s,
            interval_s=interval_s,
            image_format=image_format,
            headers_str=headers_str,
        )
        files = sorted(temp_dir.glob(f"c{chunk.index:03d}_*.{image_format}"))
        if progress_cb:
            progress_cb(
                f"Chunk {chunk.index + 1}/{len(chunks)} finished ({len(files)} frames)"
            )
        return chunk, files

    if len(chunks) == 1:
        return [run_chunk(chunks[0])]

    results: list[tuple[ChunkPlan, list[Path]]] = []
    with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        futures = [pool.submit(run_chunk, chunk) for chunk in chunks]
        for fut in as_completed(futures):
            results.append(fut.result())
    return results


def _fallback_download_and_extract(
    ffmpeg_bin: str,
    yt_dlp_bin: str,
    info: VideoInfo,
    start_s: float,
    duration_s: float,
    max_height: int,
    interval_s: float,
    image_format: str,
    temp_dir: Path,
    progress_cb: Callable[[str], None] | None,
) -> list[tuple[ChunkPlan, list[Path]]]:
    if progress_cb:
        progress_cb("Direct stream failed; falling back to yt-dlp section download...")

    selector = build_format_selector(max_height)
    end_s = start_s + duration_s
    dl_dir = temp_dir / "dl"
    dl_dir.mkdir(parents=True, exist_ok=True)
    out_template = str(dl_dir / "clip.%(ext)s")

    used_sections = True
    section_cmd = [
        yt_dlp_bin,
        "--no-playlist",
        "--no-warnings",
        "-f",
        selector,
        "--download-sections",
        f"*{start_s:.3f}-{end_s:.3f}",
        "-o",
        out_template,
        "--",
        info.source_url,
    ]
    proc = subprocess.run(section_cmd, capture_output=True, text=True, check=False)
    downloaded = [p for p in dl_dir.iterdir() if p.is_file() and not p.name.endswith(".part")]

    if proc.returncode != 0 or not downloaded:
        used_sections = False
        for leftover in dl_dir.iterdir():
            leftover.unlink(missing_ok=True)
        full_cmd = [
            yt_dlp_bin,
            "--no-playlist",
            "--no-warnings",
            "-f",
            selector,
            "-o",
            out_template,
            "--",
            info.source_url,
        ]
        proc2 = subprocess.run(full_cmd, capture_output=True, text=True, check=False)
        downloaded = [p for p in dl_dir.iterdir() if p.is_file() and not p.name.endswith(".part")]
        if proc2.returncode != 0 or not downloaded:
            err = (proc2.stderr or proc2.stdout or proc.stderr or proc.stdout).strip()
            raise RuntimeError(f"Fallback yt-dlp download failed: {err}")

    clip_path = downloaded[0]
    pattern = temp_dir / f"fb_%06d.{image_format}"
    _run_ffmpeg_slice(
        ffmpeg_bin=ffmpeg_bin,
        input_source=str(clip_path),
        output_pattern=pattern,
        start_s=None if used_sections else start_s,
        duration_s=duration_s,
        interval_s=interval_s,
        image_format=image_format,
    )
    files = sorted(temp_dir.glob(f"fb_*.{image_format}"))
    chunk = ChunkPlan(index=0, start_s=start_s, duration_s=duration_s)
    return [(chunk, files)]


def extract_frames(
    url: str,
    duration: str | int | float | None = "full",
    start: str | int | float | None = None,
    interval: float = 1.0,
    max_height: int = 144,
    image_format: str = "jpg",
    workers: int | None = None,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
    progress_cb: Callable[[str], None] | None = None,
) -> ExtractionResult:
    """Extract frames at a fixed second interval from a YouTube video."""
    t0 = time.perf_counter()

    fmt = image_format.lower().lstrip(".")
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported format {image_format!r}. Choose from: {sorted(SUPPORTED_FORMATS)}")
    if interval <= 0:
        raise ValueError(f"interval must be > 0, got {interval}")

    ffmpeg_bin = ensure_binary("ffmpeg")
    yt_dlp_bin = ensure_binary("yt-dlp")

    parsed_duration = parse_duration(duration)
    parsed_start = (
        extract_start_from_url(url) if start is None else parse_timestamp(start)
    )

    if progress_cb:
        progress_cb(f"Probing video stream (max {max_height}p)...")
    info = probe_video(url, max_height=max_height)

    eff_start, eff_duration = compute_window(
        total_duration=info.duration,
        start_s=parsed_start,
        duration_s=parsed_duration,
        is_live=info.is_live,
    )

    dest_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path.cwd() / "frames" / info.video_id
    )
    _prepare_output_dir(dest_dir, overwrite=overwrite, image_format=fmt)

    worker_count = choose_worker_count(eff_duration, info.protocol, workers)
    chunks = plan_chunks(eff_start, eff_duration, interval, worker_count)
    mode = "parallel" if len(chunks) > 1 else "single"

    if progress_cb:
        res_label = f"{info.width}x{info.height}" if info.width and info.height else "unknown res"
        progress_cb(
            f"Extracting {eff_duration:.1f}s every {interval:g}s "
            f"[{res_label}, {info.vcodec or 'unknown'}, mode={mode}, workers={len(chunks)}]"
        )

    with tempfile.TemporaryDirectory(prefix="yt_frames_") as tmp:
        tmp_path = Path(tmp)
        try:
            chunk_outputs = _extract_direct(
                ffmpeg_bin=ffmpeg_bin,
                info=info,
                chunks=chunks,
                temp_dir=tmp_path,
                interval_s=interval,
                image_format=fmt,
                progress_cb=progress_cb,
            )
        except Exception:
            for stale in tmp_path.glob(f"*.{fmt}"):
                stale.unlink(missing_ok=True)
            mode = "fallback"
            chunk_outputs = _fallback_download_and_extract(
                ffmpeg_bin=ffmpeg_bin,
                yt_dlp_bin=yt_dlp_bin,
                info=info,
                start_s=eff_start,
                duration_s=eff_duration,
                max_height=max_height,
                interval_s=interval,
                image_format=fmt,
                temp_dir=tmp_path,
                progress_cb=progress_cb,
            )

        frames = _collect_and_finalize_frames(
            chunk_outputs=chunk_outputs,
            output_dir=dest_dir,
            interval_s=interval,
            image_format=fmt,
        )

    elapsed_s = round(time.perf_counter() - t0, 3)
    manifest_path = dest_dir / "manifest.json"
    manifest_payload = {
        "video_id": info.video_id,
        "title": info.title,
        "source_url": info.source_url,
        "total_duration_s": info.duration,
        "extracted_start_s": eff_start,
        "extracted_duration_s": eff_duration,
        "interval_s": interval,
        "resolution": {"width": info.width, "height": info.height},
        "vcodec": info.vcodec,
        "image_format": fmt,
        "mode": mode,
        "workers_used": 1 if mode == "fallback" else len(chunks),
        "elapsed_s": elapsed_s,
        "frame_count": len(frames),
        "frames": [asdict(frame) for frame in frames],
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    return ExtractionResult(
        video_id=info.video_id,
        title=info.title,
        source_url=info.source_url,
        output_dir=dest_dir,
        manifest_path=manifest_path,
        mode=mode,
        workers_used=1 if mode == "fallback" else len(chunks),
        start_s=eff_start,
        duration_s=eff_duration,
        interval_s=interval,
        width=info.width,
        height=info.height,
        vcodec=info.vcodec,
        image_format=fmt,
        frame_count=len(frames),
        elapsed_s=elapsed_s,
        frames=frames,
    )
