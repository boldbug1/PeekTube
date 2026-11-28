"""Command-line interface for yt-frames."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from yt_frames.extractor import SUPPORTED_FORMATS, extract_frames


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="yt-frames",
        description="Quickly extract 1-second frames from a YouTube video.",
    )
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument(
        "duration_pos",
        nargs="?",
        default=None,
        metavar="duration",
        help="Optional duration: 'full' (default), seconds (e.g. 60), MM:SS, or HH:MM:SS",
    )
    parser.add_argument(
        "-d",
        "--duration",
        dest="duration_flag",
        default=None,
        help="Duration to extract (overrides positional duration; default: full)",
    )
    parser.add_argument(
        "-s",
        "--start",
        default=None,
        help="Start offset in seconds, MM:SS, or HH:MM:SS (default: 0 or URL ?t=)",
    )
    parser.add_argument(
        "-i",
        "--interval",
        type=float,
        default=1.0,
        help="Seconds between extracted frames (default: 1)",
    )
    parser.add_argument(
        "--max-height",
        type=int,
        default=144,
        help="Maximum video height to fetch & decode (default: 144)",
    )
    parser.add_argument(
        "--format",
        dest="image_format",
        choices=sorted(SUPPORTED_FORMATS),
        default="jpg",
        help="Output image format (default: jpg)",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=None,
        help="Number of parallel FFmpeg chunk workers (default: auto)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output directory (default: ./frames/<video_id>)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing frames in output directory",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress messages",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the yt-frames CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    duration = (
        args.duration_flag
        if args.duration_flag is not None
        else (args.duration_pos if args.duration_pos is not None else "full")
    )

    progress_cb = None if args.quiet else (lambda msg: print(f"[yt-frames] {msg}", flush=True))

    try:
        result = extract_frames(
            url=args.url,
            duration=duration,
            start=args.start,
            interval=args.interval,
            max_height=args.max_height,
            image_format=args.image_format,
            workers=args.workers,
            output_dir=args.output,
            overwrite=args.overwrite,
            progress_cb=progress_cb,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not args.quiet:
        fps_rate = result.frame_count / result.elapsed_s if result.elapsed_s > 0 else 0.0
        print(
            f"[yt-frames] Done: {result.frame_count} frames in {result.elapsed_s:.2f}s "
            f"({fps_rate:.1f} frames/s, mode={result.mode}) -> {result.output_dir}"
        )
        print(f"[yt-frames] Manifest: {result.manifest_path}")
    return 0
