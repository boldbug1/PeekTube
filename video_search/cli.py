"""Command-line interface for multimodal frame indexing and search."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
import sys
from typing import Sequence
from urllib.parse import parse_qs, urlparse

from video_search.embedder import MODEL_PRESETS
from video_search.index import FrameIndex, SearchResponse, index_frames, search_frames
from video_search.web import serve_ui
from yt_frames.extractor import extract_frames

_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def _infer_youtube_id(url: str) -> str | None:
    text = url.strip()
    if _YT_ID_RE.match(text):
        return text
    parsed = urlparse(text)
    if parsed.netloc in {"youtu.be", "www.youtu.be"}:
        cand = parsed.path.strip("/").split("/")[0]
        return cand if _YT_ID_RE.match(cand) else None
    qs = parse_qs(parsed.query)
    if "v" in qs and _YT_ID_RE.match(qs["v"][0]):
        return qs["v"][0]
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) >= 2 and parts[0] in {"shorts", "embed", "live"} and _YT_ID_RE.match(parts[1]):
        return parts[1]
    return None


def _response_to_dict(resp: SearchResponse) -> dict:
    return {
        "query_type": resp.query_type,
        "query": resp.query,
        "model": resp.model,
        "total_frames": resp.total_frames,
        "elapsed_ms": resp.elapsed_ms,
        "spans": [
            {
                "start_s": s.start_s,
                "end_s": s.end_s,
                "start_timestamp": s.start_timestamp,
                "end_timestamp": s.end_timestamp,
                "peak_score": s.peak_score,
                "mean_score": s.mean_score,
                "frame_count": s.frame_count,
                "best_file": s.best_frame.file,
                "best_frame_path": str(s.best_frame.frame_path),
                "youtube_url_at_start": s.youtube_url_at_start,
            }
            for s in resp.spans
        ],
        "hits": [
            {
                **{k: v for k, v in asdict(h).items() if k != "frame_path"},
                "frame_path": str(h.frame_path),
            }
            for h in resp.hits
        ],
    }


def _print_response(resp: SearchResponse, as_json: bool) -> None:
    if as_json:
        print(json.dumps(_response_to_dict(resp), indent=2))
        return

    print(
        f"[video-search] Query ({resp.query_type}): {resp.query!r} "
        f"| model={resp.model} | searched {resp.total_frames} frames in {resp.elapsed_ms:.1f} ms"
    )
    if not resp.hits:
        print("No matching frames found.")
        return

    print("\nMatched Time Spans:")
    for i, span in enumerate(resp.spans, start=1):
        ts_range = (
            span.start_timestamp
            if span.start_timestamp == span.end_timestamp
            else f"{span.start_timestamp} - {span.end_timestamp}"
        )
        link = f"  {span.youtube_url_at_start}" if span.youtube_url_at_start else ""
        print(
            f"  {i}. [{ts_range}] peak={span.peak_score:.4f} "
            f"({span.frame_count} frame{'s' if span.frame_count != 1 else ''}, "
            f"best={span.best_frame.file}){link}"
        )

    print("\nTop Matching Frames:")
    for hit in resp.hits:
        link = f"  {hit.youtube_url_at_t}" if hit.youtube_url_at_t else ""
        print(
            f"  #{hit.rank:<2} score={hit.score:.4f}  t={hit.timestamp} ({hit.timestamp_s:g}s)  "
            f"file={hit.frame_path}{link}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="video-search",
        description="Index and search extracted video frames using text or image queries.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    model_choices = sorted(MODEL_PRESETS)

    # index
    p_idx = sub.add_parser("index", help="Build or update the embedding index for a frames folder")
    p_idx.add_argument("frames_dir", help="Path to extracted frames directory")
    p_idx.add_argument("--model", choices=model_choices, default="siglip2")
    p_idx.add_argument("--batch-size", type=int, default=32)
    p_idx.add_argument("--rebuild", action="store_true", help="Re-embed all frames from scratch")
    p_idx.add_argument("-q", "--quiet", action="store_true")

    # shared search options
    def add_search_opts(p: argparse.ArgumentParser) -> None:
        p.add_argument("--top-k", type=int, default=10, help="Max frames to return (0 = all)")
        p.add_argument(
            "--min-score",
            type=float,
            default=None,
            help="Minimum cosine similarity score threshold",
        )
        p.add_argument(
            "--merge-gap",
            type=float,
            default=2.0,
            help="Max gap in seconds to merge hits into a scene span (default: 2.0)",
        )
        p.add_argument("--model", choices=model_choices, default="siglip2")
        p.add_argument("--json", action="store_true", help="Emit JSON output")
        p.add_argument("-q", "--quiet", action="store_true")

    # text
    p_txt = sub.add_parser("text", help="Search frames using a natural-language text query")
    p_txt.add_argument("frames_dir", help="Path to extracted frames directory")
    p_txt.add_argument("query", help="Text description to search for (e.g. 'smiling male')")
    add_search_opts(p_txt)

    # image
    p_img = sub.add_parser("image", help="Search frames using a reference image")
    p_img.add_argument("frames_dir", help="Path to extracted frames directory")
    p_img.add_argument("image_path", help="Path to query image")
    add_search_opts(p_img)

    # ask (end-to-end YouTube -> extract -> index -> search)
    p_ask = sub.add_parser(
        "ask",
        help="End-to-end: extract YouTube frames (if needed), index, and search by text or image",
    )
    p_ask.add_argument("url", help="YouTube video URL")
    q_group = p_ask.add_mutually_exclusive_group(required=True)
    q_group.add_argument("-t", "--text", help="Text query (e.g. 'smiling male')")
    q_group.add_argument("-i", "--image", dest="image_path", help="Query image path")
    p_ask.add_argument("-d", "--duration", default="full", help="Duration to extract (default: full)")
    p_ask.add_argument("-s", "--start", default=None, help="Start offset (default: 0)")
    p_ask.add_argument("--max-height", type=int, default=144, help="Max frame height (default: 144)")
    p_ask.add_argument("-o", "--output", default=None, help="Frames directory (default: ./frames/<video_id>)")
    p_ask.add_argument("--reextract", action="store_true", help="Force re-extracting frames")
    p_ask.add_argument("--rebuild", action="store_true", help="Force rebuilding search index")
    add_search_opts(p_ask)

    # ui
    p_ui = sub.add_parser("ui", help="Launch the local web UI for extracting and searching frames")
    p_ui.add_argument("--frames-dir", default="./frames", help="Root frames folder (default: ./frames)")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p_ui.add_argument("--port", type=int, default=8000, help="Port number (default: 8000)")
    p_ui.add_argument("--no-open", action="store_true", help="Do not open browser automatically")
    p_ui.add_argument("-q", "--quiet", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    quiet = getattr(args, "quiet", False)
    progress_cb = None if quiet else (lambda msg: print(f"[video-search] {msg}", file=sys.stderr, flush=True))

    try:
        if args.command == "index":
            idx = index_frames(
                frames_dir=args.frames_dir,
                model=args.model,
                batch_size=args.batch_size,
                rebuild=args.rebuild,
                progress_cb=progress_cb,
            )
            if not args.quiet:
                print(
                    f"[video-search] Indexed {len(idx.frames)} frames ({idx.model}, dim={idx.embeddings.shape[1]}) "
                    f"-> {FrameIndex.index_dir_for(idx.frames_dir)}"
                )
            return 0

        if args.command == "ui":
            serve_ui(
                frames_root=args.frames_dir,
                host=args.host,
                port=args.port,
                open_browser=not args.no_open,
            )
            return 0

        top_k = None if args.top_k == 0 else args.top_k

        if args.command == "text":
            resp = search_frames(
                args.frames_dir,
                text=args.query,
                model=args.model,
                top_k=top_k,
                min_score=args.min_score,
                merge_gap_s=args.merge_gap,
                progress_cb=progress_cb,
            )
            _print_response(resp, as_json=args.json)
            return 0

        if args.command == "image":
            resp = search_frames(
                args.frames_dir,
                image=args.image_path,
                model=args.model,
                top_k=top_k,
                min_score=args.min_score,
                merge_gap_s=args.merge_gap,
                progress_cb=progress_cb,
            )
            _print_response(resp, as_json=args.json)
            return 0

        if args.command == "ask":
            vid = _infer_youtube_id(args.url)
            frames_dir = (
                Path(args.output)
                if args.output is not None
                else (Path.cwd() / "frames" / vid if vid else None)
            )
            if frames_dir is None or args.reextract or not (frames_dir / "manifest.json").is_file():
                ext_res = extract_frames(
                    url=args.url,
                    duration=args.duration,
                    start=args.start,
                    max_height=args.max_height,
                    output_dir=frames_dir,
                    overwrite=args.reextract,
                    progress_cb=progress_cb,
                )
                frames_dir = ext_res.output_dir

            if args.rebuild or not FrameIndex.exists(frames_dir):
                index_frames(
                    frames_dir,
                    model=args.model,
                    rebuild=args.rebuild,
                    progress_cb=progress_cb,
                )

            resp = search_frames(
                frames_dir,
                text=args.text,
                image=args.image_path,
                model=args.model,
                top_k=top_k,
                min_score=args.min_score,
                merge_gap_s=args.merge_gap,
                auto_index=True,
                progress_cb=progress_cb,
            )
            _print_response(resp, as_json=args.json)
            return 0

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 1
