"""Lightweight local web server and REST API for yt-frames + video-search."""

from __future__ import annotations

from dataclasses import asdict
from email.parser import BytesParser
from email.policy import default as email_default_policy
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
from pathlib import Path
import re
import tempfile
import threading
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
import webbrowser

from PIL import Image, UnidentifiedImageError

from video_search.embedder import MODEL_PRESETS, MultimodalEmbedder
from video_search.index import (
    IMAGE_EXTENSIONS,
    FrameIndex,
    SearchResponse,
    index_frames,
    search_frames,
)
from yt_frames.extractor import extract_frames
from yt_frames.youtube import parse_duration, probe_video, validate_youtube_url

STATIC_DIR = Path(__file__).resolve().parent / "static"
_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
MAX_JSON_BYTES = 64 * 1024
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_QUERY_CHARS = 300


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


def _needs_extract(target_dir: Path, duration: str | int | float | None) -> bool:
    manifest_path = target_dir / "manifest.json"
    if not manifest_path.is_file():
        return True
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not manifest.get("frames"):
            return True
        req_dur = parse_duration(duration)
        ext_dur = float(manifest.get("extracted_duration_s") or 0.0)
        total_dur = manifest.get("total_duration_s")
        if req_dur is None:
            return total_dur is not None and (float(total_dur) - ext_dur) > 2.0
        return req_dur > ext_dur + 1.5
    except Exception:
        return True


def parse_multipart_form(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """Parse multipart/form-data payload using stdlib email parser (Python 3.13 compatible)."""
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + body
    msg = BytesParser(policy=email_default_policy).parsebytes(raw_msg)
    if not msg.is_multipart():
        raise ValueError("Request body is not valid multipart/form-data")

    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            files[name] = (Path(filename).name, payload)
        else:
            charset = part.get_content_charset() or "utf-8"
            fields[name] = payload.decode(charset, errors="replace")
    return fields, files


def _validate_image_bytes(payload: bytes) -> None:
    """Verify uploaded bytes represent a valid image (rejects fake extensions/corrupt files)."""
    if not payload:
        raise ValueError("Uploaded image is empty.")
    try:
        with Image.open(io.BytesIO(payload)) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("Invalid or corrupted image file.") from exc


def _validate_top_k(raw_k: Any) -> int | None:
    if raw_k in (None, "", 0, "0"):
        return None
    k = int(raw_k)
    if k < 1 or k > 500:
        raise ValueError("top_k must be between 1 and 500.")
    return k


def _validate_max_height(raw_h: Any) -> int:
    h = int(raw_h or 144)
    if h < 144 or h > 2160:
        raise ValueError("max_height must be between 144 and 2160.")
    return h


def _validate_query_text(raw_query: Any) -> str:
    query = str(raw_query or "").strip()
    if not query:
        raise ValueError("Search text is required.")
    if len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"Search text is too long (max {MAX_QUERY_CHARS} characters).")
    return query


def _safe_child_dir(root: Path, child_name: str) -> Path:
    """Resolve an existing direct child directory under root without allowing path traversal."""
    if not child_name or "/" in child_name or "\\" in child_name or child_name in {".", ".."}:
        raise ValueError(f"Invalid video folder name: {child_name!r}")
    candidate = (root / child_name).resolve()
    root_resolved = root.resolve()
    if candidate.parent != root_resolved or not candidate.is_dir():
        raise FileNotFoundError(f"Frames folder not found: {child_name}")
    return candidate


def _safe_child_dir_or_new(root: Path, child_name: str) -> Path:
    """Resolve a direct child directory under root (creating if needed) safely."""
    if not child_name or "/" in child_name or "\\" in child_name or child_name in {".", ".."}:
        raise ValueError(f"Invalid video folder name: {child_name!r}")
    candidate = (root / child_name).resolve()
    if candidate.parent != root.resolve():
        raise ValueError(f"Invalid video folder name: {child_name!r}")
    return candidate


def _list_video_folders(frames_root: Path) -> list[dict[str, Any]]:
    if not frames_root.is_dir():
        return []

    items: list[dict[str, Any]] = []
    for folder in sorted(frames_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not folder.is_dir() or folder.name.startswith("."):
            continue

        manifest_path = folder / "manifest.json"
        meta: dict[str, Any] = {}
        frame_count = 0
        sample_file: str | None = None

        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                meta = manifest
                frames_list = manifest.get("frames") or []
                frame_count = len(frames_list)
                if frames_list:
                    sample_file = frames_list[0].get("file")
            except Exception:
                pass
        else:
            imgs = sorted(
                p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            frame_count = len(imgs)
            sample_file = imgs[0].name if imgs else None

        if frame_count == 0:
            continue

        indexed = FrameIndex.exists(folder)
        index_model: str | None = None
        if indexed:
            try:
                idx_meta = json.loads(
                    (FrameIndex.index_dir_for(folder) / "metadata.json").read_text(encoding="utf-8")
                )
                index_model = idx_meta.get("model")
            except Exception:
                pass

        items.append(
            {
                "video_id": folder.name,
                "title": meta.get("title") or folder.name,
                "source_url": meta.get("source_url"),
                "duration_s": meta.get("extracted_duration_s") or meta.get("total_duration_s"),
                "resolution": meta.get("resolution"),
                "frame_count": frame_count,
                "indexed": indexed,
                "index_model": index_model,
                "sample_url": f"/media/{folder.name}/{sample_file}" if sample_file else None,
            }
        )
    return items


def _serialize_search_response(video_id: str, resp: SearchResponse) -> dict[str, Any]:
    return {
        "video_id": video_id,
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
                "best_image_url": f"/media/{video_id}/{s.best_frame.file}",
                "youtube_url_at_start": s.youtube_url_at_start,
            }
            for s in resp.spans
        ],
        "hits": [
            {
                **{k: v for k, v in asdict(h).items() if k != "frame_path"},
                "image_url": f"/media/{video_id}/{h.file}",
            }
            for h in resp.hits
        ],
    }


class WebAppState:
    """Thread-safe shared state caching ONNX embedders across requests."""

    def __init__(self, frames_root: Path, embedders: dict[str, Any] | None = None) -> None:
        self.frames_root = frames_root.resolve()
        self.frames_root.mkdir(parents=True, exist_ok=True)
        self._embedders: dict[str, Any] = dict(embedders or {})
        self._lock = threading.Lock()

    def get_embedder(self, model: str) -> Any:
        key = model.strip().lower()
        with self._lock:
            if key not in self._embedders:
                self._embedders[key] = MultimodalEmbedder(model=key)
            return self._embedders[key]


class VideoSearchHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving static UI, media frames, and JSON API."""

    def __init__(self, *args, state: WebAppState, **kwargs) -> None:
        self.state = state
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        if length < 0:
            raise ValueError("Invalid Content-Length header.")
        if length > max_bytes:
            raise ValueError(f"Request payload too large (max {max_bytes // (1024 * 1024)} MB).")
        return self.rfile.read(length) if length > 0 else b""

    def _read_json(self) -> dict[str, Any]:
        body = self._read_body(max_bytes=MAX_JSON_BYTES)
        if not body:
            return {}
        data = json.loads(body.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object.")
        return data

    def do_GET(self) -> None:  # noqa: N802
        path = unquote(self.path.split("?", 1)[0])

        if path == "/api/videos":
            self._send_json(
                HTTPStatus.OK,
                {
                    "frames_root": str(self.state.frames_root),
                    "models": sorted(MODEL_PRESETS),
                    "videos": _list_video_folders(self.state.frames_root),
                },
            )
            return

        if path.startswith("/media/"):
            parts = path[len("/media/") :].split("/", 1)
            if len(parts) != 2 or not parts[1]:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Invalid media path"})
                return
            vid, filename = parts
            try:
                folder = _safe_child_dir(self.state.frames_root, vid)
                target = (folder / filename).resolve()
                if target.parent != folder or not target.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Frame not found"})
                    return
                if target.suffix.lower() not in IMAGE_EXTENSIONS:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden file type"})
                    return
                ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                self._send_bytes(HTTPStatus.OK, ctype, target.read_bytes())
            except (ValueError, FileNotFoundError) as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            return

        # Static assets
        rel = "index.html" if path == "/" else path.lstrip("/")
        if "/" in rel or "\\" in rel:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return
        asset = (STATIC_DIR / rel).resolve()
        if asset.parent != STATIC_DIR.resolve() or not asset.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return
        ctype = mimetypes.guess_type(asset.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype == "application/javascript":
            ctype = f"{ctype}; charset=utf-8"
        self._send_bytes(HTTPStatus.OK, ctype, asset.read_bytes())

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        try:
            if path == "/api/ask":
                ctype = self.headers.get("Content-Type") or ""
                if "multipart/form-data" in ctype:
                    fields, files = parse_multipart_form(ctype, self._read_body())
                    url = validate_youtube_url(str(fields.get("url") or ""))
                    duration = fields.get("duration") or "full"
                    parse_duration(duration)
                    max_height = _validate_max_height(fields.get("max_height"))
                    model = str(fields.get("model") or "siglip2")
                    top_k = _validate_top_k(fields.get("top_k", "12"))
                    if "file" not in files:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Image file is required."})
                        return
                    filename, payload = files["file"]
                    _validate_image_bytes(payload)
                    vid = _infer_youtube_id(url) or probe_video(url, max_height=max_height).video_id
                    target_dir = _safe_child_dir_or_new(self.state.frames_root, vid)
                    if _needs_extract(target_dir, duration):
                        extract_frames(
                            url=url,
                            duration=duration,
                            max_height=max_height,
                            output_dir=target_dir,
                            overwrite=True,
                        )
                    suffix = Path(filename).suffix.lower()
                    if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}:
                        suffix = ".jpg"
                    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                        tmp.write(payload)
                        tmp_path = Path(tmp.name)
                    try:
                        embedder = self.state.get_embedder(model)
                        resp = search_frames(
                            target_dir,
                            image=tmp_path,
                            model=model,
                            top_k=top_k,
                            embedder=embedder,
                        )
                    finally:
                        tmp_path.unlink(missing_ok=True)
                    self._send_json(HTTPStatus.OK, _serialize_search_response(vid, resp))
                    return

                data = self._read_json()
                url = validate_youtube_url(str(data.get("url") or ""))
                duration = data.get("duration") or "full"
                parse_duration(duration)
                max_height = _validate_max_height(data.get("max_height"))
                model = str(data.get("model") or "siglip2")
                top_k = _validate_top_k(data.get("top_k", 12))
                frame_file = str(data.get("frame_file") or "").strip()
                query = _validate_query_text(data.get("query")) if not frame_file else ""

                vid = _infer_youtube_id(url) or probe_video(url, max_height=max_height).video_id
                target_dir = _safe_child_dir_or_new(self.state.frames_root, vid)
                if _needs_extract(target_dir, duration):
                    extract_frames(
                        url=url,
                        duration=duration,
                        max_height=max_height,
                        output_dir=target_dir,
                        overwrite=True,
                    )
                embedder = self.state.get_embedder(model)
                if frame_file:
                    ref_path = (target_dir / frame_file).resolve()
                    if ref_path.parent != target_dir or not ref_path.is_file():
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Reference frame not found."})
                        return
                    resp = search_frames(
                        target_dir,
                        image=ref_path,
                        model=model,
                        top_k=top_k,
                        embedder=embedder,
                    )
                else:
                    resp = search_frames(
                        target_dir,
                        text=query,
                        model=model,
                        top_k=top_k,
                        embedder=embedder,
                    )
                self._send_json(HTTPStatus.OK, _serialize_search_response(vid, resp))
                return

            if path == "/api/extract":
                data = self._read_json()
                url = validate_youtube_url(str(data.get("url") or ""))
                duration = data.get("duration") or "full"
                parse_duration(duration)
                start = data.get("start") or None
                max_height = _validate_max_height(data.get("max_height"))
                model = str(data.get("model") or "siglip2")

                info = probe_video(url, max_height=max_height)
                target_dir = _safe_child_dir_or_new(self.state.frames_root, info.video_id)
                res = extract_frames(
                    url=url,
                    duration=duration,
                    start=start,
                    max_height=max_height,
                    output_dir=target_dir,
                    overwrite=True,
                )
                embedder = self.state.get_embedder(model)
                index_frames(res.output_dir, embedder=embedder, model=model, rebuild=True)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "video_id": res.video_id,
                        "title": res.title,
                        "frame_count": res.frame_count,
                        "elapsed_s": res.elapsed_s,
                        "mode": res.mode,
                    },
                )
                return

            if path == "/api/index":
                data = self._read_json()
                vid = str(data.get("video_id") or "")
                model = str(data.get("model") or "siglip2")
                rebuild = bool(data.get("rebuild", False))
                folder = _safe_child_dir(self.state.frames_root, vid)
                embedder = self.state.get_embedder(model)
                idx = index_frames(folder, embedder=embedder, model=model, rebuild=rebuild)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "video_id": vid,
                        "frame_count": len(idx.frames),
                        "model": idx.model,
                    },
                )
                return

            if path == "/api/search/text":
                data = self._read_json()
                vid = str(data.get("video_id") or "")
                query = _validate_query_text(data.get("query"))
                model = str(data.get("model") or "siglip2")
                top_k = _validate_top_k(data.get("top_k", 12))
                min_score = float(data["min_score"]) if data.get("min_score") not in (None, "") else None
                folder = _safe_child_dir(self.state.frames_root, vid)
                embedder = self.state.get_embedder(model)
                resp = search_frames(
                    folder,
                    text=query,
                    model=model,
                    top_k=top_k,
                    min_score=min_score,
                    embedder=embedder,
                )
                self._send_json(HTTPStatus.OK, _serialize_search_response(vid, resp))
                return

            if path == "/api/search/image":
                ctype = self.headers.get("Content-Type") or ""
                if "multipart/form-data" in ctype:
                    fields, files = parse_multipart_form(ctype, self._read_body())
                    vid = str(fields.get("video_id") or "")
                    model = str(fields.get("model") or "siglip2")
                    top_k = _validate_top_k(fields.get("top_k", "12"))
                    min_score = (
                        float(fields["min_score"])
                        if fields.get("min_score") not in (None, "")
                        else None
                    )
                    if "file" not in files:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Image file is required."})
                        return
                    filename, payload = files["file"]
                    _validate_image_bytes(payload)
                    folder = _safe_child_dir(self.state.frames_root, vid)
                    embedder = self.state.get_embedder(model)
                    suffix = Path(filename).suffix.lower()
                    if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}:
                        suffix = ".jpg"
                    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                        tmp.write(payload)
                        tmp_path = Path(tmp.name)
                    try:
                        resp = search_frames(
                            folder,
                            image=tmp_path,
                            model=model,
                            top_k=top_k,
                            min_score=min_score,
                            embedder=embedder,
                        )
                    finally:
                        tmp_path.unlink(missing_ok=True)
                    self._send_json(HTTPStatus.OK, _serialize_search_response(vid, resp))
                    return

                data = self._read_json()
                vid = str(data.get("video_id") or "")
                frame_file = str(data.get("frame_file") or "")
                model = str(data.get("model") or "siglip2")
                raw_k = data.get("top_k", 12)
                top_k = None if raw_k in (None, 0, "0") else int(raw_k)
                min_score = float(data["min_score"]) if data.get("min_score") not in (None, "") else None
                folder = _safe_child_dir(self.state.frames_root, vid)
                ref_path = (folder / frame_file).resolve()
                if ref_path.parent != folder or not ref_path.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Reference frame not found."})
                    return
                embedder = self.state.get_embedder(model)
                resp = search_frames(
                    folder,
                    image=ref_path,
                    model=model,
                    top_k=top_k,
                    min_score=min_score,
                    embedder=embedder,
                )
                self._send_json(HTTPStatus.OK, _serialize_search_response(vid, resp))
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown API endpoint"})
        except (ValueError, FileNotFoundError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def create_server(
    frames_root: str | Path = "./frames",
    host: str = "127.0.0.1",
    port: int = 8000,
    embedders: dict[str, Any] | None = None,
) -> ThreadingHTTPServer:
    """Create configured ThreadingHTTPServer for the local Video Search UI."""
    state = WebAppState(Path(frames_root), embedders=embedders)
    handler = partial(VideoSearchHandler, state=state)
    return ThreadingHTTPServer((host, port), handler)


def serve_ui(
    frames_root: str | Path = "./frames",
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = True,
) -> None:
    """Start the local Video Search web UI server."""
    server = create_server(frames_root=frames_root, host=host, port=port)
    url = f"http://{host}:{server.server_port}"
    print(f"[video-search] Web UI running at {url} (frames={Path(frames_root).resolve()})")
    print("[video-search] Press Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
