"""YouTube metadata probing, URL/duration parsing, and stream resolution via yt-dlp."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import parse_qs, urlparse

_HMS_RE = re.compile(
    r"^(?:(?P<hours>\d+):)?(?P<minutes>\d{1,2}):(?P<seconds>\d{1,2}(?:\.\d+)?)$"
)
_YT_TIME_RE = re.compile(r"(?:(?P<h>\d+)h)?(?:(?P<m>\d+)m)?(?:(?P<s>\d+(?:\.\d+)?)s)?$")
_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}


def validate_youtube_url(url: str) -> str:
    """Validate that a user-supplied URL is an HTTP(S) YouTube link (blocks SSRF/flag injection)."""
    cleaned = url.strip()
    if not cleaned or cleaned.startswith("-"):
        raise ValueError("Please enter a valid YouTube URL.")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("YouTube URL must start with http:// or https://.")
    host = (parsed.hostname or "").lower()
    if host not in _YOUTUBE_HOSTS:
        raise ValueError("Only youtube.com and youtu.be links are supported.")
    if host in {"youtu.be", "www.youtu.be"} and not parsed.path.strip("/"):
        raise ValueError("Incomplete youtu.be link (missing video ID).")
    return cleaned


@dataclass(frozen=True, slots=True)
class VideoInfo:
    """Resolved metadata and direct video stream info for a YouTube video."""

    video_id: str
    title: str
    source_url: str
    duration: float | None
    stream_url: str
    http_headers: dict[str, str]
    protocol: str
    width: int | None
    height: int | None
    vcodec: str | None
    ext: str | None
    is_live: bool


def parse_timestamp(value: str | int | float) -> float:
    """Parse seconds or HH:MM:SS / MM:SS string into non-negative float seconds."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        seconds = float(value)
        if seconds < 0:
            raise ValueError(f"Timestamp must be >= 0, got {value!r}")
        return seconds

    text = str(value).strip()
    if not text:
        raise ValueError("Timestamp cannot be empty")

    # Plain numeric seconds (e.g. "90" or "12.5") or suffix like "90s"
    if text.endswith("s") and text[:-1].replace(".", "", 1).isdigit():
        seconds = float(text[:-1])
        if seconds < 0:
            raise ValueError(f"Timestamp must be >= 0, got {value!r}")
        return seconds

    try:
        seconds = float(text)
    except ValueError:
        seconds = -1.0
    else:
        if seconds < 0:
            raise ValueError(f"Timestamp must be >= 0, got {value!r}")
        return seconds

    match = _HMS_RE.match(text)
    if match:
        hours = int(match.group("hours") or 0)
        minutes = int(match.group("minutes"))
        secs = float(match.group("seconds"))
        if minutes >= 60 or secs >= 60:
            raise ValueError(f"Invalid timestamp component in {value!r}")
        return hours * 3600.0 + minutes * 60.0 + secs

    yt_match = _YT_TIME_RE.fullmatch(text.lower())
    if yt_match and any(yt_match.group(k) is not None for k in ("h", "m", "s")):
        hours = int(yt_match.group("h") or 0)
        minutes = int(yt_match.group("m") or 0)
        secs = float(yt_match.group("s") or 0.0)
        return hours * 3600.0 + minutes * 60.0 + secs

    raise ValueError(
        f"Invalid time format {value!r}. Expected seconds (e.g. 90), MM:SS, or HH:MM:SS."
    )


def parse_duration(value: str | int | float | None) -> float | None:
    """Parse duration into positive float seconds, or None for 'full'."""
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in ("", "full", "all"):
        return None
    seconds = parse_timestamp(value)
    if seconds <= 0:
        raise ValueError(f"Duration must be > 0 (or 'full'), got {value!r}")
    return seconds


def extract_start_from_url(url: str) -> float:
    """Extract optional ?t= or &t= start offset from a YouTube URL."""
    parsed = urlparse(url.strip())
    query = parse_qs(parsed.query)
    raw_t = query.get("t", [None])[0] or query.get("start", [None])[0]
    if not raw_t and parsed.fragment.startswith("t="):
        raw_t = parsed.fragment[2:]
    if not raw_t:
        return 0.0
    try:
        return parse_timestamp(raw_t)
    except ValueError:
        return 0.0


def build_format_selector(max_height: int) -> str:
    """Build yt-dlp format selector favoring fast-decoding video-only H.264."""
    if max_height <= 0:
        raise ValueError(f"max_height must be positive, got {max_height}")
    return (
        f"bv[height<={max_height}][vcodec^=avc1]/"
        f"bv[height<={max_height}]/"
        f"bv*[height<={max_height}]/"
        f"bv*"
    )


def ensure_binary(name: str) -> str:
    """Verify required external CLI tool is available (preferring active Python env)."""
    env_dir = Path(sys.executable).resolve().parent
    for candidate_name in (f"{name}.exe", name):
        candidate = env_dir / candidate_name
        if candidate.is_file():
            return str(candidate)

    resolved = shutil.which(name)
    if not resolved:
        raise RuntimeError(
            f"Required tool '{name}' was not found on PATH. Please install {name} first."
        )
    return resolved


def _extract_selected_stream(payload: dict) -> dict:
    """Extract the selected stream dictionary from yt-dlp JSON output."""
    requested = payload.get("requested_formats")
    if isinstance(requested, list) and requested:
        for fmt in requested:
            if fmt.get("vcodec") not in (None, "none"):
                return fmt
        return requested[0]
    return payload


def probe_video(url: str, max_height: int = 144) -> VideoInfo:
    """Resolve YouTube video metadata and direct video stream URL without downloading media."""
    safe_url = validate_youtube_url(url)
    yt_dlp = ensure_binary("yt-dlp")
    selector = build_format_selector(max_height)

    cmd = [
        yt_dlp,
        "--dump-single-json",
        "--no-playlist",
        "--no-warnings",
        "-f",
        selector,
        "--",
        safe_url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        stderr = (proc.stderr or proc.stdout).strip()
        hint = ""
        if "not available on this app" in stderr or "SABR" in stderr:
            hint = " (Tip: your yt-dlp may be outdated; update with 'pip install -U yt-dlp' or 'yt-dlp -U'.)"
        raise RuntimeError(f"yt-dlp failed to inspect video: {stderr}{hint}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Failed to parse yt-dlp metadata JSON: {exc}") from exc

    stream = _extract_selected_stream(payload)
    stream_url = stream.get("url")
    if not stream_url:
        raise RuntimeError("yt-dlp did not return a direct stream URL for this video.")

    raw_duration = payload.get("duration")
    duration = float(raw_duration) if raw_duration is not None else None
    headers = {
        str(k): str(v)
        for k, v in (stream.get("http_headers") or payload.get("http_headers") or {}).items()
    }

    return VideoInfo(
        video_id=str(payload.get("id") or "video"),
        title=str(payload.get("title") or payload.get("id") or "YouTube Video"),
        source_url=str(payload.get("webpage_url") or url.strip()),
        duration=duration,
        stream_url=str(stream_url),
        http_headers=headers,
        protocol=str(stream.get("protocol") or "https"),
        width=stream.get("width"),
        height=stream.get("height"),
        vcodec=stream.get("vcodec"),
        ext=stream.get("ext"),
        is_live=bool(payload.get("is_live")),
    )
