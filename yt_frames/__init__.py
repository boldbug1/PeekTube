"""Fast YouTube frame extractor package."""

from yt_frames.extractor import ExtractionResult, FrameEntry, extract_frames
from yt_frames.youtube import VideoInfo, parse_duration, parse_timestamp, probe_video

__all__ = [
    "ExtractionResult",
    "FrameEntry",
    "VideoInfo",
    "extract_frames",
    "parse_duration",
    "parse_timestamp",
    "probe_video",
]
