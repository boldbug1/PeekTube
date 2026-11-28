"""Multimodal (text + image) semantic search over extracted video frames."""

from video_search.embedder import MODEL_PRESETS, EmbedderPreset, MultimodalEmbedder
from video_search.index import (
    FrameIndex,
    SearchHit,
    SearchResponse,
    TimeSpanHit,
    index_frames,
    search_frames,
)

__all__ = [
    "EmbedderPreset",
    "FrameIndex",
    "MODEL_PRESETS",
    "MultimodalEmbedder",
    "SearchHit",
    "SearchResponse",
    "TimeSpanHit",
    "index_frames",
    "search_frames",
]
