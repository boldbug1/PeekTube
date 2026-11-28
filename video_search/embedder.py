"""Multimodal image/text embedding wrapper using fastembed (SigLIP2 / CLIP ONNX)."""

from __future__ import annotations

import builtins
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class EmbedderPreset:
    """Paired vision and text ONNX model names sharing one embedding space."""

    name: str
    vision_model: str
    text_model: str
    dim: int
    description: str


MODEL_PRESETS: dict[str, EmbedderPreset] = {
    "siglip2": EmbedderPreset(
        name="siglip2",
        vision_model="google/siglip2-base-patch16-224",
        text_model="google/siglip2-base-patch16-224",
        dim=768,
        description="SigLIP2 Base (768d) - strong fine-grained text-to-image & image-to-image alignment",
    ),
    "clip": EmbedderPreset(
        name="clip",
        vision_model="Qdrant/clip-ViT-B-32-vision",
        text_model="Qdrant/clip-ViT-B-32-text",
        dim=512,
        description="CLIP ViT-B-32 (512d) - smaller footprint & fastest CPU indexing",
    ),
}


class Embedder(Protocol):
    """Protocol for any text+image embedder sharing a single vector space."""

    @property
    def model_id(self) -> str: ...

    def embed_images(
        self, image_paths: Sequence[str | Path], batch_size: int = 32
    ) -> np.ndarray: ...

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray: ...


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization to float32 unit vectors."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (arr / norms).astype(np.float32, copy=False)


def resolve_preset(model: str) -> EmbedderPreset:
    """Resolve preset name ('siglip2', 'clip') or custom model id."""
    key = model.strip().lower()
    if key in MODEL_PRESETS:
        return MODEL_PRESETS[key]
    for preset in MODEL_PRESETS.values():
        if model.strip() in (preset.vision_model, preset.text_model):
            return preset
    raise ValueError(
        f"Unknown model preset {model!r}. Choose from: {', '.join(sorted(MODEL_PRESETS))}"
    )


@contextmanager
def _utf8_default_open():
    """Force UTF-8 default encoding during fastembed model/tokenizer JSON loading on Windows."""
    orig_open = builtins.open

    def _open(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
        if encoding is None and "b" not in mode:
            encoding = "utf-8"
        return orig_open(file, mode, buffering, encoding, *args, **kwargs)

    builtins.open = _open
    try:
        yield
    finally:
        builtins.open = orig_open


class MultimodalEmbedder:
    """Lazy-loading ONNX multimodal embedder supporting text and image queries."""

    def __init__(
        self,
        model: str = "siglip2",
        cache_dir: str | Path | None = None,
        threads: int | None = None,
    ) -> None:
        self.preset = resolve_preset(model)
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.threads = threads
        self._image_model = None
        self._text_model = None

    @property
    def model_id(self) -> str:
        return self.preset.name

    def _get_image_model(self):
        if self._image_model is None:
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            from fastembed import ImageEmbedding

            with _utf8_default_open():
                self._image_model = ImageEmbedding(
                    model_name=self.preset.vision_model,
                    cache_dir=self.cache_dir,
                    threads=self.threads,
                )
        return self._image_model

    def _get_text_model(self):
        if self._text_model is None:
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            from fastembed import TextEmbedding

            with _utf8_default_open():
                self._text_model = TextEmbedding(
                    model_name=self.preset.text_model,
                    cache_dir=self.cache_dir,
                    threads=self.threads,
                )
        return self._text_model

    def embed_images(
        self, image_paths: Sequence[str | Path], batch_size: int = 32
    ) -> np.ndarray:
        """Encode image file paths into L2-normalized float32 vectors of shape (N, D)."""
        if not image_paths:
            return np.empty((0, self.preset.dim), dtype=np.float32)

        model = self._get_image_model()
        paths = [str(Path(p)) for p in image_paths]
        vectors: Iterable[np.ndarray] = model.embed(paths, batch_size=batch_size)
        stacked = np.vstack([np.asarray(v, dtype=np.float32) for v in vectors])
        return l2_normalize(stacked)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode text queries into L2-normalized float32 vectors of shape (N, D)."""
        if not texts:
            return np.empty((0, self.preset.dim), dtype=np.float32)

        model = self._get_text_model()
        vectors: Iterable[np.ndarray] = model.embed(list(texts))
        stacked = np.vstack([np.asarray(v, dtype=np.float32) for v in vectors])
        return l2_normalize(stacked)
