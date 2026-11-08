"""The image/text embedding interface, its registry, and backend selection."""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np

from video_lens.config import Settings
from video_lens.errors import IndexUnavailable

__all__ = ["EMBEDDERS", "INPUT_SIZE", "PREFERENCE", "Embedder", "get_embedder",
           "register_embedder"]

logger = logging.getLogger(__name__)

INPUT_SIZE = 224  # frames handed to an embedder are INPUT_SIZE x INPUT_SIZE RGB


class Embedder(Protocol):
    """Maps frames and text into one shared, L2-normalised vector space."""

    name: str
    dim: int

    def available(self) -> bool:
        """True if the model can run on this machine (files cached or downloadable)."""
        ...

    def embed_images(self, frames: np.ndarray) -> np.ndarray:
        """``(n, 224, 224, 3)`` uint8 RGB to ``(n, dim)`` float32 unit rows."""
        ...

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Texts to ``(n, dim)`` float32 unit rows."""
        ...


EMBEDDERS: dict[str, Callable[[Settings], Embedder]] = {}
PREFERENCE: tuple[str, ...] = ("onnx-siglip",)


def register_embedder(name: str) -> Callable[[Callable[[Settings], Embedder]],
                                             Callable[[Settings], Embedder]]:
    """Decorator adding a backend factory to :data:`EMBEDDERS` under ``name``."""
    def decorator(factory: Callable[[Settings], Embedder]) -> Callable[[Settings], Embedder]:
        EMBEDDERS[name] = factory
        return factory

    return decorator


def get_embedder(settings: Settings) -> Embedder:
    """The first available registered backend; raises :class:`IndexUnavailable` if none."""
    import video_lens.index.embed_siglip  # noqa: F401  (registers itself)

    for name in [*PREFERENCE, *sorted(set(EMBEDDERS) - set(PREFERENCE))]:
        factory = EMBEDDERS.get(name)
        if factory is None:
            continue
        instance = factory(settings)
        if instance.available():
            return instance
        logger.info("embedding backend %s is not available", name)
    raise IndexUnavailable(
        "no image-embedding model is available, so visual search cannot run",
        hint="Run: video-lens-mcp --fetch-models (downloads about 0.8 GB once).",
    )
