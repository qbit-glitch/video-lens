"""Plain data carried between the index, retrieval, fusion and the tools."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["EmbedLayer", "Moment", "TextLayer", "TextUnit"]


@dataclass(frozen=True)
class TextUnit:
    """A piece of text anchored in time; ``kind`` is ``speech``, ``ocr`` or ``caption``."""

    t: float
    end: float
    kind: str
    text: str


@dataclass(frozen=True)
class Moment:
    """A time in the video that looks relevant, with the evidence kinds that point at it.

    ``option`` is the index of the multiple-choice option that scored best, when options
    were given.
    """

    t: float
    score: float
    sources: tuple[str, ...]
    option: int | None = None


@dataclass(frozen=True, eq=False)
class EmbedLayer:
    """Frame embeddings: ``times`` (float32 seconds) and ``vectors`` (float16 unit rows)."""

    embedder: str
    interval: float
    times: np.ndarray
    vectors: np.ndarray
    options_fp: str = ""  # the ingest this was built from; a different ingest invalidates it


@dataclass(frozen=True)
class TextLayer:
    """Text units from one backend (OCR or captions)."""

    backend: str
    units: tuple[TextUnit, ...]
    options_fp: str = ""  # the ingest this was built from; a different ingest invalidates it
