"""The speech-recognition backend interface, its registry, and shared segment conversion."""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Protocol

from video_lens.models import Segment

__all__ = ["BACKENDS", "PREFERENCE", "Backend", "available_backends", "convert_segments",
           "register_backend"]

logger = logging.getLogger(__name__)

_NO_SPEECH_MAX = 0.6  # Whisper segments judged more likely silence than this are dropped


class Backend(Protocol):
    """A speech-to-text engine. ``transcribe`` times are relative to the audio start."""

    name: str

    def available(self) -> bool:
        """True if the engine can run on this machine."""
        ...

    def transcribe(self, audio: Path, language: str | None,
                   model: str) -> tuple[list[Segment], str | None]:
        """Return ``(segments, detected_language)`` for a 16 kHz mono wav."""
        ...


BACKENDS: dict[str, type[Backend]] = {}
PREFERENCE: tuple[str, ...] = ("mlx-whisper", "faster-whisper")


def register_backend[B: Backend](name: str) -> Callable[[type[B]], type[B]]:
    """Class decorator adding a backend to :data:`BACKENDS` under ``name``."""
    def decorator(cls: type[B]) -> type[B]:
        BACKENDS[name] = cls
        return cls

    return decorator


def available_backends() -> list[Backend]:
    """Instances of every registered backend that can run, in preference order."""
    import video_lens.transcribe.faster  # noqa: F401  (registers itself)
    import video_lens.transcribe.mlx  # noqa: F401

    ordered = [*PREFERENCE, *sorted(set(BACKENDS) - set(PREFERENCE))]
    found: list[Backend] = []
    for name in ordered:
        cls = BACKENDS.get(name)
        if cls is None:
            continue
        instance = cls()
        if instance.available():
            found.append(instance)
    return found


def convert_segments(raw: Iterable[Any]) -> list[Segment]:
    """Turn engine segments (objects with start/end/text[/no_speech_prob]) into :class:`Segment`.

    Drops empty text, zero-length segments, and segments Whisper itself rates as probably
    not speech, so silence never turns into invented captions.
    """
    segments: list[Segment] = []
    for item in raw:
        text = str(getattr(item, "text", "")).strip()
        start, end = float(item.start), float(item.end)
        prob = getattr(item, "no_speech_prob", None)
        if not text or end <= start:
            continue
        if prob is not None and prob > _NO_SPEECH_MAX:
            logger.debug("dropping probable non-speech segment %.1f-%.1f", start, end)
            continue
        segments.append(Segment(start, end, text))
    return segments
