"""The on-screen-text (OCR) interface and its registry."""
from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

__all__ = ["OCR_ENGINES", "PREFERENCE", "OcrEngine", "available_ocr", "register_ocr"]

logger = logging.getLogger(__name__)


class OcrEngine(Protocol):
    """Reads text from one image file."""

    name: str

    def available(self) -> bool:
        """True if the engine can run on this machine."""
        ...

    def read(self, image: Path) -> str:
        """The text visible in ``image`` (lines joined by newlines; empty when none)."""
        ...


OCR_ENGINES: dict[str, Callable[[], OcrEngine]] = {}
PREFERENCE: tuple[str, ...] = ("apple-vision",)
_MODULES = ("video_lens.index.ocr_vision",)


def register_ocr(name: str) -> Callable[[Callable[[], OcrEngine]], Callable[[], OcrEngine]]:
    """Decorator adding an engine factory to :data:`OCR_ENGINES` under ``name``."""
    def decorator(factory: Callable[[], OcrEngine]) -> Callable[[], OcrEngine]:
        OCR_ENGINES[name] = factory
        return factory

    return decorator


def available_ocr() -> OcrEngine | None:
    """The first registered engine that can run, or ``None``."""
    for module in _MODULES:
        try:
            importlib.import_module(module)
        except ImportError:
            logger.debug("OCR module %s is not installed", module)
    for name in [*PREFERENCE, *sorted(set(OCR_ENGINES) - set(PREFERENCE))]:
        factory = OCR_ENGINES.get(name)
        if factory is None:
            continue
        engine = factory()
        if engine.available():
            return engine
    return None
