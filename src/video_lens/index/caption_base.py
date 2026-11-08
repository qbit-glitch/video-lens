"""The frame-captioning interface and its registry."""
from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from video_lens.config import Settings

__all__ = ["CAPTIONERS", "PREFERENCE", "Captioner", "available_captioner", "register_captioner"]

logger = logging.getLogger(__name__)


class Captioner(Protocol):
    """Describes one image file in a sentence or two (a small local vision-language model)."""

    name: str

    def available(self) -> bool:
        """True if the model can run on this machine."""
        ...

    def caption(self, image: Path) -> str:
        """A short description of ``image``, including any text visible in it."""
        ...


CAPTIONERS: dict[str, Callable[[Settings], Captioner]] = {}
PREFERENCE: tuple[str, ...] = ("mlx-vlm",)
_MODULES = ("video_lens.index.caption_mlx",)


def register_captioner(name: str) -> Callable[[Callable[[Settings], Captioner]],
                                              Callable[[Settings], Captioner]]:
    """Decorator adding a captioner factory to :data:`CAPTIONERS` under ``name``."""
    def decorator(factory: Callable[[Settings], Captioner]) -> Callable[[Settings], Captioner]:
        CAPTIONERS[name] = factory
        return factory

    return decorator


def available_captioner(settings: Settings) -> Captioner | None:
    """The first registered captioner that can run, or ``None``."""
    for module in _MODULES:
        try:
            importlib.import_module(module)
        except ImportError:
            logger.debug("caption module %s is not installed", module)
    for name in [*PREFERENCE, *sorted(set(CAPTIONERS) - set(PREFERENCE))]:
        factory = CAPTIONERS.get(name)
        if factory is None:
            continue
        captioner = factory(settings)
        if captioner.available():
            return captioner
    return None
