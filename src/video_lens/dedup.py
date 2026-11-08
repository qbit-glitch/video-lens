"""Near-duplicate frame removal.

Two channels decide whether a frame repeats an earlier one: the *global* mean
difference (catches ordinary repeats) and the *local* largest per-cell difference
(a small fast-moving subject barely moves the global number but changes one cell a lot,
so it must not be discarded).
"""
from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from PIL import Image, UnidentifiedImageError

from video_lens.models import Frame

__all__ = ["Signature", "dedup_frames", "distance", "local_change", "signature"]

logger = logging.getLogger(__name__)

Signature = npt.NDArray[np.float32]
_GRID = (32, 18)  # width x height of the comparison thumbnail
_LOCAL_FACTOR = 4.0  # a cell must differ by threshold * this to count as real change


def signature(path: str) -> Signature:
    """A 32x18 RGB thumbnail scaled to 0..1, used to compare frames cheaply."""
    with Image.open(path) as img:
        thumb = img.convert("RGB").resize(_GRID, Image.Resampling.BOX)
    return np.asarray(thumb, dtype=np.float32) / 255.0


def distance(a: Signature, b: Signature) -> float:
    """Global mean absolute difference, 0 (same) to 1 (opposite)."""
    return float(np.mean(np.abs(a - b)))


def local_change(a: Signature, b: Signature) -> float:
    """Largest per-cell mean difference, 0 to 1."""
    return float(np.mean(np.abs(a - b), axis=2).max())


def dedup_frames(frames: Sequence[Frame], threshold: float, window: int = 4) -> list[Frame]:
    """Drop frames that repeat one of the last ``window`` kept frames.

    A frame is dropped only if it is within ``threshold`` globally *and* no single cell
    changed by more than ``threshold * 4``. The first frame is always kept; frames whose
    image cannot be read are skipped. Comparing against a window (not just the previous
    frame) keeps an A-B-A-B cut pattern to one A and one B.
    """
    kept: list[tuple[Frame, Signature]] = []
    for frame in frames:
        try:
            sig = signature(frame.path)
        except (OSError, UnidentifiedImageError, ValueError):
            logger.warning("skipping unreadable frame %s", frame.path)
            continue
        recent = kept[-window:] if window > 0 else []
        local_limit = threshold * _LOCAL_FACTOR
        is_repeat = any(
            distance(sig, other) < threshold and local_change(sig, other) < local_limit
            for _f, other in recent
        )
        if not is_repeat:
            kept.append((frame, sig))
    return [f for f, _s in kept]
