"""The OCR layer: on-screen text read from a video's recorded frames."""
from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

from video_lens.app import AppContext
from video_lens.frames import cap_evenly
from video_lens.index.models import TextLayer, TextUnit
from video_lens.index.ocr_base import OcrEngine
from video_lens.jobs import ProgressReporter
from video_lens.models import VideoRecord
from video_lens.timeline import normalize_text

__all__ = ["build_ocr_layer"]

logger = logging.getLogger(__name__)

_MAX_FRAMES = 300
_MIN_CHARS = 3


def build_ocr_layer(app: AppContext, rec: VideoRecord, engine: OcrEngine,
                    progress: ProgressReporter) -> TextLayer:
    """Read text from up to 300 evenly spaced recorded frames.

    A unit lasts until the next frame; a frame whose text matches the previous unit's
    extends that unit instead of adding a duplicate. A frame the engine cannot read is
    skipped with a warning.
    """
    frames = cap_evenly(list(rec.frames), _MAX_FRAMES)
    units: list[TextUnit] = []
    for index, frame in enumerate(frames):
        progress.stage("reading on-screen text", 0.1 + 0.85 * index / max(1, len(frames)))
        try:
            text = engine.read(Path(frame.path))
        except Exception as exc:  # engines are third-party; one bad frame must not lose the rest
            logger.warning("OCR failed on %s: %s", frame.path, exc)
            continue
        cleaned = " ".join(text.split())
        if len(cleaned) < _MIN_CHARS:
            continue
        end = frames[index + 1].t if index + 1 < len(frames) else rec.info.duration
        if units and normalize_text(units[-1].text) == normalize_text(cleaned):
            units[-1] = replace(units[-1], end=end)
        else:
            units.append(TextUnit(frame.t, end, "ocr", cleaned))
    return TextLayer(engine.name, tuple(units), rec.options_fp)
