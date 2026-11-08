"""The caption layer: one short description per keyframe, from a local vision-language model."""
from __future__ import annotations

import logging
import re
from pathlib import Path

from video_lens.app import AppContext
from video_lens.frames import cap_evenly
from video_lens.index.caption_base import Captioner
from video_lens.index.models import TextLayer, TextUnit
from video_lens.jobs import ProgressReporter
from video_lens.models import VideoRecord

__all__ = ["build_caption_layer"]

logger = logging.getLogger(__name__)

_NO_TEXT = re.compile(r"(?im)^\s*text:\s*none\.?\s*$")


def _clean(raw: str) -> str:
    return " ".join(_NO_TEXT.sub("", raw).split())


def build_caption_layer(app: AppContext, rec: VideoRecord, captioner: Captioner,
                        progress: ProgressReporter) -> TextLayer:
    """Caption at most ``caption_max_frames`` evenly spaced recorded frames.

    A caption lasts until the next captioned frame. ``Text: none`` is dropped, a frame that
    fails is skipped with a warning, and cancellation stops between frames.
    """
    frames = cap_evenly(list(rec.frames), app.settings.caption_max_frames)
    units: list[TextUnit] = []
    for index, frame in enumerate(frames):
        progress.stage("captioning", 0.1 + 0.85 * index / max(1, len(frames)))
        try:
            text = _clean(captioner.caption(Path(frame.path)))
        except Exception as exc:  # a model is third-party; one bad frame must not lose the rest
            logger.warning("captioning failed on %s: %s", frame.path, exc)
            continue
        if not text:
            continue
        end = frames[index + 1].t if index + 1 < len(frames) else rec.info.duration
        units.append(TextUnit(frame.t, end, "caption", text))
    return TextLayer(captioner.name, tuple(units), rec.options_fp)
