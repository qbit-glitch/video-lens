"""mlx-whisper backend (Apple Silicon GPU; optional, install with the ``mlx`` extra)."""
from __future__ import annotations

import importlib.util
import logging
import platform
from pathlib import Path
from types import SimpleNamespace

from video_lens.models import Segment
from video_lens.transcribe.base import convert_segments, register_backend

__all__ = ["MlxWhisperBackend"]

logger = logging.getLogger(__name__)


def _repo(model: str) -> str:
    """Map a short model name like ``small`` to its mlx-community repo."""
    return model if "/" in model else f"mlx-community/whisper-{model}-mlx"


@register_backend("mlx-whisper")
class MlxWhisperBackend:
    """Runs Whisper on the Apple GPU through MLX."""

    name = "mlx-whisper"

    def available(self) -> bool:
        return (platform.system() == "Darwin" and platform.machine() == "arm64"
                and importlib.util.find_spec("mlx_whisper") is not None)

    def transcribe(self, audio: Path, language: str | None,
                   model: str) -> tuple[list[Segment], str | None]:
        import mlx_whisper

        logger.info("running mlx-whisper model %r", model)
        result = mlx_whisper.transcribe(
            str(audio),
            path_or_hf_repo=_repo(model),
            language=language,
            condition_on_previous_text=False,
        )
        raw = [SimpleNamespace(start=s["start"], end=s["end"], text=s["text"],
                               no_speech_prob=s.get("no_speech_prob"))
               for s in result.get("segments", [])]
        return convert_segments(raw), result.get("language")
