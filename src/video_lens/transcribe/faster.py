"""faster-whisper backend (CPU or CUDA; the portable default)."""
from __future__ import annotations

import importlib.util
import logging
import threading
from pathlib import Path
from typing import Any, ClassVar

from video_lens.models import Segment
from video_lens.transcribe.audio import read_wav_samples
from video_lens.transcribe.base import convert_segments, register_backend

__all__ = ["FasterWhisperBackend"]

logger = logging.getLogger(__name__)


@register_backend("faster-whisper")
class FasterWhisperBackend:
    """Runs Whisper through CTranslate2 with voice-activity filtering to avoid hallucination."""

    name = "faster-whisper"
    _models: ClassVar[dict[str, Any]] = {}
    _lock: ClassVar[threading.Lock] = threading.Lock()

    def available(self) -> bool:
        return importlib.util.find_spec("faster_whisper") is not None

    def _load(self, model: str) -> Any:
        with self._lock:
            if model not in self._models:
                from faster_whisper import WhisperModel

                logger.info("loading faster-whisper model %r (downloads on first use)", model)
                self._models[model] = WhisperModel(model, device="auto", compute_type="int8")
            return self._models[model]

    def transcribe(self, audio: Path, language: str | None,
                   model: str) -> tuple[list[Segment], str | None]:
        engine = self._load(model)
        # Pass samples, not a path: faster-whisper decodes paths through PyAV, and a PyAV 19
        # incompatibility makes that fail. Samples also skip a redundant second decode.
        segments, info = engine.transcribe(
            read_wav_samples(audio),
            language=language,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,  # stops one bad line from looping forever
            beam_size=5,
        )
        return convert_segments(segments), getattr(info, "language", None)
