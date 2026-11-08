"""Choose the best available source of speech for a window of a video.

Order: the video's own subtitles (external, then embedded) -> a silence/speech gate ->
local recognition backends in preference order. Non-speech audio never reaches a
backend, so music, tones, and silence yield ``speech="none"`` and no invented text.
"""
from __future__ import annotations

import logging
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from itertools import groupby
from pathlib import Path

from video_lens.config import Settings
from video_lens.jobs import JobCancelled
from video_lens.models import Segment, Transcript, VideoInfo
from video_lens.transcribe.audio import extract_audio, speech_activity, split_wav
from video_lens.transcribe.base import Backend, available_backends
from video_lens.transcribe.subtitles import (
    clip,
    collapse_rolling,
    extract_embedded,
    parse_subtitles,
    rank_subtitles,
)

__all__ = ["drop_hallucinations", "transcribe_video"]

logger = logging.getLogger(__name__)

CHUNK_SECONDS = 600.0  # long audio is recognised in pieces of this length
MIN_ACTIVITY = 0.02  # below this share of speech-like audio, skip recognition entirely
_REPEAT_RUN = 4  # an identical line repeated this many times in a row is a hallucination loop
_NONE = Transcript(language=None, source="none", speech="none", segments=())
_UNKNOWN = Transcript(language=None, source="none", speech="unknown", segments=())
_PUNCT = re.compile(r"[\W_]+", re.UNICODE)


def _normalize(text: str) -> str:
    return _PUNCT.sub(" ", text).strip().casefold()


def drop_hallucinations(segments: Sequence[Segment]) -> list[Segment]:
    """Remove empty/punctuation-only lines and collapse loops of one repeated line.

    Whisper sometimes loops a phrase ("Thank you.") many times over silence. Four or more
    identical lines in a row keep only the first; short natural repeats ("no, no, no") stay.
    """
    meaningful = [s for s in segments if _normalize(s.text)]
    kept: list[Segment] = []
    for _key, group in groupby(meaningful, key=lambda s: _normalize(s.text)):
        run = list(group)
        kept.extend(run[:1] if len(run) >= _REPEAT_RUN else run)
    return kept


def _embedded_index(embedded: Sequence[str], langs: Sequence[str]) -> int:
    for want in langs:
        for index, code in enumerate(embedded):
            if code.lower()[:2] == want.lower()[:2]:
                return index
    return 0


def _from_subtitles(video: Path, info: VideoInfo, win: tuple[float, float],
                    files: Mapping[str, Path], langs: Sequence[str], settings: Settings,
                    tmp: Path) -> Transcript | None:
    candidates: list[tuple[str, str | None, list[Segment]]] = []
    for key, path in rank_subtitles(files, langs):
        kind, _sep, code = key.partition(":")
        candidates.append((kind, None if code == "und" else code, parse_subtitles(path)))
    if info.embedded_subtitle_langs:
        index = _embedded_index(info.embedded_subtitle_langs, langs)
        extracted = extract_embedded(video, index, tmp / "embedded.srt", settings)
        if extracted is not None:
            candidates.append(("manual", info.embedded_subtitle_langs[index],
                               parse_subtitles(extracted)))
    for kind, lang, segments in candidates:
        cleaned = collapse_rolling(segments) if kind == "auto" else segments
        inside = clip(cleaned, *win)
        if inside:
            return Transcript(lang, f"subtitles:{kind}", "present", tuple(inside))
    return None


def _run_backend(backend: Backend, chunks: list[tuple[float, Path]], origin: float,
                 settings: Settings,
                 progress: Callable[[float], None] | None) -> tuple[list[Segment], str | None]:
    detected: str | None = None
    out: list[Segment] = []
    for index, (offset, path) in enumerate(chunks):
        segments, language = backend.transcribe(path, detected, settings.whisper_model)
        detected = detected or language
        shift = origin + offset
        out += [Segment(s.start + shift, s.end + shift, s.text, s.speaker) for s in segments]
        if progress is not None:
            progress((index + 1) / len(chunks))
    return out, detected


def transcribe_video(video: Path, info: VideoInfo, win: tuple[float, float],
                     subtitle_files: Mapping[str, Path], langs: Sequence[str],
                     settings: Settings, progress: Callable[[float], None] | None = None,
                     *, backends: Sequence[Backend] | None = None) -> Transcript:
    """Speech for ``win``: subtitles if the video has them, else local recognition.

    Timestamps are always on the source video's clock. ``backends`` overrides the
    registry (tests inject fakes). Failures degrade: all backends failing gives
    ``speech="unknown"`` rather than an exception.
    """
    with tempfile.TemporaryDirectory(prefix="video-lens-asr-") as tmp_name:
        tmp = Path(tmp_name)
        from_subs = _from_subtitles(video, info, win, subtitle_files, langs, settings, tmp)
        if from_subs is not None:
            return from_subs
        if not info.has_audio:
            return _NONE
        audio = extract_audio(video, tmp / "audio.wav", win, settings)
        if audio is None or speech_activity(audio, settings) < MIN_ACTIVITY:
            return _NONE
        engines = list(backends) if backends is not None else available_backends()
        chunks = split_wav(audio, CHUNK_SECONDS, tmp / "chunks")
        for backend in engines:
            try:
                segments, language = _run_backend(backend, chunks, win[0], settings, progress)
            except JobCancelled:
                raise  # a cancelled job must stop, not fall through to the next backend
            except Exception as exc:  # engines are third-party; any failure means "try the next"
                logger.warning("backend %s failed: %s", backend.name, exc)
                continue
            kept = drop_hallucinations(segments)
            return Transcript(language, backend.name, "present" if kept else "none", tuple(kept))
    return _UNKNOWN
