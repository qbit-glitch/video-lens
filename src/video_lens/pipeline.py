"""The ingest pipeline: fetch -> probe -> profile -> (frames || speech) -> record.

Every stage after probing degrades instead of failing the whole run: a broken speech
backend leaves frames-only, a broken frame extractor leaves transcript-only, and only
"nothing usable at all" raises.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from video_lens.config import Settings
from video_lens.errors import ExtractionFailed, NotFound, TooLong
from video_lens.fetch import FetchOptions, FetchResult, fetch, probe_remote
from video_lens.frames import extract_frames
from video_lens.jobs import JobCancelled, ProgressReporter
from video_lens.models import (
    SCHEMA_VERSION,
    Frame,
    IngestOptions,
    Profile,
    Transcript,
    VideoInfo,
    VideoRecord,
)
from video_lens.probe import probe_file
from video_lens.profile import SILENT_RATIO, choose_profile, measure_signals
from video_lens.security import Source, parse_source
from video_lens.store import Store, canonical_url, video_id_for
from video_lens.transcribe.select import transcribe_video
from video_lens.transcribe.subtitles import clip, parse_subtitles, rank_subtitles

__all__ = ["finalize_profile", "ingest", "ingest_key", "quick_probe"]

logger = logging.getLogger(__name__)

_HEIGHT = {"low": 480, "medium": 720, "high": 1080}
_ANCHOR_MAX = 300
_UNKNOWN = Transcript(language=None, source="none", speech="unknown", segments=())
_FETCH_META = "fetch.json"


def ingest_key(raw_source: str, opts: IngestOptions) -> str:
    """A stable key for "this source with these options" (used to de-duplicate jobs)."""
    text = raw_source.strip()
    text = canonical_url(text) if "://" in text else str(Path(text).expanduser().resolve())
    return hashlib.sha256(f"{text}|{opts.fingerprint()}".encode()).hexdigest()[:20]


def finalize_profile(profile: Profile, speech: str, has_audio: bool, silence_ratio: float | None,
                     requested: str) -> Profile:
    """Note (and for plain videos, name) the "audio but no speech" case once speech is known.

    Only a plain ``general`` profile chosen automatically is renamed ``music_only``; any
    other profile keeps its name because its sampling choice is still right.
    """
    audible = silence_ratio is None or silence_ratio < SILENT_RATIO
    if speech != "none" or not has_audio or not audible:
        return profile
    reason = f"{profile.reason}; no speech detected (music or ambient audio)"
    if requested == "auto" and profile.name == "general":
        return Profile("music_only", profile.params, reason)
    return replace(profile, reason=reason)


def _load_fetch_cache(dest: Path, opts: IngestOptions) -> FetchResult | None:
    """The earlier download, if it is still good enough for these options.

    A yt-dlp download is reused only when it was at least as sharp as requested and fetched
    subtitles for the same languages; direct downloads have no such choices.
    """
    meta = dest / _FETCH_META
    try:
        data = json.loads(meta.read_text(encoding="utf-8"))
        video = dest / data["video"]
        if not video.is_file():
            return None
        height = data.get("max_height")
        if height is not None and (height < _HEIGHT[opts.effort]
                                   or list(opts.langs) != data.get("langs", [])):
            return None
        return FetchResult(
            video_path=video,
            subtitle_files={k: dest / v for k, v in data["subtitles"].items()
                            if (dest / v).is_file()},
            title=data.get("title"), uploader=data.get("uploader"), is_remote=True,
            warnings=tuple(data.get("warnings", ())), max_height=height,
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save_fetch_cache(dest: Path, result: FetchResult, opts: IngestOptions) -> None:
    payload = {
        "video": result.video_path.name,
        "subtitles": {k: p.name for k, p in result.subtitle_files.items()},
        "title": result.title, "uploader": result.uploader, "warnings": list(result.warnings),
        "max_height": result.max_height, "langs": list(opts.langs),
    }
    tmp = dest / f"{_FETCH_META}.tmp"
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(dest / _FETCH_META)


def _fetched(source: Source, dest: Path, opts: IngestOptions, settings: Settings) -> FetchResult:
    if source.kind == "url":
        cached = _load_fetch_cache(dest, opts)
        if cached is not None:
            return cached
    options = FetchOptions(langs=opts.langs, cookies_from_browser=opts.cookies_from_browser,
                           max_height=_HEIGHT[opts.effort])
    result = fetch(source, dest, options, settings)
    if source.kind == "url":
        _save_fetch_cache(dest, result, opts)
    return result


def _anchors(fetched: FetchResult, opts: IngestOptions,
             win: tuple[float, float]) -> tuple[float, ...]:
    """Cue start times to force frames at (for text-heavy videos), thinned to a sane count."""
    for _key, path in rank_subtitles(fetched.subtitle_files, opts.langs):
        starts = [s.start for s in clip(parse_subtitles(path), *win)]
        if starts:
            step = max(1, len(starts) // _ANCHOR_MAX)
            return tuple(starts[::step])
    return ()


class _Combined:
    """Merges the frame and speech progress into one monotonic job progress."""

    def __init__(self, progress: ProgressReporter, low: float, high: float, parts: int) -> None:
        self._progress, self._low, self._high, self._parts = progress, low, high, max(1, parts)
        self._values: dict[str, float] = {}
        self._lock = threading.Lock()

    def reporter(self, part: str) -> Any:
        def update(fraction: float) -> None:
            with self._lock:
                self._values[part] = fraction
                total = sum(self._values.values()) / self._parts
                self._progress.stage("extracting", self._low + (self._high - self._low) * total)
        return update


def _run_stages(source_video: Path, info: VideoInfo, profile: Profile, win: tuple[float, float],
                fetched: FetchResult, opts: IngestOptions, settings: Settings, frames_dir: Path,
                progress: ProgressReporter) -> tuple[tuple[Frame, ...], Transcript, list[str]]:
    want_frames = info.has_video and profile.params.max_frames > 0
    parts = int(want_frames) + int(opts.transcribe)
    combined = _Combined(progress, 0.45, 0.95, parts)
    warnings: list[str] = list(fetched.warnings)

    def frames_task() -> list[Frame]:
        shutil.rmtree(frames_dir, ignore_errors=True)
        anchors = _anchors(fetched, opts, win) if profile.params.text_anchors else ()
        return extract_frames(source_video, frames_dir, info, profile.params, win, settings,
                              anchors, combined.reporter("frames"))

    def speech_task() -> Transcript:
        return transcribe_video(source_video, info, win, fetched.subtitle_files, opts.langs,
                                settings, combined.reporter("speech"))

    frames: tuple[Frame, ...] = ()
    frame_failed = False
    transcript = _UNKNOWN
    pool = ThreadPoolExecutor(max_workers=2)
    try:
        frame_future = pool.submit(frames_task) if want_frames else None
        speech_future = pool.submit(speech_task) if opts.transcribe else None
        if frame_future is not None:
            try:
                frames = tuple(frame_future.result())
            except JobCancelled:
                raise
            except Exception as exc:  # degrade: a broken extractor must not lose the speech
                logger.exception("frame extraction failed")
                frame_failed = True
                warnings.append(f"frame extraction failed ({exc}); showing the transcript only")
        if speech_future is not None:
            try:
                transcript = speech_future.result()
            except JobCancelled:
                raise
            except Exception as exc:
                logger.exception("speech recognition failed")
                warnings.append(f"speech recognition failed ({exc}); showing frames only")
        else:
            warnings.append("speech transcription was disabled by the caller")
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)  # do not wait for the other stage
        raise
    pool.shutdown(wait=True)
    if opts.transcribe and transcript.speech == "unknown" and not any(
            w.startswith("speech recognition failed") for w in warnings):
        warnings.append("speech recognition is unavailable (no working backend or model); "
                        "showing frames only")
    if frame_failed and transcript.speech != "present":
        raise ExtractionFailed(
            "could not extract frames or speech from this video",
            hint="The file may be corrupt or use an unsupported codec; try another copy.",
        )
    return frames, transcript, warnings


def _valid_cache(store: Store, video_id: str, fingerprint: str) -> VideoRecord | None:
    try:
        rec = store.load_record(video_id)
    except NotFound:
        return None
    usable = (rec.options_fp == fingerprint and Path(rec.info.path).is_file()
              and all(Path(f.path).is_file() for f in rec.frames))
    return rec if usable else None


def _build(source: Source, video_id: str, fingerprint: str, opts: IngestOptions,
           settings: Settings, store: Store, progress: ProgressReporter) -> VideoRecord:
    directory = store.video_dir(video_id)
    progress.stage("fetching", 0.05)
    fetched = _fetched(source, directory / "download", opts, settings)
    progress.stage("probing", 0.30)
    info = probe_file(fetched.video_path, settings)
    info = replace(info, title=fetched.title or info.title,
                   uploader=fetched.uploader or info.uploader)
    if info.duration > settings.max_duration_s:
        raise TooLong(f"video is {info.duration / 3600:.1f} h long; the limit is "
                      f"{settings.max_duration_s / 3600:.1f} h",
                      hint="Raise VIDEO_LENS_MAX_DURATION_S if you really want to process it.")
    win = opts.window.resolve(info.duration)
    progress.stage("analyzing", 0.35)
    signals = measure_signals(fetched.video_path, info, win, settings)
    profile = choose_profile(info, signals, opts.profile, opts.effort, opts.max_frames,
                             win[1] - win[0])
    progress.stage("extracting", 0.45)
    frames, transcript, warnings = _run_stages(fetched.video_path, info, profile, win, fetched,
                                               opts, settings, directory / "frames", progress)
    profile = finalize_profile(profile, transcript.speech, info.has_audio, signals.silence_ratio,
                               opts.profile)
    progress.stage("saving", 0.97)
    record = VideoRecord(
        video_id=video_id, source=source.value, options_fp=fingerprint, info=info, profile=profile,
        frames=frames, transcript=transcript, warnings=tuple(warnings), created_at=time.time(),
        schema=SCHEMA_VERSION,
    )
    store.save_window(video_id, win)
    store.save_record(record)
    return record


def ingest(raw_source: str, opts: IngestOptions, settings: Settings, store: Store,
           progress: ProgressReporter) -> VideoRecord:
    """Make a video understandable: returns a cached record or builds (and caches) a new one."""
    progress.stage("validating", 0.02)
    source = parse_source(raw_source, settings)
    video_id = video_id_for(source)
    fingerprint = opts.fingerprint()
    with store.lock(video_id):
        record = _valid_cache(store, video_id, fingerprint)
        if record is None:
            record = _build(source, video_id, fingerprint, opts, settings, store, progress)
    store.evict(int(settings.cache_max_gb * 1024**3), keep=frozenset({video_id}))
    progress.stage("done", 1.0)
    return record


def _estimate_seconds(duration: float | None, has_subtitles: bool) -> int | None:
    """A rough processing-time guess: frames cost little, local speech recognition more."""
    if duration is None:
        return None
    return max(1, round(3 + duration * (0.04 + (0.0 if has_subtitles else 0.12))))


def quick_probe(raw_source: str, settings: Settings) -> dict[str, Any]:
    """Cheap facts about a source: no download for URLs, no frames, no speech recognition."""
    source = parse_source(raw_source, settings)
    if source.kind == "url":
        remote = probe_remote(source, settings)
        has_subs = bool(remote.subtitle_langs or remote.auto_caption_langs)
        return {
            "kind": "url", "title": remote.title, "uploader": remote.uploader,
            "duration": remote.duration, "is_live": remote.is_live,
            "subtitle_langs": list(remote.subtitle_langs),
            "auto_caption_langs": list(remote.auto_caption_langs),
            "speech_source": "subtitles" if has_subs else "speech recognition",
            "estimated_processing_seconds": _estimate_seconds(remote.duration, has_subs),
        }
    path = Path(source.value)
    info = probe_file(path, settings)
    sidecars = sorted(fetch(source, path.parent, FetchOptions(), settings).subtitle_files)
    has_subs = bool(info.embedded_subtitle_langs or sidecars)
    return {
        "kind": "file", "path": info.path, "title": info.title, "uploader": info.uploader,
        "duration": info.duration, "width": info.width, "height": info.height, "fps": info.fps,
        "rotation": info.rotation, "has_video": info.has_video, "has_audio": info.has_audio,
        "is_audio_only": info.is_audio_only, "is_vfr": info.is_vfr,
        "audio_tracks": info.audio_tracks, "video_codec": info.video_codec,
        "audio_codec": info.audio_codec,
        "embedded_subtitle_langs": list(info.embedded_subtitle_langs),
        "sidecar_subtitles": sidecars, "is_live": False,
        "speech_source": "subtitles" if has_subs else (
            "speech recognition" if info.has_audio else "none (no audio)"),
        "estimated_processing_seconds": _estimate_seconds(info.duration, has_subs),
    }
