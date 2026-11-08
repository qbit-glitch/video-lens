"""End-to-end tests for ingest and quick_probe over the synthetic corpus."""
from __future__ import annotations

import resource
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yt_dlp

import video_lens.pipeline as pipeline
from corpus import CATEGORIES
from http_helpers import Route, serve
from video_lens.config import Settings
from video_lens.errors import BlockedSource, ExtractionFailed, InvalidSource, VideoLensError
from video_lens.fetch import FetchResult
from video_lens.jobs import JobManager, ProgressReporter
from video_lens.models import IngestOptions, Profile, SamplingParams, Segment, VideoRecord, Window
from video_lens.pipeline import finalize_profile, ingest, ingest_key, quick_probe
from video_lens.store import Store
from video_lens.transcribe import select as select_module

MakeVideo = Callable[[str], Path]


class FakeBackend:
    name = "fake"

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls = 0

    def available(self) -> bool:
        return True

    def transcribe(self, audio: Path, language: str | None,
                   model: str) -> tuple[list[Segment], str | None]:
        self.calls += 1
        if self.error:
            raise self.error
        return [Segment(0.5, 1.5, "hello there")], "en"


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> FakeBackend:
    fake = FakeBackend()
    monkeypatch.setattr(select_module, "available_backends", lambda: [fake])
    return fake


@pytest.fixture
def store(settings: Settings) -> Store:
    return Store(settings.cache_dir)


def run(make_video: MakeVideo, settings: Settings, store: Store, name: str,
        opts: IngestOptions | None = None) -> VideoRecord:
    return ingest(str(make_video(name)), opts or IngestOptions(), settings, store,
                  ProgressReporter())


VALID = [pytest.param(n, marks=[pytest.mark.slow] if s.slow else [])
         for n, s in CATEGORIES.items() if s.expect.valid]
INVALID = [n for n, s in CATEGORIES.items() if not s.expect.valid]


@pytest.mark.parametrize("name", VALID)
def test_ingest_each_corpus_category_meets_its_expectations(
    name: str, make_video: MakeVideo, settings: Settings, store: Store, backend: FakeBackend
) -> None:
    spec = CATEGORIES[name].expect
    rec = run(make_video, settings, store, name)
    assert spec.min_frames <= len(rec.frames) <= spec.max_frames, (name, [f.t for f in rec.frames])
    assert rec.transcript.speech == spec.speech, (name, rec.transcript)
    assert rec.info.has_video == spec.has_video and rec.info.has_audio == spec.has_audio
    assert rec.profile.name
    assert store.load_record(rec.video_id) == rec
    if spec.speech == "none":
        assert rec.transcript.segments == ()


@pytest.mark.parametrize("name", INVALID)
def test_unreadable_inputs_raise_coded_errors_not_crashes(
    name: str, make_video: MakeVideo, settings: Settings, store: Store, backend: FakeBackend
) -> None:
    with pytest.raises(VideoLensError) as err:
        run(make_video, settings, store, name)
    assert err.value.code and err.value.hint


def test_ingest_is_idempotent_and_hits_cache(make_video: MakeVideo, settings: Settings,
                                             store: Store, backend: FakeBackend,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    first = run(make_video, settings, store, "talking_head_speech")
    runs: list[Any] = []
    real = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: runs.append(a) or real(*a, **k))
    second = run(make_video, settings, store, "talking_head_speech")
    assert second == first
    assert runs == []  # no ffmpeg, no ffprobe: served from the cache


def test_changed_options_reingest_and_replace_the_record(make_video: MakeVideo,
                                                         settings: Settings, store: Store,
                                                         backend: FakeBackend) -> None:
    low = run(make_video, settings, store, "fast_cut", IngestOptions(effort="low"))
    high = run(make_video, settings, store, "fast_cut", IngestOptions(effort="high"))
    assert low.video_id == high.video_id
    assert low.options_fp != high.options_fp
    assert store.load_record(low.video_id).options_fp == high.options_fp
    assert all(Path(f.path).exists() for f in high.frames)


def test_downloaded_source_is_reused_when_options_change(make_video: MakeVideo, settings: Settings,
                                                         store: Store, backend: FakeBackend,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    payload = make_video("talking_head_speech").read_bytes()
    permissive = replace(settings, allow_private_hosts=True)
    calls: list[int] = []
    real_fetch = pipeline.fetch
    monkeypatch.setattr(pipeline, "fetch", lambda *a, **k: calls.append(1) or real_fetch(*a, **k))
    with serve({"/talk.mp4": Route(payload, headers={"Content-Type": "video/mp4"})}) as base:
        url = f"{base}/talk.mp4"
        first = ingest(url, IngestOptions(), permissive, store, ProgressReporter())
        second = ingest(url, IngestOptions(effort="high"), permissive, store, ProgressReporter())
    assert len(calls) == 1
    assert second.video_id == first.video_id
    assert Path(second.info.path).exists()


def test_transcript_failure_degrades_to_frames_with_warning(
    make_video: MakeVideo, settings: Settings, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = FakeBackend(error=RuntimeError("model download failed"))
    monkeypatch.setattr(select_module, "available_backends", lambda: [broken])
    rec = run(make_video, settings, store, "talking_head_speech")
    assert rec.frames
    assert rec.transcript.speech == "unknown"
    assert any("speech recognition" in w.lower() for w in rec.warnings)


def test_frame_failure_degrades_to_transcript_only(make_video: MakeVideo, settings: Settings,
                                                   store: Store, backend: FakeBackend,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise ExtractionFailed("frames exploded")

    monkeypatch.setattr(pipeline, "extract_frames", boom)
    rec = run(make_video, settings, store, "talking_head_speech")
    assert rec.frames == ()
    assert rec.transcript.speech == "present"
    assert any("frame" in w.lower() for w in rec.warnings)


def test_both_stages_failing_raises_extraction_failed(make_video: MakeVideo, settings: Settings,
                                                      store: Store,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise ExtractionFailed("nope")

    monkeypatch.setattr(pipeline, "extract_frames", boom)
    monkeypatch.setattr(select_module, "available_backends",
                        lambda: [FakeBackend(error=RuntimeError("x"))])
    with pytest.raises(ExtractionFailed):
        run(make_video, settings, store, "talking_head_speech")


def test_silent_video_with_failing_frames_raises(make_video: MakeVideo, settings: Settings,
                                                 store: Store, backend: FakeBackend,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise ExtractionFailed("nope")

    monkeypatch.setattr(pipeline, "extract_frames", boom)
    with pytest.raises(ExtractionFailed):
        run(make_video, settings, store, "silent_no_audio_stream")


def test_audio_only_has_no_frames_and_a_transcript(make_video: MakeVideo, settings: Settings,
                                                   store: Store, backend: FakeBackend) -> None:
    rec = run(make_video, settings, store, "wav_no_video")
    assert rec.frames == ()
    assert rec.profile.name == "audio_only"
    assert rec.transcript.speech == "present"


def test_transcribe_false_skips_recognition(make_video: MakeVideo, settings: Settings,
                                            store: Store, backend: FakeBackend) -> None:
    rec = run(make_video, settings, store, "talking_head_speech", IngestOptions(transcribe=False))
    assert backend.calls == 0
    assert rec.transcript.speech == "unknown"
    assert rec.frames
    assert any("disabled" in w.lower() for w in rec.warnings)


def test_window_limits_frames_and_transcript_times(make_video: MakeVideo, settings: Settings,
                                                   store: Store, backend: FakeBackend) -> None:
    rec = run(make_video, settings, store, "talking_head_speech",
              IngestOptions(window=Window(2.0, 8.0)))
    assert rec.frames and all(2.0 <= f.t <= 8.0 for f in rec.frames)
    assert [(s.start, s.end) for s in rec.transcript.segments] == [(2.5, 3.5)]


def test_concurrent_ingest_of_same_source_is_serialized_by_lock(
    make_video: MakeVideo, settings: Settings, store: Store, backend: FakeBackend,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    runs: list[int] = []
    real = pipeline.extract_frames

    def counting(*a: Any, **k: Any) -> Any:
        runs.append(1)
        return real(*a, **k)

    monkeypatch.setattr(pipeline, "extract_frames", counting)
    results: list[VideoRecord] = []
    threads = [threading.Thread(
        target=lambda: results.append(run(make_video, settings, store, "talking_head_speech")))
        for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert len(results) == 3 and len({r.video_id for r in results}) == 1
    assert len(runs) == 1


def test_private_hosts_and_bad_sources_are_rejected_before_any_work(settings: Settings,
                                                                    store: Store) -> None:
    with pytest.raises(BlockedSource):
        ingest("http://127.0.0.1/x.mp4", IngestOptions(), settings, store, ProgressReporter())
    with pytest.raises(InvalidSource):
        ingest("file:///etc/passwd", IngestOptions(), settings, store, ProgressReporter())


def test_ingest_reports_stages(make_video: MakeVideo, settings: Settings, store: Store,
                               backend: FakeBackend) -> None:
    progress = ProgressReporter()
    ingest(str(make_video("talking_head_speech")), IngestOptions(), settings, store, progress)
    names = [n for n, _f in progress.history]
    assert names[0] == "validating" and names[-1] == "done"
    fractions = [f for _n, f in progress.history]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0


def test_ingest_runs_inside_a_job(make_video: MakeVideo, settings: Settings, store: Store,
                                  backend: FakeBackend) -> None:
    manager = JobManager(workers=1)
    try:
        source = str(make_video("fast_cut"))
        job = manager.submit(ingest_key(source, IngestOptions()), lambda p: ingest(
            source, IngestOptions(), settings, store, p))
        done = manager.wait(job.id, 120)
        assert done.state == "done" and isinstance(done.result, VideoRecord)
        assert done.progress == 1.0
    finally:
        manager.shutdown()


def test_ingest_key_is_stable_and_ignores_url_noise() -> None:
    a = ingest_key("https://x.com/watch?v=1&utm_source=a#t=3", IngestOptions())
    assert a == ingest_key("https://X.com/watch?v=1", IngestOptions())
    assert a != ingest_key("https://x.com/watch?v=2", IngestOptions())
    assert a != ingest_key("https://x.com/watch?v=1", IngestOptions(effort="high"))


def test_finalize_profile_marks_music_only_only_for_plain_general_videos() -> None:
    params = SamplingParams(0.3, 10.0, 120, 1024, 0.05, False, False)
    general = Profile("general", params, "no strong visual signature")
    out = finalize_profile(general, speech="none", has_audio=True, silence_ratio=0.2,
                           requested="auto")
    assert out.name == "music_only" and "no speech" in out.reason.lower()
    fast = Profile("fast_cut", params, "rapid cuts")
    kept = finalize_profile(fast, speech="none", has_audio=True, silence_ratio=0.2,
                            requested="auto")
    assert kept.name == "fast_cut" and "no speech" in kept.reason.lower()
    assert finalize_profile(general, "present", True, 0.2, "auto") == general
    assert finalize_profile(general, "none", True, 0.2, "slides").name == "general"
    assert finalize_profile(general, "none", False, None, "auto") == general


def test_quick_probe_local_file(make_video: MakeVideo, settings: Settings) -> None:
    info = quick_probe(str(make_video("embedded_subs")), settings)
    assert info["kind"] == "file"
    assert info["has_audio"] is True and info["has_video"] is True
    assert info["embedded_subtitle_langs"] == ["eng"]
    assert isinstance(info["duration"], float) and info["duration"] > 1
    assert info["estimated_processing_seconds"] >= 1


def test_quick_probe_remote_reports_subtitles_and_live(settings: Settings,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    class Ydl:
        def __init__(self, _o: dict[str, Any]) -> None: ...
        def __enter__(self) -> Ydl:
            return self
        def __exit__(self, *_e: object) -> None: ...
        def extract_info(self, _u: str, download: bool = False) -> dict[str, Any]:
            return {"title": "T", "uploader": "U", "duration": 600, "is_live": False,
                    "subtitles": {"en": [{}]}, "automatic_captions": {}}

    monkeypatch.setattr(yt_dlp, "YoutubeDL", Ydl)
    info = quick_probe("https://example.com/watch?v=1", settings)
    assert info["kind"] == "url" and info["subtitle_langs"] == ["en"]
    assert info["is_live"] is False and info["speech_source"] == "subtitles"


@pytest.mark.slow
def test_long_20min_ingest_completes_within_budget(make_video: MakeVideo, settings: Settings,
                                                   store: Store, backend: FakeBackend) -> None:
    def peak_mb() -> float:
        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return raw / (1024 * 1024) if sys.platform == "darwin" else raw / 1024

    before = peak_mb()
    began = time.monotonic()
    rec = run(make_video, settings, store, "long_20min")
    assert time.monotonic() - began < 240
    assert peak_mb() - before < 1024
    assert 1 <= len(rec.frames) <= 250
    assert rec.info.duration > 1100


def test_cancelled_ingest_stops_before_the_next_backend(make_video: MakeVideo, settings: Settings,
                                                        store: Store,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    started, release = threading.Event(), threading.Event()

    class Blocking(FakeBackend):
        def transcribe(self, audio: Path, language: str | None,
                       model: str) -> tuple[list[Segment], str | None]:
            started.set()
            release.wait(30)
            return super().transcribe(audio, language, model)

    first, second = Blocking(), FakeBackend()
    second.name = "second"
    monkeypatch.setattr(select_module, "available_backends", lambda: [first, second])
    manager = JobManager(workers=1)
    try:
        source = str(make_video("talking_head_speech"))
        job = manager.submit("k", lambda p: ingest(source, IngestOptions(), settings, store, p))
        assert started.wait(60)
        assert manager.cancel(job.id) is True
        release.set()
        assert manager.wait(job.id, 120).state == "cancelled"
        assert second.calls == 0
    finally:
        manager.shutdown()


def _fake_remote_fetch(monkeypatch: pytest.MonkeyPatch, make_video: MakeVideo,
                       calls: list[Any]) -> None:
    def fake(source: Any, dest: Path, options: Any, settings: Settings) -> FetchResult:
        calls.append(options)
        dest.mkdir(parents=True, exist_ok=True)
        video = dest / "source.mp4"
        shutil.copyfile(make_video("talking_head_speech"), video)
        return FetchResult(video_path=video, title="T", is_remote=True,
                           max_height=options.max_height)

    monkeypatch.setattr(pipeline, "fetch", fake)


URL = "https://example.com/watch?v=hq"


def test_a_higher_effort_refetches_the_download_at_higher_resolution(
    make_video: MakeVideo, settings: Settings, store: Store, backend: FakeBackend,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Any] = []
    _fake_remote_fetch(monkeypatch, make_video, calls)
    ingest(URL, IngestOptions(effort="medium"), settings, store, ProgressReporter())
    ingest(URL, IngestOptions(effort="high"), settings, store, ProgressReporter())
    assert [c.max_height for c in calls] == [720, 1080]


def test_a_lower_effort_reuses_a_sharper_download(make_video: MakeVideo, settings: Settings,
                                                  store: Store, backend: FakeBackend,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []
    _fake_remote_fetch(monkeypatch, make_video, calls)
    ingest(URL, IngestOptions(effort="medium"), settings, store, ProgressReporter())
    ingest(URL, IngestOptions(effort="low"), settings, store, ProgressReporter())
    assert len(calls) == 1


def test_different_subtitle_languages_refetch(make_video: MakeVideo, settings: Settings,
                                              store: Store, backend: FakeBackend,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []
    _fake_remote_fetch(monkeypatch, make_video, calls)
    ingest(URL, IngestOptions(langs=("en",)), settings, store, ProgressReporter())
    ingest(URL, IngestOptions(langs=("fr",)), settings, store, ProgressReporter())
    assert [c.langs for c in calls] == [("en",), ("fr",)]
