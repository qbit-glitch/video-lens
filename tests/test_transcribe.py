"""Tests for the speech chain: subtitles first, silence gate, pluggable backends."""
from __future__ import annotations

import wave
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from video_lens.config import Settings
from video_lens.fetch import FetchOptions, fetch
from video_lens.jobs import JobCancelled
from video_lens.models import Segment, Transcript, VideoInfo, Window
from video_lens.probe import probe_file
from video_lens.proc import run_cmd
from video_lens.security import Source
from video_lens.transcribe import select as select_module
from video_lens.transcribe.audio import extract_audio, speech_activity, split_wav
from video_lens.transcribe.base import BACKENDS, convert_segments
from video_lens.transcribe.select import drop_hallucinations, transcribe_video

MakeVideo = Callable[[str], Path]
ROLLING = ("WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nhello everyone\n\n"
           "00:00:02.000 --> 00:00:02.010\nhello everyone\n\n"
           "00:00:02.010 --> 00:00:04.000\nhello everyone\nwelcome to the show\n")


class FakeBackend:
    """Records calls and returns canned segments (relative to each audio chunk)."""

    def __init__(self, name: str = "fake", segments: list[Segment] | None = None,
                 error: Exception | None = None, language: str | None = "en") -> None:
        self.name = name
        self.segments = segments if segments is not None else [Segment(0.5, 1.5, "hello there")]
        self.error = error
        self.language = language
        self.calls: list[tuple[Path, str | None]] = []

    def available(self) -> bool:
        return True

    def transcribe(self, audio: Path, language: str | None, model: str) -> tuple[list[Segment],
                                                                                  str | None]:
        self.calls.append((audio, language))
        if self.error is not None:
            raise self.error
        return list(self.segments), self.language


def _run(make_video: MakeVideo, settings: Settings, name: str, backends: list[FakeBackend],
         win: tuple[float, float] | None = None,
         subs: dict[str, Path] | None = None) -> Transcript:
    video = make_video(name)
    info = probe_file(video, settings)
    window = win or Window(None, None).resolve(info.duration)
    return transcribe_video(video, info, window, subs or {}, (), settings, backends=backends)


@pytest.mark.parametrize("name", ["silent_no_audio_stream", "silent_track", "music_only"])
def test_non_speech_audio_gives_speech_none_and_never_calls_a_backend(
    name: str, make_video: MakeVideo, settings: Settings
) -> None:
    backend = FakeBackend(segments=[Segment(0, 1, "INVENTED TEXT")])
    transcript = _run(make_video, settings, name, [backend])
    assert transcript.speech == "none"
    assert transcript.source == "none"
    assert transcript.segments == ()
    assert backend.calls == []


def test_subtitles_win_over_whisper_and_backend_not_called(make_video: MakeVideo,
                                                           settings: Settings,
                                                           tmp_path: Path) -> None:
    video = make_video("sidecar_srt")
    fetched = fetch(Source("file", str(video)), tmp_path / "d", FetchOptions(), settings)
    subs = fetched.subtitle_files
    backend = FakeBackend()
    transcript = _run(make_video, settings, "sidecar_srt", [backend], subs=subs)
    assert transcript.source == "subtitles:manual"
    assert transcript.speech == "present"
    assert [s.text for s in transcript.segments][0] == "Hello from the subtitle track."
    assert backend.calls == []


def test_embedded_subtitles_used_when_no_sidecar(make_video: MakeVideo,
                                                 settings: Settings) -> None:
    backend = FakeBackend()
    transcript = _run(make_video, settings, "embedded_subs", [backend])
    assert transcript.source == "subtitles:manual"
    assert transcript.segments[0].text == "Hello from the subtitle track."
    assert backend.calls == []


def test_auto_subtitles_are_collapsed_and_labelled(make_video: MakeVideo, settings: Settings,
                                                   tmp_path: Path) -> None:
    sub = tmp_path / "source.en.vtt"
    sub.write_text(ROLLING)
    transcript = _run(make_video, settings, "talking_head_speech", [FakeBackend()],
                      subs={"auto:en": sub})
    assert transcript.source == "subtitles:auto"
    assert transcript.language == "en"
    assert [s.text for s in transcript.segments] == ["hello everyone", "welcome to the show"]


def test_subtitles_outside_the_window_fall_through_to_speech_recognition(
    make_video: MakeVideo, settings: Settings, tmp_path: Path
) -> None:
    sub = tmp_path / "source.en.vtt"
    sub.write_text(ROLLING)  # cues only cover 0-4 s
    backend = FakeBackend()
    transcript = _run(make_video, settings, "talking_head_speech", [backend], win=(8.0, 14.0),
                      subs={"manual:en": sub})
    assert transcript.source == "fake"
    assert len(backend.calls) == 1


def test_window_timestamps_are_on_source_clock(make_video: MakeVideo, settings: Settings) -> None:
    backend = FakeBackend(segments=[Segment(0.5, 1.5, "hi")])
    transcript = _run(make_video, settings, "talking_head_speech", [backend], win=(2.0, 6.0))
    assert transcript.speech == "present"
    assert [(s.start, s.end) for s in transcript.segments] == [(2.5, 3.5)]


def test_language_detected_on_first_chunk_is_returned(make_video: MakeVideo,
                                                      settings: Settings) -> None:
    backend = FakeBackend(language="fr")
    transcript = _run(make_video, settings, "talking_head_speech", [backend])
    assert transcript.language == "fr"
    assert transcript.source == "fake"


def test_backend_failure_falls_through_to_next_and_then_unknown(make_video: MakeVideo,
                                                                settings: Settings) -> None:
    broken = FakeBackend("broken", error=RuntimeError("model download failed"))
    good = FakeBackend("good")
    transcript = _run(make_video, settings, "talking_head_speech", [broken, good])
    assert transcript.source == "good"
    assert len(broken.calls) == 1
    both_broken = _run(make_video, settings, "talking_head_speech",
                       [broken, FakeBackend("b2", error=OSError("disk"))])
    assert (both_broken.speech, both_broken.source, both_broken.segments) == ("unknown", "none", ())


def test_no_available_backend_gives_unknown(make_video: MakeVideo, settings: Settings) -> None:
    transcript = _run(make_video, settings, "talking_head_speech", [])
    assert (transcript.speech, transcript.source) == ("unknown", "none")


def test_audio_only_file_is_transcribed(make_video: MakeVideo, settings: Settings) -> None:
    backend = FakeBackend()
    transcript = _run(make_video, settings, "wav_no_video", [backend])
    assert transcript.speech == "present"
    assert len(backend.calls) == 1


def test_hallucinated_repeats_and_empty_segments_dropped() -> None:
    thanks = [Segment(i, i + 1, "Thank you.") for i in range(6)]
    segments = [*thanks, Segment(7, 8, "hello there"), Segment(8, 9, "  "), Segment(9, 10, "..."),
                Segment(10, 11, "no"), Segment(11, 12, "no"), Segment(12, 13, "no")]
    kept = [s.text for s in drop_hallucinations(segments)]
    assert kept == ["Thank you.", "hello there", "no", "no", "no"]


def test_convert_segments_drops_high_no_speech_prob_and_keeps_missing_attr() -> None:
    raw = [SimpleNamespace(start=0.0, end=1.0, text=" keep me ", no_speech_prob=0.1),
           SimpleNamespace(start=1.0, end=2.0, text="drop me", no_speech_prob=0.9),
           SimpleNamespace(start=2.0, end=3.0, text="no attr"),
           SimpleNamespace(start=3.0, end=3.0, text="zero length")]
    out = convert_segments(raw)
    assert [s.text for s in out] == ["keep me", "no attr"]


def test_registry_lists_the_real_backends() -> None:
    import video_lens.transcribe.faster  # noqa: F401
    import video_lens.transcribe.mlx  # noqa: F401

    assert {"faster-whisper", "mlx-whisper"} <= set(BACKENDS)


def _wav(tmp_path: Path, name: str, lavfi: str, seconds: int = 5) -> Path:
    out = tmp_path / name
    run_cmd(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", lavfi,
             "-t", str(seconds), "-ac", "1", "-ar", "16000", str(out)], timeout=60)
    return out


def test_speech_activity_separates_speech_from_tones_noise_and_silence(
    make_video: MakeVideo, settings: Settings, tmp_path: Path
) -> None:
    video = make_video("talking_head_speech")
    info = probe_file(video, settings)
    speech = extract_audio(video, tmp_path / "s.wav", (0.0, info.duration), settings)
    assert speech is not None
    assert speech_activity(speech, settings) > 0.2
    for name, graph in {"tone": "sine=f=440", "silence": "anullsrc=r=16000:cl=mono",
                        "noise": "anoisesrc=c=white:a=0.3"}.items():
        assert speech_activity(_wav(tmp_path, f"{name}.wav", graph), settings) < 0.02, name


def test_extract_audio_returns_none_without_audio_and_cuts_the_window(
    make_video: MakeVideo, settings: Settings, tmp_path: Path
) -> None:
    assert extract_audio(make_video("silent_no_audio_stream"), tmp_path / "n.wav", (0.0, 3.0),
                         settings) is None
    out = extract_audio(make_video("talking_head_speech"), tmp_path / "w.wav", (2.0, 5.0), settings)
    assert out is not None
    with wave.open(str(out)) as w:
        assert (w.getframerate(), w.getnchannels()) == (16000, 1)
        assert w.getnframes() / 16000 == pytest.approx(3.0, abs=0.1)


def test_split_wav_makes_chunks_with_offsets(tmp_path: Path) -> None:
    source = _wav(tmp_path, "long.wav", "sine=f=300", seconds=25)
    chunks = split_wav(source, 10.0, tmp_path / "chunks")
    assert [offset for offset, _p in chunks] == [0.0, 10.0, 20.0]
    with wave.open(str(chunks[-1][1])) as w:
        assert w.getnframes() / 16000 == pytest.approx(5.0, abs=0.05)
    assert len(split_wav(source, 600.0, tmp_path / "one")) == 1


def test_chunking_restores_offsets_and_reports_progress(tmp_path: Path, settings: Settings,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    video = _wav(tmp_path, "long.wav", "sine=f=300", seconds=1500)  # 25 minutes
    info: VideoInfo = probe_file(video, settings)
    monkeypatch.setattr(select_module, "speech_activity", lambda *_a, **_k: 1.0)
    backend = FakeBackend(segments=[Segment(1.0, 2.0, "chunk text")])
    seen: list[float] = []
    transcript = transcribe_video(video, info, (0.0, info.duration), {}, (), settings,
                                  progress=seen.append, backends=[backend])
    assert len(backend.calls) == 3
    assert [s.start for s in transcript.segments] == [1.0, 601.0, 1201.0]
    assert seen == sorted(seen) and seen[-1] == pytest.approx(1.0)


@pytest.mark.slow
def test_real_faster_whisper_tiny_transcribes_spoken_corpus_clip(make_video: MakeVideo,
                                                                settings: Settings) -> None:
    from dataclasses import replace

    from video_lens.transcribe.faster import FasterWhisperBackend

    backend = FasterWhisperBackend()
    assert backend.available()
    video = make_video("talking_head_speech")
    info = probe_file(video, settings)
    tiny = replace(settings, whisper_model="tiny")
    transcript = transcribe_video(video, info, (0.0, info.duration), {}, (), tiny,
                                  backends=[backend])
    text = " ".join(s.text for s in transcript.segments).lower()
    assert transcript.speech == "present"
    assert "fox" in text or "brown" in text, text
    assert transcript.language == "en"


def test_faster_backend_passes_samples_not_a_file_path(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """faster-whisper decodes paths through PyAV, which broke on PyAV 19; samples avoid that."""
    import numpy as np

    from video_lens.transcribe.faster import FasterWhisperBackend

    wav = _wav(tmp_path, "s.wav", "sine=f=300", seconds=2)
    seen: dict[str, object] = {}

    class FakeModel:
        def transcribe(self, audio: object, **kwargs: object) -> tuple[list[object], object]:
            seen["audio"], seen["kwargs"] = audio, kwargs
            segment = SimpleNamespace(start=0.0, end=1.0, text="hi", no_speech_prob=0.0)
            return [segment], SimpleNamespace(language="en")

    monkeypatch.setitem(FasterWhisperBackend._models, "fake", FakeModel())
    segments, language = FasterWhisperBackend().transcribe(wav, None, "fake")
    audio = seen["audio"]
    assert isinstance(audio, np.ndarray) and audio.dtype == np.float32
    assert len(audio) == pytest.approx(2 * 16000, abs=200)
    assert seen["kwargs"]["vad_filter"] is True  # type: ignore[index]
    assert seen["kwargs"]["condition_on_previous_text"] is False  # type: ignore[index]
    assert [s.text for s in segments] == ["hi"]
    assert language == "en"


def test_unusable_subtitle_file_falls_back_to_the_next_candidate(
    make_video: MakeVideo, settings: Settings, tmp_path: Path
) -> None:
    empty = tmp_path / "source.fr.vtt"
    empty.write_text("WEBVTT\n")  # parses to zero cues
    usable = tmp_path / "source.en.vtt"
    usable.write_text(ROLLING)
    backend = FakeBackend()
    transcript = _run(make_video, settings, "talking_head_speech", [backend],
                      subs={"manual:fr": empty, "auto:en": usable})
    assert transcript.source == "subtitles:auto"
    assert [s.text for s in transcript.segments] == ["hello everyone", "welcome to the show"]
    assert backend.calls == []


def test_cancellation_is_not_swallowed_by_the_backend_chain(make_video: MakeVideo,
                                                            settings: Settings) -> None:
    """A cancelled job must stop, not fall through to the next backend and redo the work."""
    first, second = FakeBackend("first"), FakeBackend("second")

    def cancel(_fraction: float) -> None:
        raise JobCancelled

    video = make_video("talking_head_speech")
    info = probe_file(video, settings)
    with pytest.raises(JobCancelled):
        transcribe_video(video, info, (0.0, info.duration), {}, (), settings, progress=cancel,
                         backends=[first, second])
    assert len(first.calls) == 1 and second.calls == []


def test_marker_only_subtitles_fall_through_to_the_speech_gate(
    make_video: MakeVideo, settings: Settings, tmp_path: Path
) -> None:
    """YouTube auto-captions of music are just [Music] cues; that is not speech."""
    sub = tmp_path / "source.en.vtt"
    sub.write_text("WEBVTT\n\n00:00:00.000 --> 00:00:03.000\n[Music]\n\n"
                   "00:00:03.000 --> 00:00:06.000\n♪♪\n\n"
                   "00:00:06.000 --> 00:00:08.000\n[Applause]\n")
    backend = FakeBackend()
    transcript = _run(make_video, settings, "music_only", [backend], subs={"auto:en": sub})
    assert (transcript.speech, transcript.source, transcript.segments) == ("none", "none", ())
    assert backend.calls == []


@pytest.mark.slow
def test_modulated_music_does_not_become_text(tmp_path: Path, settings: Settings) -> None:
    """Rhythmic music passes the energy gate; the real backends must not invent text."""
    from dataclasses import replace

    notes = ("aevalsrc=0.3*sin(2*PI*220*t)*(0.6+0.4*sin(2*PI*3*t))"
             "+0.25*sin(2*PI*330*t)*(0.5+0.5*sin(2*PI*5*t))"
             "+0.1*sin(2*PI*880*t)*abs(sin(2*PI*2*t)):s=16000")
    wav = _wav(tmp_path, "music.wav", notes, seconds=25)
    info = probe_file(wav, settings)
    transcript = transcribe_video(wav, info, (0.0, info.duration), {}, (),
                                  replace(settings, whisper_model="tiny"))
    assert transcript.segments == ()
    assert transcript.speech in {"none", "unknown"}
