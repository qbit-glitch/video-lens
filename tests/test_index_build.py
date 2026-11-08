"""Building the embedding layer and running index jobs."""
from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

from index_fakes import FakeEmbedder, build_color_video
from video_lens.app import AppContext
from video_lens.config import Settings
from video_lens.errors import IndexUnavailable, InvalidArgument, NotFound, NoVideoStream
from video_lens.index.backends import IndexBackends
from video_lens.index.build import build_embed_layer, ensure_layers, index_dir, submit_index
from video_lens.index.layers import IndexFiles
from video_lens.jobs import JobCancelled, JobManager, ProgressReporter
from video_lens.models import IngestOptions, VideoRecord, Window
from video_lens.pipeline import ingest
from video_lens.store import Store


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def app(settings: Settings, embedder: FakeEmbedder) -> Iterator[AppContext]:
    ctx = AppContext(settings, Store(settings.cache_dir), JobManager(2),
                     index=IndexBackends(embedder=embedder))
    yield ctx
    ctx.jobs.shutdown()


def _ingest(app: AppContext, video: Path, **opts: object) -> VideoRecord:
    options = IngestOptions(transcribe=False, **opts)  # type: ignore[arg-type]
    return ingest(str(video), options, app.settings, app.store, ProgressReporter())


@pytest.fixture
def rgb_record(app: AppContext, tmp_path: Path) -> VideoRecord:
    return _ingest(app, build_color_video(tmp_path / "rgb.mp4", ["red", "green", "blue"], 4.0))


def test_embed_layer_times_on_source_clock_with_window(app: AppContext, tmp_path: Path) -> None:
    video = build_color_video(tmp_path / "w.mp4", ["red", "green", "blue"], 4.0)
    rec = _ingest(app, video, window=Window(4.0, 10.0))
    layer = build_embed_layer(app, rec, ProgressReporter())
    assert layer.times.min() >= 4.0 and layer.times.max() <= 10.0
    assert layer.vectors.shape[0] == len(layer.times)


def test_embed_layer_includes_recorded_frames_and_is_sorted(app: AppContext,
                                                           rgb_record: VideoRecord) -> None:
    layer = build_embed_layer(app, rgb_record, ProgressReporter())
    assert len(layer.times) >= len(rgb_record.frames)
    assert (np.diff(layer.times) >= 0).all()
    assert layer.embedder == "fake"
    assert IndexFiles(index_dir(app, rgb_record.video_id)).load_embed() is not None


def test_audio_only_raises_no_video_stream(app: AppContext,
                                           make_video: Callable[[str], Path]) -> None:
    rec = _ingest(app, make_video("audio_only_m4a"))
    with pytest.raises(NoVideoStream) as err:
        build_embed_layer(app, rec, ProgressReporter())
    assert "video_search" in err.value.hint


def test_missing_source_raises_not_found_with_hint(app: AppContext, tmp_path: Path) -> None:
    video = build_color_video(tmp_path / "gone.mp4", ["red", "blue"], 2.0)
    rec = _ingest(app, video)
    video.unlink()
    with pytest.raises(NotFound) as err:
        build_embed_layer(app, rec, ProgressReporter())
    assert "video_ingest" in err.value.hint


def test_second_call_reuses_layer(app: AppContext, embedder: FakeEmbedder,
                                  rgb_record: VideoRecord) -> None:
    text = ensure_layers(app, rgb_record.video_id, ["embed"], ProgressReporter())
    seen = embedder.images_seen
    again = ensure_layers(app, rgb_record.video_id, ["embed"], ProgressReporter())
    assert embedder.images_seen == seen > 0
    assert "embed ✓" in text and again == text


def test_concurrent_builds_run_once(app: AppContext, embedder: FakeEmbedder,
                                    rgb_record: VideoRecord) -> None:
    errors: list[BaseException] = []

    def run() -> None:
        try:
            ensure_layers(app, rgb_record.video_id, ["embed"], ProgressReporter())
        except BaseException as exc:  # reported below
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    single = FakeEmbedder()
    other = AppContext(app.settings, app.store, app.jobs, index=IndexBackends(embedder=single))
    build_embed_layer(other, rgb_record, ProgressReporter())
    assert embedder.images_seen == single.images_seen
    assert IndexFiles(index_dir(app, rgb_record.video_id)).load_embed() is not None


def test_embedder_change_rebuilds_layer(app: AppContext, rgb_record: VideoRecord) -> None:
    ensure_layers(app, rgb_record.video_id, ["embed"], ProgressReporter())
    other = FakeEmbedder()
    other.name = "fake-v2"
    swapped = AppContext(app.settings, app.store, app.jobs, index=IndexBackends(embedder=other))
    ensure_layers(swapped, rgb_record.video_id, ["embed"], ProgressReporter())
    layer = IndexFiles(index_dir(app, rgb_record.video_id)).load_embed()
    assert layer is not None and layer.embedder == "fake-v2" and other.images_seen > 0


def test_unavailable_embedder_raises_index_unavailable(settings: Settings,
                                                       rgb_record: VideoRecord,
                                                       monkeypatch: pytest.MonkeyPatch,
                                                       app: AppContext) -> None:
    bare = AppContext(app.settings, app.store, app.jobs, index=IndexBackends())

    def boom(_settings: Settings) -> FakeEmbedder:
        raise IndexUnavailable("no model", hint="Run: video-lens-mcp --fetch-models")

    monkeypatch.setattr("video_lens.index.backends.get_embedder", boom)
    with pytest.raises(IndexUnavailable):
        ensure_layers(bare, rgb_record.video_id, ["embed"], ProgressReporter())


class _CancelAfter(ProgressReporter):
    def __init__(self, calls: int) -> None:
        super().__init__()
        self._left = calls

    def stage(self, name: str, fraction: float = 0.0) -> None:
        self._left -= 1
        if self._left < 0:
            raise JobCancelled

    def cancelled(self) -> bool:
        return self._left < 0


def test_cancel_stops_build_and_leaves_no_file(app: AppContext, rgb_record: VideoRecord) -> None:
    with pytest.raises(JobCancelled):
        build_embed_layer(app, rgb_record, _CancelAfter(1))
    assert IndexFiles(index_dir(app, rgb_record.video_id)).load_embed() is None


def test_unknown_layer_rejected(app: AppContext, rgb_record: VideoRecord) -> None:
    with pytest.raises(InvalidArgument):
        ensure_layers(app, rgb_record.video_id, ["nope"], ProgressReporter())


def test_ensure_layers_unknown_video_is_not_found(app: AppContext) -> None:
    with pytest.raises(NotFound):
        ensure_layers(app, "abcabcabcabc", ["embed"], ProgressReporter())


def test_store_keeps_ingest_window(app: AppContext, tmp_path: Path) -> None:
    video = build_color_video(tmp_path / "s.mp4", ["red", "green", "blue"], 4.0)
    rec = _ingest(app, video, window=Window(4.0, 10.0))
    assert app.store.load_window(rec.video_id) == (4.0, 10.0)
    assert app.store.load_window("abcabcabcabc") is None


def test_submit_index_job_returns_status_text(app: AppContext, rgb_record: VideoRecord) -> None:
    job = submit_index(app, rgb_record.video_id, ["embed"])
    done = app.jobs.wait(job.id, 30)
    assert done.state == "done" and isinstance(done.result, str)
    assert "embed ✓" in done.result


def test_reingest_with_new_options_rebuilds_index(app: AppContext, embedder: FakeEmbedder,
                                                  tmp_path: Path) -> None:
    video = build_color_video(tmp_path / "re.mp4", ["red", "green", "blue"], 4.0)
    windowed = _ingest(app, video, window=Window(4.0, 10.0))
    ensure_layers(app, windowed.video_id, ["embed"], ProgressReporter())
    first = IndexFiles(index_dir(app, windowed.video_id)).load_embed()
    assert first is not None and first.times.min() >= 4.0
    full = _ingest(app, video)  # same video id, different options: frames and window change
    assert full.video_id == windowed.video_id and full.options_fp != windowed.options_fp
    seen = embedder.images_seen
    ensure_layers(app, full.video_id, ["embed"], ProgressReporter())
    rebuilt = IndexFiles(index_dir(app, full.video_id)).load_embed(full.options_fp)
    assert rebuilt is not None and rebuilt.times.min() < 1.0
    assert embedder.images_seen > seen


def test_delete_during_build_does_not_resurrect_directory(app: AppContext,
                                                          rgb_record: VideoRecord) -> None:
    class Deleting(FakeEmbedder):
        def embed_images(self, frames: np.ndarray) -> np.ndarray:
            app.store.delete(rgb_record.video_id)
            return super().embed_images(frames)

    ctx = AppContext(app.settings, app.store, app.jobs, index=IndexBackends(embedder=Deleting()))
    with pytest.raises(NotFound):
        build_embed_layer(ctx, rgb_record, ProgressReporter())
    assert not (app.store.root / rgb_record.video_id).exists()


def test_build_touches_video_so_it_is_not_the_lru_victim(app: AppContext,
                                                         rgb_record: VideoRecord) -> None:
    import os

    marker = app.store.root / rgb_record.video_id / ".last_used"
    os.utime(marker, (1.0, 1.0))
    build_embed_layer(app, rgb_record, ProgressReporter())
    assert marker.stat().st_mtime > 1_000_000
