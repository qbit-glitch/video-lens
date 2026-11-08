"""Captioner backends and the caption layer."""
from __future__ import annotations

import platform
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from factories import make_info, make_record
from index_fakes import FakeCaptioner, FakeEmbedder, build_color_video
from video_lens.app import AppContext
from video_lens.config import Settings, load_settings
from video_lens.index.backends import IndexBackends
from video_lens.index.build import ensure_layers
from video_lens.index.caption_layer import build_caption_layer
from video_lens.index.caption_mlx import MlxVlmCaptioner
from video_lens.index.layers import IndexFiles
from video_lens.jobs import JobCancelled, JobManager, ProgressReporter
from video_lens.models import Frame, IngestOptions, VideoRecord
from video_lens.pipeline import ingest
from video_lens.store import Store


def _record(count: int, step: float = 4.0) -> VideoRecord:
    frames = tuple(Frame(i, i * step, f"/tmp/vl-cap/f{i}.jpg", "scene", 0.5) for i in range(count))
    return make_record(frames=frames, info=make_info(duration=count * step))


@pytest.fixture
def app(settings: Settings) -> Iterator[AppContext]:
    ctx = AppContext(settings, Store(settings.cache_dir), JobManager(2),
                     index=IndexBackends(embedder=FakeEmbedder()))
    yield ctx
    ctx.jobs.shutdown()


def test_caption_layer_respects_frame_cap(app: AppContext) -> None:
    small = AppContext(replace(app.settings, caption_max_frames=5), app.store, app.jobs)
    cap = FakeCaptioner()
    layer = build_caption_layer(small, _record(40), cap, ProgressReporter())
    assert len(cap.calls) == 5 and len(layer.units) == 5
    assert layer.backend == "fake-cap" and all(u.kind == "caption" for u in layer.units)


def test_text_none_stripped_and_text_kept(app: AppContext) -> None:
    cap = FakeCaptioner({"f0.jpg": "A red room.\nText: none",
                         "f1.jpg": "A slide.\nText: Quarterly results",
                         "f2.jpg": "  "})
    layer = build_caption_layer(app, _record(3), cap, ProgressReporter())
    assert [u.text for u in layer.units] == ["A red room.", "A slide. Text: Quarterly results"]
    assert (layer.units[0].t, layer.units[0].end) == (0.0, 4.0)


def test_failed_frame_skipped(app: AppContext) -> None:
    cap = FakeCaptioner({"f0.jpg": "first", "f2.jpg": "third"}, fail_on={"f1.jpg"})
    layer = build_caption_layer(app, _record(3), cap, ProgressReporter())
    assert [u.text for u in layer.units] == ["first", "third"]


class _CancelAt(ProgressReporter):
    def __init__(self, calls: int) -> None:
        super().__init__()
        self._left = calls

    def stage(self, name: str, fraction: float = 0.0) -> None:
        self._left -= 1
        if self._left < 0:
            raise JobCancelled


def test_cancel_between_frames(app: AppContext) -> None:
    cap = FakeCaptioner()
    with pytest.raises(JobCancelled):
        build_caption_layer(app, _record(10), cap, _CancelAt(3))
    assert len(cap.calls) == 3


def _ingested(app: AppContext, tmp_path: Path) -> VideoRecord:
    video = build_color_video(tmp_path / "c.mp4", ["red", "green"], 3.0)
    return ingest(str(video), IngestOptions(transcribe=False), app.settings, app.store,
                  ProgressReporter())


def _with(app: AppContext, cap: FakeCaptioner | None, settings: Settings | None = None
          ) -> AppContext:
    return AppContext(settings or app.settings, app.store, app.jobs,
                      index=IndexBackends(embedder=FakeEmbedder(), captioner=cap))


def test_auto_flag_controls_default_layers(app: AppContext, tmp_path: Path) -> None:
    rec = _ingested(app, tmp_path)
    off = FakeCaptioner()
    ensure_layers(_with(app, off), rec.video_id, ["embed"], ProgressReporter())
    assert off.calls == []
    on = FakeCaptioner()
    auto = replace(app.settings, captions_auto=True)
    text = ensure_layers(_with(app, on, auto), rec.video_id, ["embed"], ProgressReporter())
    assert on.calls and "captions ✓" in text
    layer = IndexFiles(app.store.video_dir(rec.video_id) / "index").load_text("captions")
    assert layer is not None and layer.units


def test_explicit_captions_without_captioner_is_a_warning(app: AppContext, tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("video_lens.index.backends.available_captioner", lambda _s: None)
    rec = _ingested(app, tmp_path)
    text = ensure_layers(_with(app, None), rec.video_id, ["embed", "captions"],
                         ProgressReporter())
    assert "captions ✗" in text and "no captioning model" in text


def test_mlx_unavailable_off_apple_silicon(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    assert MlxVlmCaptioner(load_settings({})).available() is False


def _real_ready() -> bool:
    try:
        return MlxVlmCaptioner(load_settings({})).available()
    except ImportError:
        return False


@pytest.mark.slow
def test_real_caption_mentions_color(tmp_path: Path) -> None:
    if not _real_ready():
        pytest.skip("mlx-vlm or its model is missing (uv sync --extra captions; --fetch-models)")
    path = tmp_path / "red.jpg"
    Image.new("RGB", (448, 252), (220, 20, 20)).save(path)
    text = MlxVlmCaptioner(load_settings({})).caption(path).lower()
    assert "red" in text


def test_caption_model_is_shared_between_instances(monkeypatch: pytest.MonkeyPatch,
                                                   settings: Settings) -> None:
    from video_lens.index import caption_mlx

    opened: list[str] = []

    def fake_open(s: Settings) -> tuple[str, str, str]:
        opened.append(s.caption_model)
        return ("model", "processor", "config")

    monkeypatch.setattr(caption_mlx, "_open_model", fake_open)
    monkeypatch.setattr(caption_mlx, "_LOADED", {})
    MlxVlmCaptioner(settings).load()
    MlxVlmCaptioner(settings).load()
    assert opened == [settings.caption_model]


def test_missing_model_hint_names_the_caption_download_flag(app: AppContext, tmp_path: Path,
                                                           monkeypatch: pytest.MonkeyPatch
                                                           ) -> None:
    monkeypatch.setattr("video_lens.index.backends.available_captioner", lambda _s: None)
    rec = _ingested(app, tmp_path)
    text = ensure_layers(_with(app, None), rec.video_id, ["embed", "captions"],
                         ProgressReporter())
    assert "--fetch-captions" in text and "--fetch-models" not in text
