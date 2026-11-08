"""OCR backends and the OCR layer."""
from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from factories import make_info, make_record
from index_fakes import FakeEmbedder, FakeOcr, build_color_video
from video_lens.app import AppContext
from video_lens.config import Settings
from video_lens.index.backends import IndexBackends
from video_lens.index.build import ensure_layers
from video_lens.index.layers import IndexFiles
from video_lens.index.ocr_base import available_ocr
from video_lens.index.ocr_layer import build_ocr_layer
from video_lens.jobs import JobManager, ProgressReporter
from video_lens.models import Frame, IngestOptions, VideoRecord
from video_lens.pipeline import ingest
from video_lens.store import Store


def _record(count: int, step: float = 4.0) -> VideoRecord:
    frames = tuple(Frame(i, i * step, f"/tmp/vl-ocr/f{i}.jpg", "scene", 0.5) for i in range(count))
    return make_record(frames=frames, info=make_info(duration=count * step))


@pytest.fixture
def app(settings: Settings) -> Iterator[AppContext]:
    ctx = AppContext(settings, Store(settings.cache_dir), JobManager(2),
                     index=IndexBackends(embedder=FakeEmbedder()))
    yield ctx
    ctx.jobs.shutdown()


def test_ocr_layer_maps_frames_to_units(app: AppContext) -> None:
    rec = _record(3)
    engine = FakeOcr({"f0.jpg": "HELLO", "f1.jpg": "WORLD wide", "f2.jpg": "THIRD"})
    layer = build_ocr_layer(app, rec, engine, ProgressReporter())
    assert [(u.t, u.end, u.kind, u.text) for u in layer.units] == [
        (0.0, 4.0, "ocr", "HELLO"), (4.0, 8.0, "ocr", "WORLD wide"), (8.0, 12.0, "ocr", "THIRD")]
    assert layer.backend == "fake-ocr"


def test_short_text_dropped(app: AppContext) -> None:
    layer = build_ocr_layer(app, _record(3), FakeOcr({"f0.jpg": "a", "f1.jpg": "  ",
                                                      "f2.jpg": "ok!"}), ProgressReporter())
    assert [u.text for u in layer.units] == ["ok!"]


def test_consecutive_duplicate_text_merged(app: AppContext) -> None:
    same = {"f0.jpg": "Slide One", "f1.jpg": "slide  one", "f2.jpg": "SLIDE ONE",
            "f3.jpg": "Slide Two"}
    layer = build_ocr_layer(app, _record(4), FakeOcr(same), ProgressReporter())
    assert [(u.t, u.end, u.text) for u in layer.units] == [(0.0, 12.0, "Slide One"),
                                                          (12.0, 16.0, "Slide Two")]


def test_frame_failure_is_skipped(app: AppContext) -> None:
    engine = FakeOcr({"f0.jpg": "first", "f2.jpg": "third"}, fail_on={"f1.jpg"})
    layer = build_ocr_layer(app, _record(3), engine, ProgressReporter())
    assert [u.text for u in layer.units] == ["first", "third"]


def test_cap_limits_frames_read(app: AppContext) -> None:
    engine = FakeOcr()
    build_ocr_layer(app, _record(400, 1.0), engine, ProgressReporter())
    assert len(engine.calls) == 300


def test_vision_engine_unavailable_without_pyobjc(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "Vision", None)  # makes `import Vision` raise ImportError
    from video_lens.index.ocr_vision import AppleVisionOcr

    assert AppleVisionOcr().available() is False
    assert available_ocr() is None


def _two_layer_app(app: AppContext, ocr: FakeOcr | None) -> AppContext:
    backends = IndexBackends(embedder=FakeEmbedder(), ocr=ocr)
    return AppContext(app.settings, app.store, app.jobs, index=backends)


def _ingested(app: AppContext, tmp_path: Path) -> VideoRecord:
    video = build_color_video(tmp_path / "o.mp4", ["red", "green"], 3.0)
    return ingest(str(video), IngestOptions(transcribe=False), app.settings, app.store,
                  ProgressReporter())


def test_ensure_layers_unavailable_ocr_is_a_warning(app: AppContext, tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("video_lens.index.backends.available_ocr", lambda: None)
    rec = _ingested(app, tmp_path)
    text = ensure_layers(_two_layer_app(app, None), rec.video_id, ["embed", "ocr"],
                         ProgressReporter())
    assert "embed ✓" in text and "ocr ✗" in text and "no OCR engine" in text


def test_ensure_layers_builds_ocr_once(app: AppContext, tmp_path: Path) -> None:
    rec = _ingested(app, tmp_path)
    engine = FakeOcr({Path(f.path).name: f"text {f.index} here" for f in rec.frames})
    ctx = _two_layer_app(app, engine)
    first = ensure_layers(ctx, rec.video_id, ["embed", "ocr"], ProgressReporter())
    calls = len(engine.calls)
    ensure_layers(ctx, rec.video_id, ["embed", "ocr"], ProgressReporter())
    assert "ocr ✓" in first and calls > 0 and len(engine.calls) == calls
    layer = IndexFiles(app.store.video_dir(rec.video_id) / "index").load_text("ocr")
    assert layer is not None and layer.units


@pytest.mark.slow
def test_apple_vision_reads_rendered_text(tmp_path: Path) -> None:
    from video_lens.index.ocr_vision import AppleVisionOcr

    engine = AppleVisionOcr()
    if not engine.available():
        pytest.skip("Apple Vision is not available (needs macOS and `uv sync --extra ocr`)")
    img = Image.new("RGB", (900, 220), "white")
    ImageDraw.Draw(img).text((30, 60), "HELLO LENS", fill="black", font_size=96)
    path = tmp_path / "t.png"
    img.save(path)
    assert "HELLO" in engine.read(path).upper()
