"""Dense frame sampling for the embedding index."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from index_fakes import FakeEmbedder, build_color_video
from video_lens.config import Settings
from video_lens.index.embed_base import INPUT_SIZE
from video_lens.index.sampler import iter_batches, load_frame_files, plan_interval
from video_lens.models import Frame


def _collect(video: Path, win: tuple[float, float], interval: float, settings: Settings,
             batch: int = 3) -> tuple[np.ndarray, np.ndarray]:
    parts = list(iter_batches(video, win, interval, batch, settings))
    return (np.concatenate([t for t, _ in parts]), np.concatenate([f for _, f in parts]))


def test_plan_interval_caps_frame_count() -> None:
    assert plan_interval(3600.0, 1800) == 2.0
    assert plan_interval(100.0, 1800) == 0.5


def test_batches_cover_window_with_source_clock_times(tmp_path: Path, settings: Settings) -> None:
    video = build_color_video(tmp_path / "v.mp4", ["red", "green", "blue"], 2.0)
    times, frames = _collect(video, (2.0, 6.0), 1.0, settings)
    assert times.tolist() == [2.0, 3.0, 4.0, 5.0]
    hot = FakeEmbedder().embed_images(frames).argmax(axis=1).tolist()
    assert hot == [1, 1, 2, 2]  # green, green, blue, blue (palette order red, green, blue)


def test_batch_shape_and_dtype(tmp_path: Path, settings: Settings) -> None:
    video = build_color_video(tmp_path / "v.mp4", ["red", "blue"], 2.0)
    parts = list(iter_batches(video, (0.0, 4.0), 1.0, 3, settings))
    assert [len(t) for t, _ in parts] == [3, 1]
    t, f = parts[0]
    assert f.shape == (3, INPUT_SIZE, INPUT_SIZE, 3) and f.dtype == np.uint8
    assert t.dtype == np.float32


def test_cancel_stops_early(tmp_path: Path, settings: Settings) -> None:
    video = build_color_video(tmp_path / "v.mp4", ["red", "green", "blue"], 4.0)
    seen = 0

    def cancelled() -> bool:
        return seen >= 1

    parts = []
    for batch in iter_batches(video, (0.0, 12.0), 0.5, 4, settings, cancelled):
        parts.append(batch)
        seen += 1
    assert 1 <= len(parts) < 6


def test_rotated_video_is_upright(make_video: Callable[[str], Path], settings: Settings) -> None:
    video = make_video("rotated_90")
    _t, frames = next(iter_batches(video, (0.0, 2.0), 1.0, 2, settings))
    assert frames.shape[1:] == (INPUT_SIZE, INPUT_SIZE, 3)
    assert frames.mean() > 5  # not a black frame


def test_load_frame_files_skips_unreadable(tmp_path: Path) -> None:
    good = tmp_path / "a.jpg"
    Image.new("RGB", (640, 360), "red").save(good)
    frames = [Frame(0, 1.5, str(good), "scene", 0.5), Frame(1, 3.0, str(tmp_path / "x.jpg"),
                                                           "scene", 0.4)]
    times, arr = load_frame_files(frames)
    assert times.tolist() == [1.5]
    assert arr.shape == (1, INPUT_SIZE, INPUT_SIZE, 3)
    assert arr[0, 0, 0, 0] > 250 and arr[0, 0, 0, 1:].max() < 5  # JPEG is lossy


def test_noisy_stderr_does_not_stall_sampling(tmp_path: Path, settings: Settings,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from dataclasses import replace

    import video_lens.index.sampler as sampler

    script = ("import sys\n"
              "sys.stderr.write('x' * 400000)\n"
              "sys.stderr.flush()\n"
              "sys.stdout.buffer.write(bytes(224 * 224 * 3 * 3))\n")
    monkeypatch.setattr(sampler, "_command", lambda *_a: [sys.executable, "-c", script])
    quick = replace(settings, tool_timeout_s=5)
    parts = list(sampler.iter_batches(tmp_path / "v.mp4", (0.0, 3.0), 1.0, 3, quick))
    assert sum(len(t) for t, _ in parts) == 3
