"""Tests for frame signatures and near-duplicate removal."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from video_lens.dedup import dedup_frames, distance, local_change, signature
from video_lens.models import Frame


def _img(path: Path, color: tuple[int, int, int], box: bool = False,
         noise: int = 0) -> Frame:
    img = Image.new("RGB", (320, 180), color)
    if box:
        ImageDraw.Draw(img).rectangle((100, 110, 160, 124), fill=(255, 255, 255))
    if noise:
        px = img.load()
        for x in range(0, 320, 7):
            for y in range(0, 180, 5):
                px[x, y] = tuple(min(255, c + noise) for c in color)  # type: ignore[index]
    img.save(path, "JPEG", quality=92)
    return Frame(0, 0.0, str(path), "scene", 0.5)


def _frames(tmp_path: Path, specs: list[tuple[str, tuple[int, int, int], bool]]) -> list[Frame]:
    out = []
    for i, (name, color, box) in enumerate(specs):
        f = _img(tmp_path / f"{i}_{name}.jpg", color, box)
        out.append(Frame(i, float(i), f.path, "scene", 0.5))
    return out


def test_identical_images_are_duplicates(tmp_path: Path) -> None:
    a = _img(tmp_path / "a.jpg", (90, 90, 90))
    b = _img(tmp_path / "b.jpg", (90, 90, 90))
    assert distance(signature(a.path), signature(b.path)) < 0.001
    frames = [Frame(0, 0.0, a.path, "first", 1.0), Frame(1, 1.0, b.path, "scene", 0.4)]
    assert [f.index for f in dedup_frames(frames, threshold=0.05)] == [0]


def test_small_noise_is_still_a_duplicate(tmp_path: Path) -> None:
    a = _img(tmp_path / "a.jpg", (90, 90, 90))
    b = _img(tmp_path / "b.jpg", (90, 90, 90), noise=6)
    frames = [Frame(0, 0.0, a.path, "first", 1.0), Frame(1, 1.0, b.path, "scene", 0.4)]
    assert len(dedup_frames(frames, threshold=0.05)) == 1


def test_small_moving_box_is_not_deduplicated(tmp_path: Path) -> None:
    a = _img(tmp_path / "a.jpg", (96, 96, 96))
    b = _img(tmp_path / "b.jpg", (96, 96, 96), box=True)
    sa, sb = signature(a.path), signature(b.path)
    assert distance(sa, sb) < 0.05  # tiny globally ...
    assert local_change(sa, sb) > 0.2  # ... but large in one place
    frames = [Frame(0, 0.0, a.path, "first", 1.0), Frame(1, 1.0, b.path, "scene", 0.4)]
    assert len(dedup_frames(frames, threshold=0.05)) == 2


def test_a_b_a_pattern_keeps_each_shot_once(tmp_path: Path) -> None:
    red, blue = (220, 30, 30), (30, 30, 220)
    frames = _frames(tmp_path, [("a", red, False), ("b", blue, False), ("a2", red, False),
                                ("b2", blue, False), ("a3", red, False)])
    kept = dedup_frames(frames, threshold=0.05, window=4)
    assert [f.index for f in kept] == [0, 1]


def test_window_limits_how_far_back_a_repeat_is_remembered(tmp_path: Path) -> None:
    colors = [(220, 30, 30), (30, 220, 30), (30, 30, 220), (220, 220, 30), (30, 220, 220)]
    specs = [(f"c{i}", c, False) for i, c in enumerate(colors)] + [("again", colors[0], False)]
    frames = _frames(tmp_path, specs)
    assert len(dedup_frames(frames, threshold=0.05, window=2)) == 6  # forgotten, kept again
    assert len(dedup_frames(frames, threshold=0.05, window=8)) == 5  # remembered, dropped


def test_empty_input_and_first_frame_always_kept(tmp_path: Path) -> None:
    assert dedup_frames([], threshold=0.05) == []
    frames = _frames(tmp_path, [("a", (10, 10, 10), False)])
    assert dedup_frames(frames, threshold=0.99) == frames


def test_unreadable_frame_is_skipped_not_fatal(tmp_path: Path) -> None:
    good = _frames(tmp_path, [("a", (10, 10, 10), False)])
    bad = Frame(1, 1.0, str(tmp_path / "missing.jpg"), "scene", 0.5)
    assert dedup_frames([*good, bad], threshold=0.05) == good
