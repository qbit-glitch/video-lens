"""Test doubles and builders for the retrieval layer."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from video_lens.proc import find_tool, run_cmd

PALETTE: dict[str, tuple[int, int, int]] = {
    "red": (255, 0, 0), "green": (0, 128, 0), "blue": (0, 0, 255),
    "yellow": (255, 255, 0), "white": (255, 255, 255), "black": (0, 0, 0),
}
_NAMES = list(PALETTE)
FAKE_DIM = 8


def _one_hot(index: int) -> np.ndarray:
    vec = np.zeros(FAKE_DIM, dtype=np.float32)
    vec[index] = 1.0
    return vec


class FakeEmbedder:
    """Deterministic embedder: a frame maps to its nearest palette color, text to the first
    color word it contains (or a fixed fallback direction)."""

    name = "fake"
    dim = FAKE_DIM

    def __init__(self) -> None:
        self.image_calls = 0
        self.images_seen = 0
        self.text_calls: list[list[str]] = []

    def available(self) -> bool:
        return True

    def embed_images(self, frames: np.ndarray) -> np.ndarray:
        self.image_calls += 1
        self.images_seen += len(frames)
        means = frames.reshape(len(frames), -1, 3).mean(axis=1)
        palette = np.array([PALETTE[n] for n in _NAMES], dtype=np.float32)
        nearest = ((means[:, None, :] - palette[None]) ** 2).sum(axis=2).argmin(axis=1)
        return np.stack([_one_hot(int(i)) for i in nearest])

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        self.text_calls.append(list(texts))
        rows = []
        for text in texts:
            words = text.lower().split()
            hit = next((_NAMES.index(w) for w in words if w in PALETTE), FAKE_DIM - 1)
            rows.append(_one_hot(hit))
        return np.stack(rows)


def build_color_video(path: Path, colors: Sequence[str], seg: float,
                      size: str = "320x180") -> Path:
    """A silent video of solid-color segments, ``seg`` seconds each, in order."""
    inputs: list[str] = []
    for color in colors:
        inputs += ["-f", "lavfi", "-i", f"color=c={color}:s={size}:r=10:d={seg}"]
    graph = "".join(f"[{i}:v]" for i in range(len(colors))) + f"concat=n={len(colors)}:v=1:a=0[v]"
    run_cmd([find_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y", *inputs,
             "-filter_complex", graph, "-map", "[v]", "-pix_fmt", "yuv420p", "-c:v", "libx264",
             str(path)], timeout=120)
    return path


class FakeOcr:
    """OCR double: returns a preset text per file name; can fail on chosen files."""

    name = "fake-ocr"

    def __init__(self, by_name: dict[str, str] | None = None,
                 fail_on: set[str] | None = None) -> None:
        self.by_name = by_name or {}
        self.fail_on = fail_on or set()
        self.calls: list[str] = []

    def available(self) -> bool:
        return True

    def read(self, image: Path) -> str:
        self.calls.append(image.name)
        if image.name in self.fail_on:
            raise RuntimeError("ocr exploded")
        return self.by_name.get(image.name, "")


class FakeCaptioner:
    """Captioner double: a preset caption per file name; can fail on chosen files."""

    name = "fake-cap"

    def __init__(self, by_name: dict[str, str] | None = None,
                 fail_on: set[str] | None = None) -> None:
        self.by_name = by_name or {}
        self.fail_on = fail_on or set()
        self.calls: list[str] = []

    def available(self) -> bool:
        return True

    def caption(self, image: Path) -> str:
        self.calls.append(image.name)
        if image.name in self.fail_on:
            raise RuntimeError("caption exploded")
        return self.by_name.get(image.name, f"scene {image.stem}")
