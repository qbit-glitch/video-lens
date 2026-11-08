"""Shared fixtures for the benchmark tests."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from video_lens.config import Settings, load_settings


@pytest.fixture(scope="session")
def tiny_clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 2-second silent 160x90 mp4."""
    path = tmp_path_factory.mktemp("clip") / "tiny.mp4"
    subprocess.run(  # noqa: S603
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         "testsrc2=s=160x90:r=10:d=2", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        check=True, timeout=60)
    return path


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return load_settings({"VIDEO_LENS_CACHE": str(tmp_path / "cache"),
                          "VIDEO_LENS_TOOL_TIMEOUT_S": "120"})
