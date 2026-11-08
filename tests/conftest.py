"""Shared pytest fixtures for video-lens."""
from __future__ import annotations

from pathlib import Path

import pytest

from video_lens.config import Settings, load_settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings with an isolated temp cache and small limits."""
    return load_settings(
        {
            "VIDEO_LENS_CACHE": str(tmp_path / "cache"),
            "VIDEO_LENS_TOOL_TIMEOUT_S": "120",
            "VIDEO_LENS_WORKERS": "2",
        }
    )
