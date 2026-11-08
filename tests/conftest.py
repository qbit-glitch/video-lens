"""Shared pytest fixtures for video-lens."""
from __future__ import annotations

from collections.abc import Callable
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


@pytest.fixture(scope="session")
def corpus_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One directory holding every synthetic video built during the session."""
    return tmp_path_factory.mktemp("corpus")


@pytest.fixture
def make_video(corpus_dir: Path) -> Callable[[str], Path]:
    """Return ``make_video(name)``: build (or reuse) one corpus category."""
    from corpus import CorpusUnavailable, build

    def _make(name: str) -> Path:
        try:
            return build(name, corpus_dir)
        except CorpusUnavailable as exc:
            pytest.skip(str(exc))

    return _make
