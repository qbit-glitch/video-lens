"""Tests for Settings loading."""
from __future__ import annotations

from pathlib import Path

import pytest

from video_lens.config import load_settings
from video_lens.errors import InvalidArgument


def test_defaults_and_env_override() -> None:
    s = load_settings({})
    assert s.whisper_model == "small"
    assert s.workers == 2
    assert s.max_duration_s == 43200
    assert s.cache_max_gb == 20.0
    assert s.allow_private_hosts is False
    assert s.allowed_roots == ()
    assert s.cache_dir == Path("~/.cache/video-lens").expanduser()
    assert load_settings({"VIDEO_LENS_WORKERS": "4"}).workers == 4


def test_bad_values_raise_invalid_argument() -> None:
    with pytest.raises(InvalidArgument):
        load_settings({"VIDEO_LENS_WORKERS": "four"})
    with pytest.raises(InvalidArgument):
        load_settings({"VIDEO_LENS_WORKERS": "0"})
    with pytest.raises(InvalidArgument):
        load_settings({"VIDEO_LENS_CACHE_MAX_GB": "-1"})


def test_roots_and_private_hosts_parse() -> None:
    s = load_settings(
        {"VIDEO_LENS_ALLOWED_ROOTS": "/tmp:/var", "VIDEO_LENS_ALLOW_PRIVATE_HOSTS": "1"}
    )
    assert s.allowed_roots == (Path("/tmp"), Path("/var"))
    assert s.allow_private_hosts is True
