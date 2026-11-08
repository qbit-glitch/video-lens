"""Tests for the error hierarchy."""
from __future__ import annotations

from video_lens.errors import (
    BlockedSource,
    DownloadFailed,
    InvalidArgument,
    NotFound,
    VideoLensError,
    error_payload,
)


def test_str_and_payload() -> None:
    exc = DownloadFailed("Private video", hint="Pass cookies_from_browser.", code="private")
    assert str(exc) == "[private] Private video (Pass cookies_from_browser.)"
    assert error_payload(exc) == {
        "code": "private", "message": "Private video", "hint": "Pass cookies_from_browser.",
    }


def test_subclasses_have_default_codes_and_share_a_base() -> None:
    for cls, code in [(InvalidArgument, "invalid_argument"), (NotFound, "not_found"),
                      (BlockedSource, "blocked_source")]:
        exc = cls("msg")
        assert isinstance(exc, VideoLensError)
        assert exc.code == code
    assert str(NotFound("x")) == "[not_found] x"
