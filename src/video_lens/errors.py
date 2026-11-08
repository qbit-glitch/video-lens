"""Coded errors surfaced to MCP clients.

Every expected failure is a :class:`VideoLensError` with a stable ``code`` and a
human ``hint``, so Claude gets an actionable message instead of a traceback.
"""
from __future__ import annotations

__all__ = [
    "BlockedSource",
    "DownloadFailed",
    "ExtractionFailed",
    "IndexUnavailable",
    "InvalidArgument",
    "InvalidSource",
    "NoVideoStream",
    "NotFound",
    "ToolMissing",
    "ToolTimeout",
    "TooLong",
    "TranscriptionFailed",
    "VideoLensError",
    "error_payload",
]


class VideoLensError(Exception):
    """Base class: ``code`` is stable and machine-readable, ``hint`` says what to try."""

    default_code = "error"

    def __init__(self, message: str, *, hint: str = "", code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.code = code or self.default_code

    def __str__(self) -> str:
        text = f"[{self.code}] {self.message}"
        return f"{text} ({self.hint})" if self.hint else text


class IndexUnavailable(VideoLensError):
    default_code = "index_unavailable"


class InvalidArgument(VideoLensError):
    default_code = "invalid_argument"


class InvalidSource(VideoLensError):
    default_code = "invalid_source"


class BlockedSource(VideoLensError):
    default_code = "blocked_source"


class NotFound(VideoLensError):
    default_code = "not_found"


class DownloadFailed(VideoLensError):
    default_code = "download_failed"


class NoVideoStream(VideoLensError):
    default_code = "no_video_stream"


class ToolMissing(VideoLensError):
    default_code = "tool_missing"


class TranscriptionFailed(VideoLensError):
    default_code = "transcription_failed"


class ExtractionFailed(VideoLensError):
    default_code = "extraction_failed"


class ToolTimeout(VideoLensError):
    default_code = "tool_timeout"


class TooLong(VideoLensError):
    default_code = "too_long"


def error_payload(exc: VideoLensError) -> dict[str, str]:
    """Return the JSON-safe form of an error."""
    return {"code": exc.code, "message": exc.message, "hint": exc.hint}
