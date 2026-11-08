"""Turn raw downloader error text into a stable code plus an actionable hint."""
from __future__ import annotations

import re

from video_lens.errors import DownloadFailed

__all__ = ["HINTS", "classify_download_error", "download_failed"]

HINTS: dict[str, str] = {
    "auth_required": (
        "Sign-in is required. Pass cookies_from_browser (for example 'chrome' or 'firefox') "
        "so yt-dlp can use your logged-in browser session."
    ),
    "private": (
        "The video is private. If you have access, pass cookies_from_browser with a browser "
        "where you are signed in."
    ),
    "geo_blocked": (
        "The video is blocked in your region. Try another network, or save the video and "
        "pass the local file path."
    ),
    "drm": "DRM-protected video cannot be downloaded. Use a recording saved as a local file.",
    "live_stream": "Live streams are not supported. Wait until it ends, or pass a recording.",
    "rate_limited": (
        "The site is rate-limiting requests. Wait a few minutes and retry, "
        "or pass cookies_from_browser."
    ),
    "too_large": (
        "The file exceeds the download limit. Raise VIDEO_LENS_MAX_DOWNLOAD_MB or use a "
        "smaller source."
    ),
    "unsupported": (
        "This URL is neither a page yt-dlp supports nor a direct video/audio file. "
        "Download it yourself and pass the file path."
    ),
    "unavailable": "The video was removed or the link is wrong. Check the URL.",
    "network": "Network problem while downloading. Check your connection and retry.",
    "playlist": "That URL is a playlist. Pass the URL of a single video.",
    "unknown": (
        "Check the URL. If it plays in a browser, update yt-dlp "
        "(`uv lock --upgrade-package yt-dlp`) and retry, or pass a local file."
    ),
}

# Order matters: more specific phrases first ("Private video. Sign in ..." is private, not auth).
_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("drm", ("drm",)),
    ("private", ("private video", "video is private")),
    ("auth_required", ("confirm your age", "age-restricted", "age restricted", "sign in",
                       "log in", "login required", "members-only", "members only",
                       "requires authentication", "not a bot")),
    ("geo_blocked", ("in your country", "geo restrict", "geo-restrict", "geographic",
                     "not available in your region")),
    ("live_stream", ("live event", "is live", "live stream", "will begin", "premieres in",
                     "this live")),
    ("rate_limited", ("429", "too many requests", "rate limit", "rate-limit")),
    ("too_large", ("larger than max-filesize", "file is larger", "exceeds the download limit")),
    ("unsupported", ("unsupported url",)),
    ("unavailable", ("video unavailable", "has been removed", "no longer available",
                     "does not exist", "has been deleted", "terminated", "404", "410",
                     "not found", "unavailable")),
    ("network", ("urlopen error", "nodename nor servname", "name or service not known",
                 "timed out", "timeout", "connection reset", "connection refused",
                 "temporary failure", "network is unreachable", "ssl", "connection aborted")),
)
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def classify_download_error(message: str) -> str:
    """Map downloader error text to one of the codes in :data:`HINTS`."""
    text = message.lower()
    for code, needles in _RULES:
        if any(n in text for n in needles):
            return code
    return "unknown"


def download_failed(message: str, code: str | None = None) -> DownloadFailed:
    """Build a :class:`DownloadFailed` with a cleaned message and the matching hint."""
    cleaned = _ANSI.sub("", message).strip()
    cleaned = re.sub(r"^ERROR:\s*", "", cleaned)[:400]
    resolved = code or classify_download_error(cleaned)
    return DownloadFailed(cleaned or "download failed", hint=HINTS.get(resolved, HINTS["unknown"]),
                          code=resolved)
