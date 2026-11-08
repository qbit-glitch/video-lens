"""Turn raw downloader error text into a stable code plus an actionable hint."""
from __future__ import annotations

import re

from video_lens.errors import DownloadFailed

__all__ = ["HINTS", "REMOTE_TEXT_CODES", "classify_download_error", "download_failed"]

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

# Order matters: more specific rules first ("Private video. Sign in ..." is private, not auth;
# "503 Service Unavailable" is a server problem, not a missing video). Patterns use word
# boundaries and run on text with URLs and "[extractor] id:" prefixes removed, so a video id
# like "xK404dRmQ" or a host like "cdrm.example.com" cannot trigger a rule.
_RULES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (code, re.compile(pattern)) for code, pattern in (
        ("drm", r"\bdrm\b"),
        ("private", r"\bprivate video\b|\bvideo is private\b"),
        ("auth_required", r"confirm your age|age[- ]restricted|\bsign in\b|\blog in\b|"
                          r"login required|members[- ]only|requires authentication|not a bot"),
        ("geo_blocked", r"in your country|geo[- ]?restrict|geographic|"
                        r"not available in your region"),
        ("live_stream", r"live event|\bis live\b|live stream|will begin|premieres in|this live"),
        ("rate_limited", r"\b429\b|too many requests|rate[- ]?limit"),
        ("too_large", r"larger than max-filesize|file is larger|exceeds the download limit"),
        ("unsupported", r"unsupported url"),
        ("network", r"http error 5\d\d|urlopen error|nodename nor servname|"
                    r"name or service not known|timed out|\btimeout\b|"
                    r"connection (?:reset|refused|aborted)|temporary failure|"
                    r"network is unreachable|\bssl\b|bad gateway|service unavailable|"
                    r"gateway time-?out"),
        ("unavailable", r"video unavailable|has been removed|no longer available|"
                        r"does not exist|has been deleted|terminated|\b404\b|\b410\b|"
                        r"not found|\bunavailable\b"),
    )
)
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_URL = re.compile(r"https?://\S+")
_EXTRACTOR_PREFIX = re.compile(r"\[[A-Za-z0-9:_.\-]+\]\s+\S+:")

REMOTE_TEXT_CODES = frozenset(HINTS) | {"download_failed"}  # codes whose message may be remote text


def classify_download_error(message: str) -> str:
    """Map downloader error text to one of the codes in :data:`HINTS`."""
    text = _EXTRACTOR_PREFIX.sub(" ", _URL.sub(" ", _ANSI.sub("", message))).lower()
    for code, pattern in _RULES:
        if pattern.search(text):
            return code
    return "unknown"


def download_failed(message: str, code: str | None = None) -> DownloadFailed:
    """Build a :class:`DownloadFailed` with a cleaned message and the matching hint."""
    cleaned = _ANSI.sub("", message).strip()
    cleaned = re.sub(r"^ERROR:\s*", "", cleaned)[:400]
    resolved = code or classify_download_error(cleaned)
    return DownloadFailed(cleaned or "download failed", hint=HINTS.get(resolved, HINTS["unknown"]),
                          code=resolved)
