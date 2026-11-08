"""Source validation, the SSRF guard, and fencing of untrusted text.

Titles, subtitles, and transcripts come from whoever made the video, so they are
attacker-controlled. They are always returned to Claude inside a labeled fence.
"""
from __future__ import annotations

import ipaddress
import re
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from video_lens.config import Settings
from video_lens.errors import BlockedSource, InvalidSource

__all__ = ["Source", "is_blocked_host", "parse_source", "safe_lang", "untrusted_block"]

_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*:")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_BLOCKED_NAMES = {"localhost", "metadata.google.internal", "metadata"}
_BLOCKED_SUFFIXES = (".localhost", ".internal", ".local", ".localdomain")
_LANG_OK = re.compile(r"[A-Za-z0-9_-]{1,12}")
_FENCE = "untrusted-video-content"
_FENCE_CLOSE = re.compile(rf"</\s*{_FENCE}", re.IGNORECASE)


@dataclass(frozen=True)
class Source:
    """A validated video source: an http(s) URL or an absolute file path."""

    kind: Literal["url", "file"]
    value: str


def _ip_is_blocked(addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def is_blocked_host(host: str, allow_private: bool) -> bool:
    """True if ``host`` is, or resolves to, a non-public address.

    Best effort: DNS can change between this check and the fetch, so the fetch layer
    re-checks every redirect target too.
    """
    if allow_private:
        return False
    name = host.strip("[]").rstrip(".").lower()
    if not name:
        return True
    if name in _BLOCKED_NAMES or name.endswith(_BLOCKED_SUFFIXES):
        return True
    try:
        ipaddress.ip_address(name.split("%", 1)[0])
    except ValueError:
        pass
    else:
        return _ip_is_blocked(name)
    try:
        infos = socket.getaddrinfo(name, None)
    except (socket.gaierror, UnicodeError, OSError):
        return False  # unresolvable: the fetch will fail on its own
    return any(_ip_is_blocked(str(info[4][0])) for info in infos)


def _parse_url(raw: str, settings: Settings) -> Source:
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise InvalidSource(
            f"unsupported URL scheme: {parsed.scheme or '?'}",
            hint="Only http:// and https:// URLs, or local file paths, are supported.",
        )
    host = parsed.hostname
    if not host:
        raise InvalidSource("URL has no host", hint="Use a full URL such as https://host/path.")
    if is_blocked_host(host, settings.allow_private_hosts):
        raise BlockedSource(
            f"refusing to fetch from a private or local address: {host}",
            hint="Set VIDEO_LENS_ALLOW_PRIVATE_HOSTS=1 only if you trust this host.",
        )
    return Source("url", raw)


def _within(path: Path, roots: tuple[Path, ...]) -> bool:
    resolved = [r.resolve() for r in roots]
    return any(path == r or r in path.parents for r in resolved)


def _parse_file(raw: str, settings: Settings) -> Source:
    path = Path(raw).expanduser().resolve()
    if not path.is_file():
        raise InvalidSource(
            f"file not found: {raw}",
            hint="Pass an existing local video path, or a full http(s):// URL.",
        )
    if settings.allowed_roots and not _within(path, settings.allowed_roots):
        raise BlockedSource(
            f"file is outside the allowed folders: {path}",
            hint="Move it under VIDEO_LENS_ALLOWED_ROOTS or adjust that setting.",
        )
    return Source("file", str(path))


def parse_source(raw: str, settings: Settings) -> Source:
    """Validate ``raw`` as a URL or local file; never returns an unchecked value."""
    text = raw.strip() if isinstance(raw, str) else ""
    if not text:
        raise InvalidSource("source is empty", hint="Pass a video URL or file path.")
    if _CONTROL.search(text):
        raise InvalidSource(
            "source contains control characters or newlines",
            hint="Pass exactly one URL or path.",
        )
    if _SCHEME.match(text) and "://" in text:
        return _parse_url(text, settings)
    if _SCHEME.match(text) and not text.startswith("/") and len(text.split(":", 1)[0]) > 1:
        raise InvalidSource(
            f"unsupported source: {text.split(':', 1)[0]}:",
            hint="Only http(s) URLs and local file paths are supported.",
        )
    return _parse_file(text, settings)


def safe_lang(code: object) -> str:
    """A language tag that is safe to show: 1-12 letters, digits, ``-`` or ``_``, else ``und``.

    Language tags come from file metadata and site-chosen subtitle keys, so they can carry text.
    """
    return code if isinstance(code, str) and _LANG_OK.fullmatch(code) else "und"


def untrusted_block(label: str, text: str) -> str:
    """Wrap ``text`` in a labeled fence the content cannot close early."""
    safe_label = re.sub(r"[^a-z0-9_\-]", "", label.lower()) or "content"
    body = _FENCE_CLOSE.sub(f"&lt;/{_FENCE}", text)
    return f'<{_FENCE} label="{safe_label}">\n{body}\n</{_FENCE}>'
