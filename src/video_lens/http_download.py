"""Direct media downloads over HTTP(S): SSRF-safe redirects, size caps, clean failure."""
from __future__ import annotations

import logging
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from video_lens.config import Settings
from video_lens.download_errors import download_failed
from video_lens.errors import BlockedSource
from video_lens.security import is_blocked_host

__all__ = ["download_direct", "looks_direct"]

logger = logging.getLogger(__name__)

_MEDIA_EXTS = {".mp4", ".m4v", ".mkv", ".webm", ".mov", ".avi", ".mpg", ".mpeg", ".ts", ".flv",
               ".wmv", ".mp3", ".m4a", ".aac", ".wav", ".ogg", ".opus", ".flac", ".gif"}
_TYPE_EXT = {"video/mp4": "mp4", "video/webm": "webm", "video/quicktime": "mov",
             "video/x-matroska": "mkv", "video/mpeg": "mpg", "audio/mpeg": "mp3",
             "audio/mp4": "m4a", "audio/aac": "aac", "audio/wav": "wav", "audio/x-wav": "wav",
             "audio/ogg": "ogg", "audio/flac": "flac", "image/gif": "gif"}
_CHUNK = 1024 * 1024
_TIMEOUT = 30
_AGENT = "video-lens/0.1 (+mcp)"


def looks_direct(url: str) -> bool:
    """True if the URL path ends in a known media extension."""
    return Path(urlparse(url).path).suffix.lower() in _MEDIA_EXTS


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Re-checks every redirect hop against the SSRF guard."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any,
                         newurl: str) -> Any:
        parsed = urlparse(newurl)
        if parsed.scheme.lower() not in {"http", "https"}:
            raise BlockedSource(f"refusing redirect to {parsed.scheme or '?'}:// URL",
                                hint="Only http(s) redirects are followed.")
        if is_blocked_host(parsed.hostname or "", self._settings.allow_private_hosts):
            raise BlockedSource(
                f"refusing redirect to a private or local address: {parsed.hostname}",
                hint="Set VIDEO_LENS_ALLOW_PRIVATE_HOSTS=1 only if you trust this host.",
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _http_code(status: int) -> str:
    if status in (401, 403):
        return "auth_required"
    if status in (404, 410):
        return "unavailable"
    if status == 429:
        return "rate_limited"
    return "network"


def _extension(url: str, content_type: str) -> str:
    suffix = Path(urlparse(url).path).suffix.lower()
    if suffix in _MEDIA_EXTS:
        return suffix.lstrip(".")
    return _TYPE_EXT.get(content_type, "bin")


def download_direct(url: str, dest: Path, settings: Settings, *,
                    require_media_type: bool = False) -> Path:
    """Download ``url`` to ``dest/source.<ext>`` and return the path.

    ``require_media_type`` rejects responses whose Content-Type is not video/audio
    (used when sniffing a URL that no extractor claimed).
    """
    dest.mkdir(parents=True, exist_ok=True)
    cap = settings.max_download_mb * 1024 * 1024
    host = urlparse(url).hostname or ""
    if is_blocked_host(host, settings.allow_private_hosts):
        raise BlockedSource(
            f"refusing to fetch from a private or local address: {host}",
            hint="Set VIDEO_LENS_ALLOW_PRIVATE_HOSTS=1 only if you trust this host.",
        )
    opener = urllib.request.build_opener(_SafeRedirect(settings))
    request = urllib.request.Request(url, headers={"User-Agent": _AGENT, "Accept": "*/*"})  # noqa: S310
    try:
        response = opener.open(request, timeout=_TIMEOUT)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise download_failed(
            f"HTTP Error {exc.code}: {exc.reason}", code=_http_code(exc.code)
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise download_failed(f"{type(exc).__name__}: {exc}", code="network") from exc
    with response:
        content_type = response.headers.get_content_type()
        if require_media_type and not content_type.startswith(("video/", "audio/")) \
                and content_type != "application/octet-stream":
            raise download_failed(f"URL serves {content_type}, not a video or audio file",
                                  code="unsupported")
        declared = response.headers.get("Content-Length")
        if declared and declared.isdigit() and int(declared) > cap:
            raise download_failed(f"file is larger than the {settings.max_download_mb} MB limit",
                                  code="too_large")
        ext = _extension(url, content_type)
        part = dest / f"source.{ext}.part"
        final = dest / f"source.{ext}"
        written = 0
        try:
            with part.open("wb") as out:
                while chunk := response.read(_CHUNK):
                    written += len(chunk)
                    if written > cap:
                        raise download_failed(
                            f"download exceeded the {settings.max_download_mb} MB limit",
                            code="too_large")
                    out.write(chunk)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            part.unlink(missing_ok=True)
            raise download_failed(f"{type(exc).__name__}: {exc}", code="network") from exc
        except BaseException:
            part.unlink(missing_ok=True)
            raise
    os.replace(part, final)
    logger.info("downloaded %d bytes to %s", written, final)
    return final
