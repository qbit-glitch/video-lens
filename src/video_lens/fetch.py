"""Get a video onto disk: local files in place, direct links, or any yt-dlp site.

Downloading the video is the hard requirement; subtitles are best-effort and run as a
separate pass, so a failing caption track (for example an HTTP 429) is a warning and
never loses the video.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yt_dlp
import yt_dlp.utils

from video_lens.config import Settings
from video_lens.download_errors import classify_download_error, download_failed
from video_lens.errors import DownloadFailed, ExtractionFailed, TooLong
from video_lens.http_download import download_direct, looks_direct
from video_lens.security import Source, safe_lang

__all__ = [
    "FetchOptions",
    "FetchResult",
    "RemoteInfo",
    "classify_download_error",
    "fetch",
    "probe_remote",
]

logger = logging.getLogger(__name__)

_SUB_EXTS = {".vtt", ".srt", ".json3", ".ttml", ".srv3"}
_VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi", ".flv", ".mp3", ".m4a", ".opus",
               ".ogg", ".wav", ".aac"}
_LANG = re.compile(r"^[A-Za-z]{2,3}([-_][A-Za-z0-9]{2,8})?$")
# A real caption track is "en" or "en-US". Auto-translations look like "en-de" (lowercase
# second part) and must never be requested: dozens of them trigger HTTP 429.
_REAL_TRACK = re.compile(r"^[a-z]{2,3}(-[A-Z]{2,4})?$")
_MAX_SUB_LANGS = 4


@dataclass(frozen=True)
class RemoteInfo:
    """What the site says about a video, without downloading it."""

    title: str | None
    uploader: str | None
    duration: float | None
    is_live: bool
    subtitle_langs: tuple[str, ...]
    auto_caption_langs: tuple[str, ...]


@dataclass(frozen=True)
class FetchOptions:
    """Per-request download choices."""

    langs: tuple[str, ...] = ()
    cookies_from_browser: str | None = None
    max_height: int = 720


@dataclass(frozen=True)
class FetchResult:
    """A video on disk. Subtitle keys are ``"<manual|auto>:<lang>"`` (``und`` if unknown)."""

    video_path: Path
    subtitle_files: dict[str, Path] = field(default_factory=dict)
    title: str | None = None
    uploader: str | None = None
    is_remote: bool = False
    warnings: tuple[str, ...] = ()
    max_height: int | None = None  # set when yt-dlp chose the resolution


def _family(code: str) -> str:
    return code.split("-")[0].lower()


def _sidecars(video: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for path in sorted(video.parent.glob(f"{video.stem}.*")):
        ext = path.suffix.lower()
        if ext not in {".srt", ".vtt"}:
            continue
        middle = path.name[len(video.stem) + 1 : -len(ext)]
        if not middle:
            found.setdefault("manual:und", path)
        elif _LANG.match(middle):
            found.setdefault(f"manual:{middle}", path)
    return found


def _ydl_options(opts: FetchOptions, settings: Settings, dest: Path | None, *,
                 sub_langs: list[str] | None = None) -> dict[str, Any]:
    height = opts.max_height
    options: dict[str, Any] = {
        "quiet": True, "no_warnings": True, "noprogress": True, "noplaylist": True,
        "socket_timeout": 30, "retries": 3, "fragment_retries": 3,
        "max_filesize": settings.max_download_mb * 1024 * 1024,
        "format": f"bv*[height<={height}]+ba/b[height<={height}]/bv*+ba/b/ba/b",
        "merge_output_format": "mkv",
    }
    if dest is not None:
        options["paths"] = {"home": str(dest)}
        options["outtmpl"] = "source.%(ext)s"
    if opts.cookies_from_browser:
        options["cookiesfrombrowser"] = tuple(opts.cookies_from_browser.split(":"))
    if sub_langs is not None:
        options.update(writesubtitles=True, writeautomaticsub=True, subtitleslangs=sub_langs,
                       subtitlesformat="vtt/srt/best", skip_download=True)
    return options


def _check_info(info: dict[str, Any], settings: Settings) -> None:
    if info.get("_type") == "playlist":
        raise download_failed("the URL points to a playlist, not a single video", code="playlist")
    if info.get("is_live") or info.get("live_status") in {"is_live", "is_upcoming"}:
        raise download_failed("this is a live stream or an upcoming premiere", code="live_stream")
    duration = info.get("duration")
    if isinstance(duration, (int, float)) and duration > settings.max_duration_s:
        raise TooLong(
            f"video is {duration / 3600:.1f} h long; the limit is "
            f"{settings.max_duration_s / 3600:.1f} h",
            hint="Raise VIDEO_LENS_MAX_DURATION_S if you really want to process it.",
        )


def _extract_info(url: str, opts: FetchOptions, settings: Settings) -> dict[str, Any]:
    try:
        with yt_dlp.YoutubeDL(_ydl_options(opts, settings, None)) as ydl:
            info = ydl.extract_info(url, download=False)
    except (yt_dlp.utils.YoutubeDLError, OSError) as exc:
        raise download_failed(str(exc)) from exc
    if not isinstance(info, dict):
        raise download_failed("the site returned no video information", code="unavailable")
    return info


def _download(info: dict[str, Any], opts: FetchOptions, settings: Settings,
              dest: Path) -> dict[str, Any]:
    try:
        with yt_dlp.YoutubeDL(_ydl_options(opts, settings, dest)) as ydl:
            result = ydl.process_ie_result(info, download=True)
    except (yt_dlp.utils.YoutubeDLError, OSError) as exc:
        raise download_failed(str(exc)) from exc
    return result if isinstance(result, dict) else info


def _find_video(dest: Path, result: dict[str, Any]) -> Path:
    for entry in result.get("requested_downloads") or []:
        candidate = Path(str(entry.get("filepath", "")))
        if candidate.is_file():
            return candidate
    files = [p for p in dest.glob("source.*") if p.suffix.lower() in _VIDEO_EXTS and p.is_file()]
    if not files:
        raise ExtractionFailed("the download finished but no media file was produced",
                               hint="Retry; if it persists, update yt-dlp or pass a local file.")
    return max(files, key=lambda p: p.stat().st_size)


def _pick_sub_langs(info: dict[str, Any], requested: tuple[str, ...]) -> list[str]:
    """Choose real caption tracks to fetch: manual first, then original-language auto."""
    families = {_family(lang) for lang in requested}
    if not families:
        families = {"en", _family(str(info.get("language") or "en"))}
    chosen: list[str] = []
    for key in info.get("subtitles") or {}:
        if safe_lang(key) == key and _family(key) in families:
            chosen.append(key)
    for key in info.get("automatic_captions") or {}:
        if safe_lang(key) != key:
            continue
        original = key.endswith("-orig")
        if not (original or _REAL_TRACK.match(key)) or key in chosen:
            continue
        base = key[: -len("-orig")] if original else key
        if _family(base) in families or (original and not requested):
            chosen.append(key)
    return chosen[:_MAX_SUB_LANGS]


def _collect_subtitles(dest: Path, info: dict[str, Any]) -> dict[str, Path]:
    manual = set(info.get("subtitles") or {})
    found: dict[str, Path] = {}
    for path in sorted(dest.glob("source.*.*")):
        if path.suffix.lower() not in _SUB_EXTS:
            continue
        lang = path.name[len("source.") : -len(path.suffix)]
        if safe_lang(lang) != lang:
            continue
        found.setdefault(f"{'manual' if lang in manual else 'auto'}:{lang}", path)
    return found


def _fetch_subtitles(info: dict[str, Any], opts: FetchOptions, settings: Settings,
                     dest: Path) -> tuple[dict[str, Path], tuple[str, ...]]:
    langs = _pick_sub_langs(info, opts.langs)
    if not langs:
        return {}, ()
    try:
        with yt_dlp.YoutubeDL(_ydl_options(opts, settings, dest, sub_langs=langs)) as ydl:
            ydl.process_ie_result(info, download=True)
    except (yt_dlp.utils.YoutubeDLError, OSError) as exc:
        reason = classify_download_error(str(exc))
        logger.warning("subtitle download failed (%s): %s", reason, exc)
        warning = f"subtitles could not be downloaded ({reason}); using speech recognition instead"
        return _collect_subtitles(dest, info), (warning,)
    return _collect_subtitles(dest, info), ()


def _fetch_ytdlp(source: Source, dest: Path, opts: FetchOptions, settings: Settings) -> FetchResult:
    info = _extract_info(source.value, opts, settings)
    _check_info(info, settings)
    result = _download(info, opts, settings, dest)
    subtitles, warnings = _fetch_subtitles(info, opts, settings, dest)
    return FetchResult(
        video_path=_find_video(dest, result),
        subtitle_files=subtitles,
        title=info.get("title"),
        uploader=info.get("uploader"),
        is_remote=True,
        warnings=warnings,
        max_height=opts.max_height,
    )


def fetch(source: Source, dest: Path, opts: FetchOptions, settings: Settings) -> FetchResult:
    """Make ``source`` available as a local media file (and any subtitles) under ``dest``."""
    if source.kind == "file":
        local = Path(source.value)
        return FetchResult(video_path=local, subtitle_files=_sidecars(local))
    dest.mkdir(parents=True, exist_ok=True)
    if looks_direct(source.value):
        return FetchResult(video_path=download_direct(source.value, dest, settings), is_remote=True)
    try:
        return _fetch_ytdlp(source, dest, opts, settings)
    except DownloadFailed as exc:
        if exc.code != "unsupported":
            raise
    path = download_direct(source.value, dest, settings, require_media_type=True)
    return FetchResult(video_path=path, is_remote=True)


def probe_remote(source: Source, settings: Settings) -> RemoteInfo:
    """Ask the site about a URL without downloading anything."""
    if looks_direct(source.value):
        return RemoteInfo(Path(source.value).name, None, None, False, (), ())
    info = _extract_info(source.value, FetchOptions(), settings)
    if info.get("_type") == "playlist":
        raise download_failed("the URL points to a playlist, not a single video", code="playlist")
    own = _family(str(info.get("language") or ""))
    auto = tuple(
        key for key in (info.get("automatic_captions") or {})
        if safe_lang(key) == key
        and (key.endswith("-orig") or (_REAL_TRACK.match(key) and _family(key) in {"en", own}))
    )
    duration = info.get("duration")
    return RemoteInfo(
        title=info.get("title"),
        uploader=info.get("uploader"),
        duration=float(duration) if isinstance(duration, (int, float)) else None,
        is_live=bool(info.get("is_live") or info.get("live_status") in {"is_live", "is_upcoming"}),
        subtitle_langs=tuple(k for k in (info.get("subtitles") or {}) if safe_lang(k) == k),
        auto_caption_langs=auto,
    )
