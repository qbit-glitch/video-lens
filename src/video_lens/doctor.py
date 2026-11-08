"""``video-lens-mcp --doctor``: check the machine can run the server, with a fix for each gap."""
from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import re
import shutil
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from video_lens.config import Settings
from video_lens.errors import VideoLensError
from video_lens.index.caption_base import available_captioner
from video_lens.index.embed_siglip import models_cached
from video_lens.index.ocr_base import available_ocr
from video_lens.proc import find_tool, run_cmd

__all__ = ["Check", "format_report", "run_doctor", "ytdlp_age_days"]

_MAX_YTDLP_AGE_DAYS = 120  # sites change constantly; an old yt-dlp is the top cause of failures
_MIN_FREE_GB = 1.0
_MODEL_MB = {"tiny": 75, "base": 145, "small": 480, "medium": 1500, "large-v3": 3100,
             "large-v3-turbo": 1600}


@dataclass(frozen=True)
class Check:
    """One diagnostic. ``required`` checks failing means the server cannot work properly."""

    name: str
    ok: bool
    detail: str
    fix: str | None = None
    required: bool = True


def ytdlp_age_days(version: str, today: date) -> int | None:
    """Days since a yt-dlp release (versions look like ``2026.10.26``); ``None`` if unparsable."""
    match = re.match(r"^(\d{4})\.(\d{2})\.(\d{2})", version)
    if not match:
        return None
    try:
        released = date(int(match[1]), int(match[2]), int(match[3]))
    except ValueError:
        return None
    return (today - released).days


def _tool(name: str) -> Check:
    try:
        path = find_tool(name)
        first_line = run_cmd([path, "-version"], timeout=15).stdout.splitlines()[0]
    except VideoLensError as exc:
        return Check(name, False, exc.message, exc.hint)
    return Check(name, True, first_line[:80])


def _python() -> Check:
    v = sys.version_info
    ok = (3, 12) <= (v.major, v.minor) < (3, 14)
    return Check("python", ok, f"{platform.python_version()} ({sys.executable})",
                 None if ok else "Run video-lens through uv so it uses Python 3.12 or 3.13.")


def _ytdlp() -> list[Check]:
    if importlib.util.find_spec("yt_dlp") is None:
        return [Check("yt-dlp", False, "not installed", "uv sync")]
    version = importlib.metadata.version("yt-dlp")
    age = ytdlp_age_days(version, date.today())
    fresh = age is None or age <= _MAX_YTDLP_AGE_DAYS
    return [
        Check("yt-dlp", True, version),
        Check("yt-dlp freshness", fresh,
              f"released {age} days ago" if age is not None else "release date unknown",
              None if fresh else "uv lock --upgrade-package yt-dlp && uv sync",
              required=False),
        _js_runtime(),
    ]


def _js_runtime() -> Check:
    found = shutil.which("deno") or shutil.which("node")
    return Check("javascript runtime", found is not None,
                 found or "none found (deno or node)",
                 None if found else "Install deno or node: YouTube extraction needs one.",
                 required=False)


def _speech() -> list[Check]:
    checks: list[Check] = []
    has_faster = importlib.util.find_spec("faster_whisper") is not None
    checks.append(Check("faster-whisper", has_faster,
                        importlib.metadata.version("faster-whisper") if has_faster
                        else "not installed", None if has_faster else "uv sync"))
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    has_mlx = importlib.util.find_spec("mlx_whisper") is not None
    if apple:
        checks.append(Check("mlx-whisper", has_mlx,
                            "installed (uses the Apple GPU)" if has_mlx else
                            "not installed (optional: much faster on Apple Silicon)",
                            None if has_mlx else "uv sync --extra mlx", required=False))
    return checks


def _model(settings: Settings) -> Check:
    name = settings.whisper_model
    hub = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub"
    candidates = [hub / f"models--Systran--faster-whisper-{name}",
                  hub / f"models--mlx-community--whisper-{name}-mlx"]
    if any(p.exists() for p in candidates):
        return Check("whisper model", True, f"'{name}' is downloaded", required=False)
    size = _MODEL_MB.get(name)
    note = f"about {size} MB" if size else "a few hundred MB"
    return Check("whisper model", True,
                 f"'{name}' will download on first use ({note}); needs internet once",
                 required=False)


def _index(settings: Settings) -> list[Check]:
    cached = models_cached(settings)
    ocr = available_ocr()
    captioner = available_captioner(settings)
    return [
        Check("index-embedder", cached,
              f"{settings.index_model} is downloaded" if cached
              else f"{settings.index_model} is not downloaded (about 0.8 GB, once)",
              None if cached else "video-lens-mcp --fetch-models", required=False),
        Check("index-ocr", ocr is not None,
              f"{ocr.name}" if ocr else "no engine (optional: search on-screen text)",
              None if ocr else "macOS: uv sync --extra ocr", required=False),
        Check("index-captions", captioner is not None,
              f"{captioner.name} ({settings.caption_model})" if captioner
              else "no captioning model ready (optional: frame captions, Apple Silicon)",
              None if captioner else
              "uv sync --extra captions, then video-lens-mcp --fetch-captions",
              required=False),
    ]


def _cache(settings: Settings) -> list[Check]:
    try:
        settings.cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=settings.cache_dir):
            pass
        writable = Check("cache directory", True, str(settings.cache_dir))
    except OSError as exc:
        return [Check("cache directory", False, f"cannot write to {settings.cache_dir}: {exc}",
                      "Set VIDEO_LENS_CACHE to a writable folder."),
                Check("disk space", False, "unknown (cache directory unusable)", None)]
    anchor = settings.cache_dir
    while not anchor.exists():
        anchor = anchor.parent
    free_gb = shutil.disk_usage(anchor).free / 1024**3
    enough = free_gb >= _MIN_FREE_GB
    space = Check("disk space", enough, f"{free_gb:.1f} GB free",
                  None if enough else "Free some space or change VIDEO_LENS_CACHE.")
    return [writable, space]


def run_doctor(settings: Settings) -> list[Check]:
    """Run every check. Required failures mean the server cannot work; others are advice."""
    return [_python(), _tool("ffmpeg"), _tool("ffprobe"), *_ytdlp(), *_speech(), _model(settings),
            *_index(settings), *_cache(settings)]


def format_report(checks: Sequence[Check]) -> str:
    """A readable report: one line per check, a fix under anything that needs one."""
    lines = ["video-lens doctor", ""]
    for check in checks:
        mark = "✓" if check.ok else ("✗" if check.required else "!")
        tag = "" if check.required else " (optional)"
        lines.append(f"{mark} {check.name}{tag}: {check.detail}")
        if check.fix and not check.ok:
            lines.append(f"    fix: {check.fix}")
    failed = [c for c in checks if c.required and not c.ok]
    lines += ["", f"{len(failed)} required check(s) failed." if failed
              else "All required checks passed."]
    return "\n".join(lines) + "\n"
