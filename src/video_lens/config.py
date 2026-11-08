"""Runtime settings, loaded once from environment variables."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from video_lens.errors import InvalidArgument

__all__ = ["Settings", "load_settings"]


@dataclass(frozen=True)
class Settings:
    """Immutable server configuration."""

    cache_dir: Path
    cache_max_gb: float
    whisper_model: str
    max_duration_s: int
    max_download_mb: int
    tool_timeout_s: int
    workers: int
    allowed_roots: tuple[Path, ...]
    allow_private_hosts: bool
    index_model: str = "Xenova/siglip-base-patch16-224"
    index_max_frames: int = 1800
    caption_model: str = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"
    captions_auto: bool = False
    caption_max_frames: int = 96


def _positive_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise InvalidArgument(f"{name} must be an integer, got {raw!r}") from exc
    if value <= 0:
        raise InvalidArgument(f"{name} must be positive, got {value}")
    return value


def _positive_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise InvalidArgument(f"{name} must be a number, got {raw!r}") from exc
    if value <= 0:
        raise InvalidArgument(f"{name} must be positive, got {value}")
    return value


def _captions_auto(env: Mapping[str, str]) -> bool:
    raw = (env.get("VIDEO_LENS_CAPTIONS") or "off").strip().lower()
    if raw not in {"auto", "off"}:
        raise InvalidArgument(f"VIDEO_LENS_CAPTIONS must be 'auto' or 'off', got {raw!r}")
    return raw == "auto"


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build :class:`Settings` from ``env`` (defaults to ``os.environ``)."""
    source = os.environ if env is None else env
    cache = source.get("VIDEO_LENS_CACHE") or "~/.cache/video-lens"
    roots_raw = source.get("VIDEO_LENS_ALLOWED_ROOTS", "")
    roots = tuple(Path(p).expanduser() for p in roots_raw.split(":") if p)
    return Settings(
        cache_dir=Path(cache).expanduser(),
        cache_max_gb=_positive_float(source, "VIDEO_LENS_CACHE_MAX_GB", 20.0),
        whisper_model=source.get("VIDEO_LENS_WHISPER_MODEL") or "small",
        max_duration_s=_positive_int(source, "VIDEO_LENS_MAX_DURATION_S", 43200),
        max_download_mb=_positive_int(source, "VIDEO_LENS_MAX_DOWNLOAD_MB", 4096),
        tool_timeout_s=_positive_int(source, "VIDEO_LENS_TOOL_TIMEOUT_S", 600),
        workers=_positive_int(source, "VIDEO_LENS_WORKERS", 2),
        allowed_roots=roots,
        allow_private_hosts=(
            source.get("VIDEO_LENS_ALLOW_PRIVATE_HOSTS", "0") in {"1", "true", "yes"}
        ),
        index_model=source.get("VIDEO_LENS_INDEX_MODEL") or "Xenova/siglip-base-patch16-224",
        index_max_frames=_positive_int(source, "VIDEO_LENS_INDEX_MAX_FRAMES", 1800),
        caption_model=(source.get("VIDEO_LENS_CAPTION_MODEL")
                       or "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"),
        captions_auto=_captions_auto(source),
        caption_max_frames=_positive_int(source, "VIDEO_LENS_CAPTION_MAX_FRAMES", 96),
    )
