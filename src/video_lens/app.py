"""Shared plumbing for the MCP tools: application context, error translation, formatting."""
from __future__ import annotations

import functools
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp.server.mcpserver.exceptions import ToolError

from video_lens.config import Settings
from video_lens.download_errors import REMOTE_TEXT_CODES
from video_lens.errors import InvalidArgument, NotFound, VideoLensError
from video_lens.index.backends import IndexBackends
from video_lens.jobs import Job, JobManager
from video_lens.models import VideoRecord
from video_lens.security import safe_lang, untrusted_block
from video_lens.store import Store
from video_lens.timeline import fmt_time

__all__ = ["AppContext", "check_range", "dir_megabytes", "guarded", "job_result", "job_text",
           "load_video", "source_path", "summary_text"]


@dataclass(frozen=True)
class AppContext:
    """What every tool needs: settings, the cache, the job runner, and the index backends."""

    settings: Settings
    store: Store
    jobs: JobManager
    index: IndexBackends = field(default_factory=IndexBackends)


def _error_text(exc: VideoLensError) -> str:
    """``[code] message (hint)``; messages that may quote a remote site are fenced as untrusted."""
    remote = exc.code in REMOTE_TEXT_CODES
    message = untrusted_block("error", exc.message) if remote else exc.message
    return f"[{exc.code}] {message}" + (f" ({exc.hint})" if exc.hint else "")


def guarded[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Turn :class:`VideoLensError` into the SDK's ``ToolError`` so Claude sees the real text.

    The SDK reduces any other exception to a generic "Error executing tool", which would
    hide our error code and hint.
    """
    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return fn(*args, **kwargs)
        except VideoLensError as exc:
            raise ToolError(_error_text(exc)) from exc

    return wrapper


def check_range[T: (int, float)](name: str, value: T, low: T, high: T) -> T:
    """Return ``value`` if ``low <= value <= high``; otherwise raise :class:`InvalidArgument`."""
    if not low <= value <= high:
        raise InvalidArgument(f"{name} must be between {low} and {high}, got {value}",
                              hint=f"Pass {name} in the range {low} to {high}.")
    return value


def load_video(app: AppContext, video_id: str) -> VideoRecord:
    """Load a cached record (touching its LRU stamp); raises :class:`NotFound`."""
    return app.store.load_record(video_id)


def source_path(rec: VideoRecord) -> Path:
    """The media file behind a record, which may have been moved or deleted since ingest."""
    path = Path(rec.info.path)
    if not path.is_file():
        raise NotFound(
            f"the source media for {rec.video_id} is no longer available: {path.name}",
            hint="Run video_ingest again with the original source.",
        )
    return path


def dir_megabytes(path: Path) -> float:
    """Total size of a directory tree in MB."""
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                continue
    return total / (1024 * 1024)


def summary_text(rec: VideoRecord) -> str:
    """The standard description of an ingested video (title and uploader are untrusted)."""
    info, tr = rec.info, rec.transcript
    tracks = "audio only" if info.is_audio_only else f"video {info.width}x{info.height}"
    if info.has_audio and not info.is_audio_only:
        tracks += " + audio"
    elif not info.has_audio:
        tracks += ", no audio"
    language = f" ({safe_lang(tr.language)})" if tr.language else ""
    speech = {"present": f"present via {tr.source}{language}",
              "none": "none detected", "unknown": "unavailable"}.get(tr.speech, tr.speech)
    lines = [
        f"video_id: {rec.video_id}",
        f"duration: {fmt_time(info.duration)} ({info.duration:.1f} s)",
        f"tracks: {tracks}",
        f"profile: {rec.profile.name} ({rec.profile.reason})",
        f"frames: {len(rec.frames)}",
        f"speech: {speech}",
    ]
    if info.title or info.uploader:
        lines.append(untrusted_block("title", f"{info.title or ''}\n{info.uploader or ''}".strip()))
    if rec.warnings:
        lines.append("warnings:\n" + untrusted_block(
            "warnings", "\n".join(f"- {w}" for w in rec.warnings)))
    lines.append(f'next: video_overview(video_id="{rec.video_id}") for an outline and contact '
                 "sheets, then video_segment or video_frames to look closer.")
    return "\n".join(lines)


def job_text(job: Job) -> str:
    """Describe a job that is not finished yet."""
    percent = round(job.progress * 100)
    return (f"job_id: {job.id}\nstate: {job.state}\nstage: {job.stage} ({percent}%)\n"
            f'Still working. Call video_status(job_id="{job.id}") to check progress.')


def job_result(job: Job) -> str:
    """Text for a job: the video summary or index status when done, the coded error when it
    failed (raised), or its progress while it still runs."""
    if job.state == "done" and isinstance(job.result, VideoRecord):
        return summary_text(job.result)
    if job.state == "done" and isinstance(job.result, str):
        return job.result
    if job.state == "failed" and job.error is not None:
        raise VideoLensError(job.error["message"], hint=job.error["hint"], code=job.error["code"])
    if job.state == "cancelled":
        return f"job_id: {job.id}\nstate: cancelled"
    return job_text(job)


def clean_args(args: dict[str, Any]) -> dict[str, Any]:
    """Drop ``None`` values (unset optional arguments)."""
    return {k: v for k, v in args.items() if v is not None}
