"""MCP tools that find, ingest, and manage videos: probe, ingest, status, library."""
from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from mcp.server.mcpserver import Image, MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from video_lens.app import (
    AppContext,
    check_range,
    dir_megabytes,
    guarded,
    job_text,
    summary_text,
)
from video_lens.errors import InvalidArgument, VideoLensError
from video_lens.jobs import Job
from video_lens.models import IngestOptions, VideoRecord, Window
from video_lens.pipeline import ingest, ingest_key, quick_probe
from video_lens.profile import PROFILES
from video_lens.security import untrusted_block
from video_lens.timeline import fmt_time
from video_lens.tools_read import overview_content

__all__ = ["register_ingest_tools"]

_MAX_WAIT = 55.0  # stay under typical client tool timeouts
_EFFORTS = ("low", "medium", "high")
_SOURCE_HELP = ("An http(s) video URL, or the ABSOLUTE path of a local file. Relative paths are "
                "resolved against the server's own working directory, not your project.")


def _probe_text(info: dict[str, Any]) -> str:
    lines = []
    for key, value in info.items():
        if key in {"title", "uploader"}:
            if value:
                lines.append(f"{key}:\n{untrusted_block(key, str(value))}")
        elif isinstance(value, list):
            lines.append(f"{key}: {', '.join(map(str, value)) or '(none)'}")
        elif value is not None:
            lines.append(f"{key}: {value}")
    return "\n".join(lines)


def _validated_options(window_start: float | None, window_end: float | None, profile: str,
                       effort: str, transcribe: bool, langs: list[str] | None,
                       cookies_from_browser: str | None, max_frames: int | None) -> IngestOptions:
    if effort not in _EFFORTS:
        raise InvalidArgument(f"unknown effort: {effort!r}", hint="Use low, medium, or high.")
    if profile != "auto" and profile not in PROFILES:
        raise InvalidArgument(f"unknown profile: {profile!r}",
                              hint="Use 'auto' or one of: " + ", ".join(sorted(PROFILES)) + ".")
    if max_frames is not None and max_frames < 1:
        raise InvalidArgument("max_frames must be at least 1", hint="Omit it for the default.")
    if window_start is not None and window_end is not None and window_start >= window_end:
        raise InvalidArgument("window_start must be before window_end",
                              hint="Use seconds, for example window_start=60 window_end=120.")
    return IngestOptions(window=Window(window_start, window_end), profile=profile,
                         max_frames=max_frames, transcribe=transcribe,
                         langs=tuple(langs or ()), effort=effort,
                         cookies_from_browser=cookies_from_browser)


def _job_result(job: Job) -> str:
    if job.state == "done" and isinstance(job.result, VideoRecord):
        return summary_text(job.result)
    if job.state == "failed" and job.error is not None:
        raise VideoLensError(job.error["message"], hint=job.error["hint"], code=job.error["code"])
    if job.state == "cancelled":
        return f"job_id: {job.id}\nstate: cancelled"
    return job_text(job)


def register_ingest_tools(server: MCPServer, app: AppContext) -> None:
    """Register video_probe, video_ingest, video_watch, video_status, and video_library."""

    @server.tool(annotations=ToolAnnotations(title="Probe a video source", read_only_hint=True,
                                             open_world_hint=True))
    @guarded
    def video_probe(
        source: Annotated[str, Field(description=_SOURCE_HELP)],
    ) -> str:
        """Cheap first look at a video before processing it.

        Reports duration, tracks, whether subtitles exist, whether it is a live stream,
        and a rough processing-time estimate. Does not download URLs. Call this first.
        """
        return _probe_text(quick_probe(source, app.settings))

    @server.tool(annotations=ToolAnnotations(title="Ingest a video", read_only_hint=False,
                                             destructive_hint=False, idempotent_hint=True,
                                             open_world_hint=True))
    @guarded
    def video_ingest(
        source: Annotated[str, Field(description=_SOURCE_HELP)],
        window_start: Annotated[float | None, Field(description="Start second (optional).")] = None,
        window_end: Annotated[float | None, Field(description="End second (optional).")] = None,
        profile: Annotated[str, Field(description="'auto', or force one of: slides, screen, "
                                      "talking_head, broadcast, fast_cut, general, silent, "
                                      "music_only.")] = "auto",
        effort: Annotated[str, Field(description="low, medium or high: how many "
                                     "frames.")] = "medium",
        transcribe: Annotated[bool, Field(description="Transcribe speech.")] = True,
        langs: Annotated[list[str] | None, Field(description="Preferred subtitle languages, "
                                                 "for example ['en'].")] = None,
        cookies_from_browser: Annotated[str | None, Field(
            description="Browser to borrow cookies from for private or age-gated videos, "
                        "for example 'chrome' or 'firefox'.")] = None,
        max_frames: Annotated[int | None, Field(description="Hard cap on frames.")] = None,
        wait_seconds: Annotated[float, Field(description="How long to wait for the result "
                                             "before returning a job id (0-55).")] = 45.0,
    ) -> str:
        """Make a video understandable: download it if needed, pick frames, and get speech.

        Works for local files and URLs (YouTube and 1000+ other sites, direct links). Safe to
        call again: the same source with the same options is served from the cache. If the
        work takes longer than wait_seconds you get a job_id; poll it with video_status.
        Returns a video_id to use with video_overview, video_segment, video_frames,
        video_transcript and video_search.
        """
        wait = check_range("wait_seconds", float(wait_seconds), 0.0, _MAX_WAIT)
        opts = _validated_options(window_start, window_end, profile, effort, transcribe, langs,
                                  cookies_from_browser, max_frames)
        key = ingest_key(source, opts)
        job = app.jobs.submit(key, lambda progress: ingest(source, opts, app.settings, app.store,
                                                           progress))
        return _job_result(app.jobs.wait(job.id, wait))

    @server.tool(annotations=ToolAnnotations(title="Watch a video", read_only_hint=False,
                                             destructive_hint=False, idempotent_hint=True,
                                             open_world_hint=True), structured_output=False)
    @guarded
    def video_watch(
        source: Annotated[str, Field(description=_SOURCE_HELP)],
        max_sheets: Annotated[int, Field(description="Contact sheets to return (1-6).")] = 3,
        wait_seconds: Annotated[float, Field(description="How long to wait for the result "
                                             "before returning a job id (0-55).")] = 45.0,
    ) -> list[str | Image]:
        """The one-call start: ingest the video and return its outline and contact sheets.

        Does what video_probe, video_ingest and video_overview do in sequence. Use it first
        for any video; then drill into a range with video_segment, read small text with
        video_frames, or use video_transcript and video_search. If the work takes longer than
        wait_seconds you get a job_id; poll it with video_status, then call video_overview.
        """
        wait = check_range("wait_seconds", float(wait_seconds), 0.0, _MAX_WAIT)
        check_range("max_sheets", max_sheets, 1, 6)
        opts = _validated_options(None, None, "auto", "medium", True, None, None, None)
        key = ingest_key(source, opts)
        job = app.jobs.submit(key, lambda progress: ingest(source, opts, app.settings, app.store,
                                                           progress))
        done = app.jobs.wait(job.id, wait)
        text = _job_result(done)
        if done.state == "done" and isinstance(done.result, VideoRecord):
            return overview_content(app, done.result.video_id, max_sheets)
        return [text]

    @server.tool(annotations=ToolAnnotations(title="Check an ingest job", read_only_hint=True,
                                             open_world_hint=False))
    @guarded
    def video_status(
        job_id: Annotated[str, Field(description="The job_id returned by video_ingest.")],
    ) -> str:
        """Check a video_ingest job that did not finish in time.

        Returns the video summary when done (including its video_id), the progress while it
        runs, or the coded error if it failed.
        """
        return _job_result(app.jobs.get(job_id))

    @server.tool(annotations=ToolAnnotations(title="Manage cached videos", read_only_hint=False,
                                             destructive_hint=True, idempotent_hint=True,
                                             open_world_hint=False))
    @guarded
    def video_library(
        action: Annotated[str, Field(description="list, delete, or clear.")],
        video_id: Annotated[str | None, Field(description="Required for delete.")] = None,
    ) -> str:
        """List, delete, or clear the cache of ingested videos.

        'list' shows every cached video with its video_id and size; 'delete' removes one;
        'clear' removes them all. Cached videos are reused instead of reprocessed, so only
        delete to free disk space or force a fresh ingest.
        """
        if action == "list":
            records = app.store.list_records()
            if not records:
                return "The library is empty."
            rows = []
            for rec in records:
                when = datetime.fromtimestamp(rec.created_at).strftime("%Y-%m-%d %H:%M")
                size = dir_megabytes(app.store.video_dir(rec.video_id))
                title = (rec.info.title or "").replace("\n", " ")[:80]
                rows.append(f"{rec.video_id}  {fmt_time(rec.info.duration)}  {rec.profile.name}  "
                            f"{size:.1f} MB  {when}  {title}")
            listing = untrusted_block("library", "\n".join(rows))
            return f"{len(records)} cached video(s):\n{listing}"
        if action == "delete":
            if not video_id:
                raise InvalidArgument("video_id is required for delete",
                                      hint="Pass the video_id from video_library list.")
            removed = app.store.delete(video_id)
            return f"deleted {video_id}" if removed else f"no cached video with id {video_id}"
        if action == "clear":
            removed_ids = app.store.evict(0)
            return f"cleared {len(removed_ids)} cached video(s)"
        raise InvalidArgument(f"unknown action: {action!r}", hint="Use list, delete, or clear.")
