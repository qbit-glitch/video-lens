# video-lens: design

Status: design calls made by Claude on the user's behalf (the user opted out of questions and said "take the necessary design decisions for me"). Anything below is Claude's call unless marked **User**.

## Intent

**User:** Claude cannot watch video. Build **one MCP server** that makes any video understandable to Claude, usable from any project, and robust "for 99% of the different categories of videos" (academic, entertainment, news, screen recordings, and so on). **User:** Python floor is 3.12 under `uv` (confirmed after the user mentioned having 3.10 installed; current yt-dlp, Pillow and numpy no longer support 3.10).

Method (from the earlier discussion): extract frames and audio, transcribe, and give Claude timestamped frame + transcript pairs. Four open-source repos were studied through graphify graphs (`research/graphs/`): claude-real-video (scene-change + dedup, subtitles-first, windowing), claude-watch (effort levels, timestamped frame names, cost estimate), video-context-plugin (private-URL auth, dependency bootstrap), mcp-video (sampling and caching plan). Their ideas are reused; code is written from scratch (mcp-video has no license).

## Goals

1. Works as a stdio MCP server registered at user scope, so every project can use it.
2. Handles any video Claude is likely to be given: local files and URLs (YouTube and the 1000+ yt-dlp sites, direct links), any length, with or without speech, silent, music-only, audio-only, portrait/rotated, variable frame rate, 4K, odd codecs, multi-audio tracks, embedded subtitles, GIFs.
3. Never dumps a whole video into context. Claude reads progressively: probe, then overview, then windows, then exact frames.
4. Degrades gracefully: a failing stage (caption download, Whisper, one frame) becomes a warning, not a crash. Hard failures return a coded error plus a hint.
5. Local-first: nothing leaves the machine except the fetch itself and what Claude is shown.
6. Long jobs never hit client timeouts: ingest is a background job with status polling.

## Non-goals

- Live streams (rejected with a clear error). DRM-protected video (rejected).
- Training or fine-tuning any model. Cloud transcription APIs.
- OCR in v1 (Claude reads on-screen text from frames; `video_frames` supports high-resolution crops for that).
- Speaker diarization in v1.
- A guarantee of "99%". That number cannot be proven without a corpus. Success is defined as: every category in the synthetic corpus matrix (26 categories, `tests/corpus.py`) passes, plus a manual real-URL checklist in the README. Real-world coverage then depends on yt-dlp site support and Whisper quality, and the README says so.

## Anti-goals

- Hallucinated transcripts for silent or music-only audio.
- A stack trace as the answer to a private, age-gated, geo-blocked, or deleted video.
- Returning hundreds of images in one tool result.

## Constraints

- Python `>=3.12,<3.14`, managed by `uv`.
- `mcp>=2.3,<3`. In mcp 2.x the class is `mcp.server.mcpserver.MCPServer` (not `FastMCP`), with `Image`, `Context`, and `Context.report_progress`.
- stdout belongs to the MCP protocol. All logging goes to stderr via `logging`.
- ffmpeg and ffprobe are required system tools. yt-dlp is a Python dependency.
- Files stay at 200-400 lines (hard cap 800), type hints everywhere, frozen dataclasses for config and models, no bare `except`, no `print`, registry pattern for transcription backends. These come from the user's global style rules.

## Architecture

```
MCP tools (server.py)  ->  pipeline.py  ->  fetch -> probe -> profile -> frames || transcribe -> timeline
                              |                                                      |
                          jobs.py (background)                              store.py (content-addressed cache)
```

- **Profiles:** a cheap measurement pass (scene rate, motion, static ratio, silence ratio) picks one of: `slides`, `screen`, `talking_head`, `broadcast`, `fast_cut`, `music_only`, `silent`, `audio_only`, `general`. A profile is a `SamplingParams` set (scene threshold, floor interval, frame cap, width, dedup threshold, adaptive, text anchors). The user can override.
- **Frames:** candidate times come from ffmpeg scene detection plus a time floor, plus first/last, plus subtitle-cue anchors for text-heavy profiles. Each frame is extracted by seeking to its time (robust for variable frame rate and rotation), then near-duplicates are dropped with a sliding-window comparison (A-B-A cuts kept once) plus a local-change channel (small fast action is not lost), then capped to the frame budget with even spacing.
- **Speech:** subtitles first (manual, then auto, with rolling-caption cleanup), else a local Whisper backend (mlx-whisper on Apple Silicon, faster-whisper elsewhere), after a silence gate so non-speech audio yields `speech="none"` and no text.
- **Cache:** content-addressed under `~/.cache/video-lens/` (override `VIDEO_LENS_CACHE`). Holds the source video (needed for zoom and later windows), frames, transcript, `record.json`. Atomic writes, per-video file locks, LRU eviction by size, schema versioning.
- **Untrusted content:** titles, subtitles, and transcripts are attacker-controlled text. Every tool result wraps them in labeled untrusted-content fences and the server `instructions` tell Claude to treat them as data.

## Tools

| Tool | Purpose |
|---|---|
| `video_probe(source)` | Cheap: duration, tracks, subtitle availability, live/private detection, estimates. No download for URLs. |
| `video_ingest(source, window_start?, window_end?, profile="auto", effort="medium", transcribe=true, langs?, cookies_from_browser?, wait_seconds=45)` | Runs the pipeline as a job. Returns the record summary, or a `job_id` if still running after `wait_seconds`. Same source + options never runs twice. |
| `video_status(job_id)` | Stage, percent, result or coded error. |
| `video_overview(video_id, max_sheets=4)` | Outline (time-ranged chapters with opening words), profile, warnings, plus contact-sheet images with timestamp labels. |
| `video_segment(video_id, start, end, max_frames=12, width=1024)` | Interleaved frames and transcript for one window. |
| `video_frames(video_id, timestamps, width=1280, crop?)` | Exact frames on demand, optionally cropped and enlarged for reading small text. |
| `video_transcript(video_id, start?, end?, format="text", max_chars=20000)` | Transcript as text, srt, or json, windowed, truncated with an explicit marker. |
| `video_search(video_id, query, max_results=10)` | Transcript search with timestamps and context. |
| `video_library(action, video_id?)` | List, delete, or clear cached videos. |

Registration for every project (the user runs it; the build does not):
`claude mcp add --scope user video-lens -- uv run --directory <abs path>/video-lens video-lens-mcp`

## Left to the builder

Exact numeric thresholds per profile (start from the plan's table, tune against the corpus), JPEG quality ladder, thumbnail grid layout, Whisper model default (`small`, multilingual), internal helper names.
