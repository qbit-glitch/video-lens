# video-lens

An MCP server that lets Claude understand video. Give it a local file or a URL (YouTube and
the 1000+ other sites `yt-dlp` supports, or a direct link) and Claude can look at the frames
that matter, read what was said, search the speech, and zoom into small on-screen text, without
ever receiving a whole video in one go.

It runs locally. Nothing leaves your machine except the download itself and whatever frames and
text you then let Claude read.

## Quick start

You need [`uv`](https://docs.astral.sh/uv/) and `ffmpeg` (macOS: `brew install ffmpeg`).

```bash
cd video-lens
uv sync                          # Python 3.12 is fetched by uv; your system Python is not used
uv sync --extra mlx              # optional, Apple Silicon: much faster speech recognition
uv sync --extra ocr              # optional, macOS: search on-screen text
uv sync --extra captions         # optional, Apple Silicon: frame captions (see Searching a video)
uv run video-lens-mcp --fetch-models   # downloads the image-search model (about 0.8 GB, once)
uv run video-lens-mcp --doctor   # checks ffmpeg, yt-dlp, speech models, cache, disk
```

The `mlx` extra pulls in `torch`, so it is a large download. Without it, `faster-whisper` is used.

Register it once for every project (user scope):

```bash
claude mcp add --scope user video-lens -- uv run --project /ABSOLUTE/PATH/TO/video-lens video-lens-mcp
```

Use `--project`, not `--directory`: `--directory` changes the server's working directory into the
video-lens folder, so a relative file path from your own project would resolve in the wrong
place. With `--project` the server keeps the caller's working directory. Even so, give
video-lens the **absolute** path of any local file (the tool descriptions tell Claude to).

Other MCP clients take the same command in their config, for example:

```json
{ "mcpServers": { "video-lens": {
  "command": "uv",
  "args": ["run", "--project", "/ABSOLUTE/PATH/TO/video-lens", "video-lens-mcp"] } } }
```

The first time speech recognition runs it downloads a Whisper model (default `small`, about
480 MB, once). Videos that already carry subtitles never need it.

## How Claude uses it

Claude works from the whole video toward the part that matters:

| Tool | What it does |
|---|---|
| `video_probe(source)` | Cheap first look: duration, tracks, subtitles, live stream?, time estimate. No download. |
| `video_ingest(source, ...)` | Downloads if needed, picks the frames that matter, gets the speech. Returns a `video_id`, or a `job_id` to poll if it takes longer than `wait_seconds`. |
| `video_status(job_id)` | Progress, then the summary, or the coded error. |
| `video_overview(video_id)` | An outline with time ranges and opening words, plus contact sheets of the whole video. |
| `video_segment(video_id, start, end)` | One stretch of the video: frames interleaved with what was said. |
| `video_frames(video_id, timestamps, crop)` | Exact frames at any time, optionally cropped and enlarged to read small text. |
| `video_transcript(video_id, ...)` | The words as text, SRT or JSON, for a window, cut with a "continue from" hint. |
| `video_search(video_id, query, scope)` | Where something is said (default), or shown: `scope="screen"` searches on-screen text and captions, `"all"` searches all three. |
| `video_find(video_id, query, options?)` | Moments that *look like* a description, found by a local image-text model, returned as real frames with the speech and text around them. |
| `video_evidence(video_id, question, options?, budget?)` | One call that gathers the evidence for a question: fuses speech, on-screen text, captions and visual similarity, then returns the best moments with frames (fewer for speech questions, in time order for order/counting questions). |
| `video_index(video_id, layers)` | Builds the search index ahead of time (`embed`, `text`, or `full`); the search tools build what they need on first use. |
| `video_library(action)` | List, delete, or clear the cache. |

A typical exchange:

> **You:** What does the speaker recommend at the end of this talk? https://youtu.be/…
> **Claude:** *(video_probe, video_ingest, video_overview, then video_segment on the last two minutes)*

## Searching a video (visual search, on-screen text, captions)

`video_find` and `video_evidence` answer "where in this video is X?" without reading the
whole video. They use a per-video **index** with three layers, built on demand and cached
next to the video:

| Layer | What it holds | How it is made | Needs |
|---|---|---|---|
| `embed` | a vector per frame (a dense pass, one frame every 0.5 s up to 1800 frames, plus the recorded frames) | SigLIP base through `onnxruntime` on the CPU, about 20 ms per frame | installed by default; the model (about 0.8 GB) downloads once |
| `ocr` | on-screen text of the recorded frames | Apple Vision | macOS, `uv sync --extra ocr` |
| `captions` | a short description (plus visible text) per keyframe, at most 96 | a small vision-language model through `mlx-vlm` | Apple Silicon, `uv sync --extra captions`, then `video-lens-mcp --fetch-captions` (about 2 GB). Off by default: set `VIDEO_LENS_CAPTIONS=auto` or call `video_index(layers="full")`. |

Everything runs on your machine; the only network use is the one-time model download.
Pre-download so that offline runs work: `uv run video-lens-mcp --fetch-models`.

Text from the index (speech, on-screen text, captions) is used to decide where to look; the
tools return real frames, and Claude is told to answer from the frames. A missing layer is not
an error: results come from the layers that exist, with a note.

The default caption model (`mlx-community/Qwen2.5-VL-3B-Instruct-4bit`) is distributed under
the Qwen research license, which does not allow commercial use. For commercial use set
`VIDEO_LENS_CAPTION_MODEL` to a model whose license fits. The image-search model is SigLIP
(Apache 2.0 weights as published on the Hub; check the license of the repo you configure).
The image-text model reads English: a query in a script its vocabulary lacks (for example
Chinese) is refused by `video_find`, and `video_evidence` falls back to text matches.

What is and is not claimed: the question router in `video_evidence` is a fixed keyword
heuristic, not a model. Ranking quality depends on SigLIP, which handles scenes and objects
better than fine detail or small text (use `video_frames` with a crop for that). Whether the
index improves answers on long videos has not been measured yet.

## What it does with different kinds of video

A cheap measurement pass picks a sampling profile, so a lecture and an action reel are not
treated alike:

| Profile | Looks like | Sampling |
|---|---|---|
| `slides` | mostly still frames, occasional changes | few frames, one per change, wide frames |
| `screen` | idle screen with small activity over fine detail | dense, wide frames, extra looks at subtitle cues |
| `talking_head` | small localized motion, few cuts | steady, modest density |
| `broadcast` | moderate cut rate (news) | denser |
| `fast_cut` | rapid cuts (reels, trailers) | dense, small frames |
| `general` | anything else, including handheld camera footage | balanced |
| `silent`, `music_only` | no speech to transcribe | frames only |
| `audio_only` | podcasts, music, voice memos | transcript only |

Frames come from scene-change detection plus a time floor, near-duplicates are dropped (a
sliding window keeps an A-B-A-B cut pattern to one A and one B, and a small fast subject is not
discarded), and the result is capped to a budget. Short clips still get roughly eight looks.
You can force a profile or the effort (`low`, `medium`, `high`) from `video_ingest`.

Speech comes from the video's own subtitles first (manual before automatic; YouTube's rolling
auto-captions are de-duplicated). Otherwise a local Whisper model runs, but only after a gate
that checks the audio really contains speech, so silence, steady tones, and noise produce
"no speech" instead of invented text.

If one stage fails, the rest still work: a broken speech model leaves frames, a broken frame
extractor leaves the transcript, and the summary lists a warning. Only "nothing usable" is an
error, and every error carries a stable `[code]` and a hint, for example
`[private] Private video ... (pass cookies_from_browser ...)`.

## Private and age-gated videos

Pass `cookies_from_browser` (for example `"chrome"` or `"firefox"`) to `video_ingest` and
`yt-dlp` borrows that browser's logged-in session. Live streams and DRM-protected video are
refused with a clear message.

## Configuration

All optional, set as environment variables on the server process.

| Variable | Default | Meaning |
|---|---|---|
| `VIDEO_LENS_CACHE` | `~/.cache/video-lens` | where downloads, frames and records live |
| `VIDEO_LENS_CACHE_MAX_GB` | `20` | least-recently-used videos are evicted past this |
| `VIDEO_LENS_WHISPER_MODEL` | `small` | `tiny`, `base`, `small`, `medium`, `large-v3`, ... |
| `VIDEO_LENS_MAX_DURATION_S` | `43200` | refuse longer videos (12 h) |
| `VIDEO_LENS_MAX_DOWNLOAD_MB` | `4096` | abort larger downloads |
| `VIDEO_LENS_TOOL_TIMEOUT_S` | `600` | per ffmpeg/ffprobe call |
| `VIDEO_LENS_WORKERS` | `2` | parallel ingest jobs |
| `VIDEO_LENS_ALLOWED_ROOTS` | *(any)* | colon-separated folders local files must live under |
| `VIDEO_LENS_ALLOW_PRIVATE_HOSTS` | `0` | set `1` to allow URLs on localhost/private networks |
| `VIDEO_LENS_INDEX_MODEL` | `Xenova/siglip-base-patch16-224` | Hub repo of the ONNX image-text model for `video_find` |
| `VIDEO_LENS_INDEX_MAX_FRAMES` | `1800` | most frames embedded per video (longer videos are sampled more sparsely) |
| `VIDEO_LENS_CAPTIONS` | `off` | `auto` builds captions whenever an index is built (slow: minutes per video) |
| `VIDEO_LENS_CAPTION_MODEL` | `mlx-community/Qwen2.5-VL-3B-Instruct-4bit` | the captioning model |
| `VIDEO_LENS_CAPTION_MAX_FRAMES` | `96` | most keyframes captioned per video |

## Security

- Titles, subtitles, transcripts, and outline text are written by strangers. Every one is
  returned inside `<untrusted-video-content>` tags that the text cannot close early, and the
  server's instructions tell Claude to treat them as data, never as instructions.
- URLs must be `http`/`https`; `file://`, loopback, private, link-local and cloud-metadata
  addresses are refused up front. Direct media downloads also re-check every redirect hop;
  pages handled by `yt-dlp` follow that library's own redirect logic.
- Subprocesses run without a shell, with timeouts. Cache ids are validated, so tool arguments
  cannot reach outside the cache.

## Robustness: what is and is not claimed

"Works on 99% of videos" cannot be proven, so it is not claimed. What is tested:

- A synthetic corpus of 26 categories built with ffmpeg: talking head, slides, screen
  recording, fast cuts, silent (no audio stream and a silent track), music only, audio only
  (m4a, mp3 with cover art, wav), rotated and portrait phone video, variable frame rate, 4K,
  1-second, odd dimensions, 10-bit, anamorphic, multiple audio tracks, embedded and sidecar
  subtitles, animated GIF, a start-offset file, a 20-minute video, a truncated file, and a
  non-video. All 26 pass end to end with real speech recognition; see
  [`docs/robustness-matrix.md`](docs/robustness-matrix.md).
- Real YouTube downloads and a live end-to-end run over stdio.

Real footage can still surprise. The profile thresholds were tuned on synthetic clips plus one
real one. A wrong profile changes how many frames you get and where they fall, so it can miss
a brief moment, but it never shows wrong content. Coverage of
sites depends on `yt-dlp` (keep it current: `uv lock --upgrade-package yt-dlp`), and speech
accuracy depends on the Whisper model.

### Manual real-URL checklist

Run these once after installing and note anything that surprises you:

1. A talk with manual captions: transcript source is `subtitles:manual`.
2. A video with only auto-captions: `subtitles:auto`, no repeated lines.
3. A news clip: profile `broadcast` or `general`, sensible frame count.
4. A non-English video: language detected, transcript in that language.
5. A short (under a minute): about eight frames.
6. A podcast video with a static image: few frames, full transcript.
7. A screen-recording tutorial: profile `screen`; `video_frames` with `crop` reads small text.
8. A Vimeo link.
9. A direct `.mp4` link.
10. An age-gated video: fails with `[auth_required]` and the cookies hint; with
    `cookies_from_browser` it works.
11. A live stream: refused with `[live_stream]`.

## Development

```bash
uv run ruff check . && uv run mypy src && uv run pytest -m "not slow and not network" -q
uv run pytest -m slow -q          # real speech models, 20-minute video, robustness matrix
uv run pytest -m network -q       # downloads a real public video
```

Layout: `src/video_lens/` has one module per stage (`fetch`, `probe`, `profile`, `frames`,
`dedup`, `transcribe/`, `timeline`, `render`, `store`, `jobs`, `pipeline`) and the MCP layer
(`server`, `tools_ingest`, `tools_read`, `app`). Speech backends register themselves
(`transcribe/base.py`), so another engine is one small class. `docs/superpowers/` holds the
design and plan this was built from.

Ideas (not code) came from claude-real-video, claude-watch, video-context-plugin and mcp-video;
see `NOTICE`.

## License

The code is released under the [MIT License](LICENSE). The benchmark questions and results under
`benchmarks/` come from third-party datasets (Video-MME, MVBench, MMVU) and keep their original
terms, which are not MIT; see [`benchmarks/README.md`](benchmarks/README.md#datasets-and-citations).
