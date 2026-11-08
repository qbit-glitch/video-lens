# video-lens real-world benchmark (stage 1: Video-MME, ~5-minute videos)

Status: design agreed in conversation; the numbered calls marked **Claude's call** were made by Claude and are open to change.

## Intent

**User:** measure honestly how well Claude, running through Claude Code on a **subscription only** (no API key), understands real videos when it uses `video-lens`, compared with (a) simpler ways of giving Claude video, and (b) the published results of A* conference papers (ICML, ICLR, AAAI, NeurIPS and similar) on the same benchmark.

**User:** "better" means: if `video-lens` beats the published numbers or the other arms, the report shows it **with confidence intervals**. The user wants a result they can defend, not a rigged one: nothing is claimed that the measurements do not support, and losses are reported as plainly as wins.

**User:** time budget. Building and preparing may take days or weeks. The scored test run is a **5-hour continuous window** in which Claude answers benchmark questions. Stage 1 uses videos of **about 5 minutes** only; other lengths come later.

## Why Video-MME (Claude's call)

It is the benchmark the recent video-LLM papers report on, its questions are multiple choice (automatic, unbiased scoring), its 900 videos are public YouTube with official files, and it has per-length results (short / medium / long) and per-task-type results. Its **medium** class (4 to 15 minutes) contains the ~5-minute videos wanted here. The dataset is `lmms-eval/Video-MME` on Hugging Face (renamed from `lmms-lab/Video-MME`), public and ungated: 2,700 questions, 3 per video, over 900 videos (300 each in the short, medium and long classes). The video files are in 20 zip chunks (about 101 GB), so only the selected videos are fetched, using HTTP range reads on the zips; YouTube is the fallback.

## Goals

1. Subscription only. Every model call is a `claude -p` run. No API key anywhere.
2. Fair, paired comparison: every arm answers the same questions with the same model, prompt, system prompt and effort.
3. Pre-registered protocol: the video selection, the dev/test split, the prompts, the arms, and the definition of "better" are written down and checksummed **before** the test run.
4. Honest statistics: Wilson 95% intervals per arm, paired differences with intervals and an exact test between arms, breakdowns by task type and domain.
5. Honest comparison with the literature: every published number carries a source URL, a verbatim quote, and a retrieval date, or it is not shown.
6. Resumable and interruption-safe: a subscription usage limit, a crash, or a closed laptop loses nothing already scored.
7. Reproducible: the report records the `video-lens` commit, model id, `claude` CLI version, seeds, and prompt hashes.

## Non-goals

- The full 2,700-question evaluation, long videos (30-60 min), and other benchmarks. They follow in later stages.
- Any API-key-based evaluation.
- Training or fine-tuning.

## Anti-goals (what would make this a failure even if it ran)

- Tuning anything on the test videos, or choosing which videos to report after seeing results.
- Reporting only the arms or categories that look good.
- A model grading its own answers.
- Published numbers copied from memory, or compared without saying that the setups differ.
- A run that could look up the answer: web search, shell access, the user's own settings, or other MCP servers loaded.

## The experiment

**Selection.** From Video-MME's medium class, take videos whose real duration is 4:30 to 5:30 (widened to 4:00 to 6:00 only if fewer than 30 qualify). Real durations come from `yt-dlp` metadata, confirmed with `ffprobe` on the fetched file. Every video dropped (unavailable, undecodable, out of range) is listed in the report.

**Dev and test split.** By video, seeded, written to `split.json` with a checksum before any test run. Dev videos may be used to tune `video-lens` (profiles, frame budgets) and to run the pilot. Test videos are touched once, after the code is frozen.

**Arms (all use the same Claude model, pinned explicitly; Claude's call: the session default `claude-sonnet-5-5`):**

| Arm | What the model gets |
|---|---|
| `blind` | the question and options only. Measures how much is answerable without the video. |
| `uniform` | K evenly spaced frames, readable as image files. |
| `uniform_speech` | the same K frames plus the transcript text. |
| `video_lens` | the `video-lens` MCP server, used as a person would: probe, ingest, overview, segment, frames, search. |

K for `uniform` and `uniform_speech` equals the number of frames `video-lens` kept for that video (minimum 8), so the comparison isolates **how frames are chosen and how the tools are used**, not how many frames there are. The transcript for `uniform_speech` comes from the same speech pipeline, so speech quality is held equal.

**Prompt.** The standard Video-MME multiple-choice instruction (answer with only the option letter), the same text in every arm; its wording and hash are recorded.

**Isolation of every run.** An empty temporary working directory; only the project's settings source (never the user's: no hooks, no global instructions, no plugins); other MCP servers disabled (`--strict-mcp-config`); a minimal fixed system prompt; built-in tools restricted per arm (`blind`: none; frame arms: file read only; `video_lens`: only its own MCP tools); no web access. The harness reads each run's init event and **rejects and re-runs** any run whose tools, MCP servers, or hooks differ from the arm's specification.

**Scoring.** The answer letter is extracted automatically. Ambiguous or missing answers count as **invalid** (wrong) and are reported as a rate. Nothing is graded by a model.

**Scheduling.** Questions are shuffled with a recorded seed; for each question all arms run together, so an interrupted run always leaves complete paired data for a prefix of the questions. Several workers run in parallel (the pilot decides how many). Usage-limit responses pause the run until the limit resets; the clock for the 5-hour window counts only active time and stops at 5 hours of wall clock regardless.

**Statistics.** Accuracy with Wilson 95% intervals per arm; paired accuracy differences between arms with bootstrap intervals and an exact McNemar test; breakdowns by task type and domain, flagged "too few questions" below a minimum count.

**Published comparison.** A registry of published Video-MME results (medium split, with and without subtitles) for the A* papers' models, each with paper, venue, year, setting, number, source URL, verbatim quote, and retrieval date, gathered by reading the sources. The report states plainly that the published numbers use the full medium split (about 900 questions), other prompts, and other frame budgets, whereas this run uses about 100 questions of ~5-minute videos, so small differences cannot be called either way.

**Definition of "better" (pre-registered).** (1) Versus the other arms: `video_lens` is better if its paired accuracy difference has a 95% interval that excludes zero in its favour. (2) Versus the literature: `video_lens` is reported as above a published number only if its point estimate is higher; it is reported as **clearly** above only if the lower end of its 95% interval is also higher. Ties and losses are reported with the same prominence.

## Constraints

- Python 3.12 under `uv`, inside the existing `video-lens` repository on its own branch (`bench/video-mme-5min`); code in `benchmarks/vmme/`, kept out of the shipped `video_lens` package; extra dependencies in a `bench` dependency group.
- Files stay at 200-400 lines (hard cap 800), full type hints, frozen dataclasses, no bare `except`, no `print` (logging), same lint/type gate as the main project.
- No secrets in files. No API keys at all.
- Tests never call the real `claude` CLI: a fake executable stands in, so tests use no subscription.

## Operating procedure (after the harness is built)

1. **Prepare (no clock):** select videos, fetch them, run `video-lens` ingest on each (recording ingest time as a cost metric), build the arm inputs.
2. **Pilot (dev set, about 10 questions):** measure seconds and tokens per run, check isolation, see how the subscription's usage limit behaves; choose the worker count and the sample size from this.
3. **Tune (optional, dev only):** improve `video-lens` if the dev results show a fixable weakness.
4. **Freeze:** commit, record the commit hash, `split.json` checksum, prompt hash, model id.
5. **Test run:** the 5-hour window, once.
6. **Report:** `benchmarks/results/<run-id>/report.md` plus CSV, including exclusions, interruptions, invalid rates, and every arm.

The 5-hour test run starts only on the user's go-ahead.

## Left to the builder

File formats, worker count (set by the pilot), the exact minimal system prompt, and how to parse the usage-limit message (discovered by observing it).
