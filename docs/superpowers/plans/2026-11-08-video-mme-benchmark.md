# video-lens Video-MME Benchmark (stage 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A reproducible, subscription-only benchmark harness that measures Claude + `video-lens` against three controls and against sourced published numbers on ~5-minute Video-MME videos, with pre-registered claims and honest statistics.

**Architecture:** `benchmarks/vmme/` (kept out of the shipped package): metadata -> selection -> frozen dev/test split -> video acquisition -> per-video preparation (video-lens ingest + uniform frames) -> isolated `claude -p` runs per (question, arm) -> append-only results -> statistics -> report with code-evaluated claims.

**Tech Stack:** Python 3.12 (uv), pandas/pyarrow (metadata), remotezip (HTTP range reads of zips), yt-dlp (durations, fallback), the existing `video_lens` package, the `claude` CLI in print mode, pytest, ruff, mypy.

**Spec:** `docs/superpowers/specs/2026-11-08-video-mme-benchmark-design.md`

## Global Constraints

- Python `>=3.12,<3.14`; all commands via `uv run`; benchmark code in `benchmarks/vmme/`, tests in `benchmarks/tests/`; extra dependencies in a `bench` dependency group in `pyproject.toml` (`pandas`, `pyarrow`, `remotezip`).
- **No API keys, ever.** Every model call is `claude -p`. The harness never reads or sets `ANTHROPIC_API_KEY`; a test asserts the child environment contains no key variable.
- Files 200-400 lines (hard cap 800); full type hints; `@dataclass(frozen=True)` for records; no bare `except`; logging, never `print` (CLI output uses `sys.stdout.write`); no mutable default args.
- Tests never run the real `claude` CLI or hit the network unless marked `network`; a fake `claude` executable stands in. Gate before every commit: `uv run ruff check . && uv run mypy src benchmarks && uv run pytest -m "not slow and not network" -q`.
- Reuse `video_lens` (`pipeline.ingest`, `frames.extract_frame`, `probe.probe_file`, `store.Store`); do not duplicate its logic.
- Every statistic and verdict in the report is computed by code from stored results; no number in `report.md` is typed by hand. Published numbers come only from `data/published_videomme.json`, validated by `load_published`.
- Large artifacts (downloaded videos, frames, per-video caches, the HF parquet) live under `benchmarks/work/`, which is git-ignored (add it to `.gitignore` in Task 1). Only `selection.json`, `split.json`, `freeze.json`, `results.jsonl`, `report.md`, `results.csv`, and `data/published_videomme.json` are committed.
- Dataset: `lmms-eval/Video-MME` (renamed from `lmms-lab/Video-MME`; public). Parquet at `videomme/test-00000-of-00001.parquet` with columns `video_id` (e.g. `"001"`), `duration` (class: short/medium/long), `domain`, `sub_category`, `url`, `videoID` (YouTube id), `question_id`, `task_type`, `question`, `options` (array of `"A. ..."` strings), `answer` (letter). 2,700 rows, 3 questions per video, 300 videos per class.

## Review Focus

Failure modes the spec implies that no single feature test covers; each has a pinning test in the task named in brackets.

1. **Answer-leak paths.** A run must not be able to look up the answer: no web tools, no shell, no user settings/hooks/plugins, no other MCP servers, and an empty working directory. Any run whose init event differs from its arm's specification is rejected and re-run. [Task 7]
2. **Selection and reporting bias.** The split is frozen and checksummed before the test run; the `run` command refuses to start without a matching freeze record; every excluded video and every arm appears in the report even when it loses. [Task 3, Task 11, Task 12]
3. **Interrupted runs and usage limits.** Resumable and duplicate-free; an interruption leaves complete paired data for a prefix of the questions; a partial report is labelled partial. [Task 8, Task 9]
4. **Misparsed answers.** "The answer is not A", "A or B", or a refusal must never count as correct; the invalid-answer rate is reported per arm. [Task 5]
5. **Fabricated or stale published numbers.** A published number without an `https` source URL, a verbatim quote containing the number, and a retrieval date is rejected; comparisons carry the "different setup" caveat. [Task 11]

---

### Task 1: Scaffold and Video-MME metadata

**Files:**
- Create: `benchmarks/__init__.py`, `benchmarks/vmme/__init__.py`, `benchmarks/vmme/data.py`, `benchmarks/tests/conftest.py`
- Modify: `pyproject.toml` (bench dependency group; `testpaths` and ruff `src` include `benchmarks`; mypy `files = ["src", "benchmarks"]`; `ignore_missing_imports` for `pandas`, `pyarrow`, `remotezip`)
- Test: `benchmarks/tests/test_data.py`

**Interfaces:**
- Produces: `Question(question_id: str, video_key: str, youtube_id: str, task_type: str, question: str, options: tuple[str, ...], answer: str)`; `VideoMeta(video_key: str, youtube_id: str, url: str, domain: str, sub_category: str, duration_class: str, questions: tuple[Question, ...])` (both frozen); `class DataError(ValueError)`; `PARQUET_URL: str` (the `resolve/main` URL of the parquet); `load_metadata(cache_dir: Path, parquet: Path | None = None) -> list[VideoMeta]` (downloads the parquet into `cache_dir` if `parquet` is None and no cached copy exists; groups rows by `video_id`; sorted by `video_key`).

- [ ] **Step 1: Write failing tests**: `test_load_metadata_groups_three_questions_per_video` (synthetic parquet of 2 videos x 3 rows written with pandas in `tmp_path`; asserts keys, `youtube_id`, `duration_class`, 3 `Question`s each with `options` as a 4-tuple); `test_answer_must_be_one_of_the_option_letters` (row with answer `"E"` raises `DataError`); `test_a_video_without_exactly_three_questions_raises`; `test_missing_column_raises_data_error`; `@network test_real_metadata_has_the_published_shape` (900 videos, 2,700 questions, 300 per class).
- [ ] **Step 2: Run** `uv run pytest benchmarks/tests/test_data.py -q -m "not network"` -> FAIL (module missing).
- [ ] **Step 3: Implement** `data.py`; add the bench group and config; `uv sync --group bench`.
- [ ] **Step 4: Run** the same command -> PASS; run the gate; run the network test once and read the numbers.
- [ ] **Step 5: Commit** `feat(bench): scaffold and Video-MME metadata loader`.

### Task 2: Real durations and video selection

**Files:**
- Create: `benchmarks/vmme/select.py`
- Test: `benchmarks/tests/test_select.py`

**Interfaces:**
- Consumes: `VideoMeta`.
- Produces: `fetch_durations(videos: Sequence[VideoMeta], cache_file: Path, *, extractor: Callable[[str], float | None] | None = None, workers: int = 8) -> dict[str, float]` (video_key -> seconds; default extractor reads `duration` from yt-dlp metadata without downloading; results, including failures, cached in `cache_file` so a second call makes no extractor calls; failures are retried once per call only if not cached as failed in the same run); `Selection(selected: tuple[VideoMeta, ...], excluded: dict[str, str])`; `select_videos(videos: Sequence[VideoMeta], durations: Mapping[str, float], lo: float, hi: float, duration_class: str = "medium") -> Selection` (reasons: `"wrong class"`, `"duration unknown"`, `"outside range"`); `choose_range(videos, durations, ranges: Sequence[tuple[float, float]] = ((270, 330), (240, 360)), minimum: int = 30, duration_class: str = "medium") -> tuple[float, float]` (first range with at least `minimum` selected videos, else the widest).

- [ ] **Step 1: Write failing tests**: `test_durations_are_cached_and_not_refetched` (fake extractor with a call counter); `test_select_by_range_and_class_records_every_exclusion_reason`; `test_unknown_duration_is_excluded_not_guessed`; `test_choose_range_widens_only_when_too_few`; `test_extractor_exception_is_a_recorded_failure_not_a_crash`.
- [ ] **Step 2: Run** `uv run pytest benchmarks/tests/test_select.py -q` -> FAIL.
- [ ] **Step 3: Implement** with a thread pool; the default extractor uses `yt_dlp.YoutubeDL({"quiet": True, "skip_download": True, "noplaylist": True})`.
- [ ] **Step 4: Run** -> PASS; gate.
- [ ] **Step 5: Commit** `feat(bench): duration probing and video selection`.

### Task 3: Frozen dev/test split

**Files:**
- Create: `benchmarks/vmme/split.py`
- Test: `benchmarks/tests/test_split.py`

**Interfaces:**
- Produces: `Split(seed: int, dev: tuple[str, ...], test: tuple[str, ...], criteria: dict[str, object])` (frozen; video keys sorted); `class SplitFrozen(RuntimeError)`; `class SplitTampered(RuntimeError)`; `make_split(selected: Sequence[str], seed: int, dev_fraction: float, criteria: Mapping[str, object]) -> Split` (deterministic via `random.Random(seed)`; disjoint; dev gets `round(n * dev_fraction)` videos, at least 1 and at most `n - 1` when `n >= 2`); `write_split(split: Split, path: Path) -> str` (writes canonical JSON including a sha256 `checksum` of the content; returns the checksum; raises `SplitFrozen` if `path` exists); `load_split(path: Path) -> Split` (raises `SplitTampered` if the checksum does not match).

- [ ] **Step 1: Write failing tests**: `test_same_seed_same_split_and_disjoint`; `test_dev_fraction_bounds_for_tiny_inputs`; `test_write_returns_checksum_and_refuses_to_overwrite`; `test_editing_the_file_by_hand_is_detected` (change one test id, expect `SplitTampered`); `test_round_trip_preserves_criteria`.
- [ ] **Step 2: Run** `uv run pytest benchmarks/tests/test_split.py -q` -> FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** -> PASS; gate.
- [ ] **Step 5: Commit** `feat(bench): frozen checksummed dev/test split`.

### Task 4: Video acquisition from the official zips

**Files:**
- Create: `benchmarks/vmme/acquire.py`
- Test: `benchmarks/tests/test_acquire.py`

**Interfaces:**
- Consumes: `VideoMeta`, `video_lens.probe.probe_file`, `video_lens.fetch.fetch`.
- Produces: `CHUNKS: tuple[str, ...]` (the 20 `videos_chunked_NN.zip` URLs under `lmms-eval/Video-MME`); `ZipEntry(chunk: str, name: str)`; `build_zip_index(chunks: Sequence[str], opener: Callable[[str], ZipLike] = remote_zip_opener) -> dict[str, ZipEntry]` (member file stem -> entry, read from each zip's central directory without downloading the archive); `FetchedVideo(path: Path | None, source: str, error: str | None, duration: float | None)`; `fetch_video(meta: VideoMeta, dest_dir: Path, index: Mapping[str, ZipEntry], settings: Settings, *, opener=remote_zip_opener, ytdlp_fallback: bool = True) -> FetchedVideo` (zip range read first, validated with `probe_file`; then `yt-dlp` via `video_lens.fetch.fetch`; never raises for an unavailable video); `fetch_all(videos, dest_dir, index, settings, workers: int = 4) -> dict[str, FetchedVideo]` (resumable: an existing file that probes cleanly is reused).

- [ ] **Step 1: Write failing tests**: with an in-memory zip served by a fake `opener`: `test_member_is_extracted_without_reading_other_members`; `test_video_missing_from_zip_falls_back_to_ytdlp` (fallback injected); `test_undecodable_file_is_reported_not_returned`; `test_fetch_all_is_resumable_and_reports_failures`; `test_unavailable_video_returns_an_error_not_an_exception`. `@network test_chunk_one_central_directory_lists_video_files` (names look like YouTube ids with a video extension).
- [ ] **Step 2: Run** `uv run pytest benchmarks/tests/test_acquire.py -q -m "not network"` -> FAIL.
- [ ] **Step 3: Implement** with `remotezip.RemoteZip`; confirm the member naming scheme against the real listing in the network test and adapt the index key accordingly.
- [ ] **Step 4: Run** -> PASS; gate; run the network test.
- [ ] **Step 5: Commit** `feat(bench): acquire videos from official zips with fallback`.

### Task 5: Prompt, answer extraction, scoring

**Files:**
- Create: `benchmarks/vmme/scoring.py`
- Test: `benchmarks/tests/test_scoring.py`

**Interfaces:**
- Consumes: `Question`.
- Produces: `PROMPT_INSTRUCTION: str` (the standard Video-MME multiple-choice instruction: answer with only the letter of the correct option; **verify the exact wording against the official Video-MME / lmms-eval source and record the source URL in a module comment**); `build_prompt(q: Question) -> str` (instruction, the question, one option per line, then the answer cue the official prompt uses); `prompt_hash() -> str` (sha256 of the instruction and template); `Outcome(letter: str | None, valid: bool, correct: bool)`; `extract_letter(text: str, letters: str = "ABCD") -> str | None`; `score(q: Question, text: str) -> Outcome`.

- [ ] **Step 1: Write failing tests** (parametrized table): `"C"`, `"C."`, `"(C)"`, `"**C**"`, `"Answer: C"`, `"The best answer is C."`, `"C. Berries"` -> `"C"`; `"The answer is not A"`, `"A or B"`, `"Either A or C"`, `"I cannot determine this"`, `""`, `"Looking at the frames, option B seems plausible but A is also possible"` -> `None`; `"c"` -> `"C"` only when it is the whole answer; a letter outside `ABCD` (`"E"`) -> `None`; `score` marks `None` as invalid and wrong, and a valid wrong letter as valid and wrong; `test_prompt_contains_every_option_and_the_instruction`; `test_prompt_hash_changes_when_the_instruction_changes`.
- [ ] **Step 2: Run** `uv run pytest benchmarks/tests/test_scoring.py -q` -> FAIL.
- [ ] **Step 3: Implement** with anchored regexes: decisive forms only; any negation, "or", or more than one distinct letter in the decisive position is ambiguous.
- [ ] **Step 4: Run** -> PASS; gate.
- [ ] **Step 5: Commit** `feat(bench): prompt, strict answer extraction, scoring`.

### Task 6: Per-video preparation for the arms

**Files:**
- Create: `benchmarks/vmme/prepare.py`
- Test: `benchmarks/tests/test_prepare.py`

**Interfaces:**
- Consumes: `VideoMeta`, `video_lens.pipeline.ingest`, `video_lens.frames.extract_frame`, `video_lens.store.Store`, `video_lens.config.Settings`.
- Produces: `Prepared(video_key: str, video_path: Path, cache_dir: Path, k: int, frames_dir: Path, uniform_frames: tuple[Path, ...], transcript_path: Path, ingest_seconds: float, speech: str, duration: float, video_lens_video_id: str)` (frozen, JSON-serializable via `to_dict`/`from_dict`); `prepare_video(meta: VideoMeta, video_path: Path, work_dir: Path, settings: Settings) -> Prepared` (runs `video_lens` ingest with default options into `work_dir/"cache"`, timing it; `k = max(8, len(record.frames))`; K uniform frames at `(i + 0.5) * duration / K`, width 1024, in `work_dir/"uniform"`; writes `transcript.txt` as `[HH:MM:SS] text` lines, or a one-line note when there is no speech; writes `prepared.json`); `prepare_all(items: Sequence[tuple[VideoMeta, Path]], work_root: Path, settings: Settings, workers: int = 2) -> dict[str, Prepared]` (resumable via `prepared.json`).

- [ ] **Step 1: Write failing tests** (a tiny ffmpeg-generated clip, no speech): `test_k_equals_video_lens_frames_with_a_floor_of_eight`; `test_uniform_frames_are_evenly_spaced_and_exist`; `test_transcript_note_when_there_is_no_speech`; `test_prepare_all_reuses_existing_prepared_json`; `test_prepared_round_trips_through_json`; `test_ingest_seconds_is_recorded`.
- [ ] **Step 2: Run** `uv run pytest benchmarks/tests/test_prepare.py -q` -> FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** -> PASS; gate.
- [ ] **Step 5: Commit** `feat(bench): prepare arm inputs per video`.

### Task 7: Isolated `claude -p` runner

**Files:**
- Create: `benchmarks/vmme/runner.py`, `benchmarks/tests/fake_claude.py`
- Test: `benchmarks/tests/test_runner.py`

**Interfaces:**
- Consumes: `Question`, `Prepared`, `score`, `build_prompt`.
- Produces: `Arm = Literal["blind", "uniform", "uniform_speech", "video_lens"]`; `ARMS: tuple[Arm, ...]`; `RunConfig(claude_bin: str, model: str, effort: str | None, timeout_s: int, system_prompt: str, video_lens_project: Path, work_root: Path)`; `RunSpec(question: Question, arm: Arm, prepared: Prepared | None)`; `arm_prompt(spec: RunSpec) -> str` (blind: the question prompt only; frame arms: tells the model the folder and count of evenly spaced frames to view with its file-read tool, and for `uniform_speech` the transcript file; `video_lens`: tells it to use the `video-lens` tools on the absolute video path; the benchmark question text is identical across arms); `write_mcp_config(prepared: Prepared, cfg: RunConfig, path: Path) -> Path` (server `video-lens` started with `uv run --project <video_lens_project> video-lens-mcp`, `VIDEO_LENS_CACHE` set to `prepared.cache_dir`); `build_command(spec: RunSpec, cfg: RunConfig, mcp_config: Path | None) -> list[str]` (flags: `-p`, `--output-format stream-json --verbose`, `--no-session-persistence`, `--setting-sources project`, `--disable-slash-commands`, `--strict-mcp-config`, `--system-prompt`, `--model`; `blind`: `--tools ""`; frame arms: `--tools Read --allowedTools Read --add-dir <frames dir>`; `video_lens`: `--tools "" --mcp-config <path> --allowedTools "mcp__video-lens__*"`; **the exact flag spellings are verified against the real CLI in the pilot and adjusted here if needed**); `ParsedRun(init: dict[str, Any], text: str, turns: int, usage: dict[str, Any], is_error: bool, cost_list_usd: float | None)`; `parse_stream(stdout: str) -> ParsedRun` (ignores non-JSON lines such as the stdin warning); `check_isolation(init: dict[str, Any], arm: Arm) -> list[str]` (problems: tools differing from the arm's allowed set, MCP servers other than `video-lens` (or any on non-`video_lens` arms), hooks present, skills or slash commands present); `detect_limit(stdout: str, stderr: str) -> float | None` (epoch seconds when a usage limit resets, parsed from the observed message); `RunResult(question_id, arm, text, letter, valid, correct, turns, seconds, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, cost_list_usd, isolation_problems: tuple[str, ...], error: str | None, limit_reset: float | None, attempt: int, finished_at: float)` with `to_dict`/`from_dict`; `run_one(spec: RunSpec, cfg: RunConfig, attempt: int = 1) -> RunResult` (empty temp cwd per run, child environment copied from the parent with any `ANTHROPIC_*` key variable removed, timeout handling, isolation check, scoring).

- [ ] **Step 1: Write failing tests** with `fake_claude.py` (a Python script emitting canned stream-json for a scenario named in an environment variable): `test_command_for_each_arm_has_exactly_its_tools_and_flags`; `test_blind_command_has_no_mcp_config_and_no_tools`; `test_video_lens_command_is_strict_mcp_and_only_its_tools`; `test_child_environment_has_no_api_key_variables` (set `ANTHROPIC_API_KEY` in the parent; assert it is absent for the child); `test_isolation_violations_are_flagged` (init event listing `Bash`, an extra MCP server, a hook, or a skill -> problems list names each); `test_result_with_isolation_problems_is_marked_and_not_scored_as_valid`; `test_parse_stream_ignores_noise_and_reads_usage`; `test_timeout_becomes_an_error_result_not_an_exception`; `test_nonzero_exit_becomes_an_error_result`; `test_usage_limit_message_gives_a_reset_time` (fixture text captured from the real CLI during the pilot; until then a plausible fixture is marked as such); `test_the_working_directory_is_empty_and_unique_per_run`; `test_answer_is_scored_with_the_strict_extractor`.
- [ ] **Step 2: Run** `uv run pytest benchmarks/tests/test_runner.py -q` -> FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** -> PASS; gate.
- [ ] **Step 5: Commit** `feat(bench): isolated claude -p runner with isolation checks`.

### Task 8: Result store and schedule

**Files:**
- Create: `benchmarks/vmme/store.py`, `benchmarks/vmme/schedule.py`
- Test: `benchmarks/tests/test_store.py`, `benchmarks/tests/test_schedule.py`

**Interfaces:**
- Consumes: `RunResult`, `Question`, `Arm`.
- Produces: `ResultStore(path: Path)` with `append(result: RunResult) -> None` (one JSON line, flushed and fsynced, guarded by a file lock), `load() -> list[RunResult]` (a torn final line is ignored with a warning), `completed() -> set[tuple[str, Arm]]` (only results with no isolation problems and no infrastructure error), `attempts(question_id: str, arm: Arm) -> int`; `make_schedule(questions: Sequence[Question], arms: Sequence[Arm], seed: int) -> list[tuple[Question, Arm]]` (questions shuffled with `random.Random(seed)`; each question's arms are consecutive, in a seeded random order; every pair exactly once).

- [ ] **Step 1: Write failing tests**: `test_append_load_round_trip`; `test_torn_last_line_is_ignored`; `test_results_with_isolation_problems_do_not_count_as_completed_and_are_retried`; `test_attempts_counts_every_try`; `test_concurrent_appends_do_not_interleave` (threads); `test_schedule_is_deterministic_grouped_and_complete`; `test_different_seeds_give_different_orders`.
- [ ] **Step 2: Run** `uv run pytest benchmarks/tests/test_store.py benchmarks/tests/test_schedule.py -q` -> FAIL.
- [ ] **Step 3: Implement** (`fcntl` lock is fine on macOS/Linux).
- [ ] **Step 4: Run** -> PASS; gate.
- [ ] **Step 5: Commit** `feat(bench): append-only result store and seeded schedule`.

### Task 9: Orchestrator

**Files:**
- Create: `benchmarks/vmme/orchestrate.py`
- Test: `benchmarks/tests/test_orchestrate.py`

**Interfaces:**
- Consumes: `ResultStore`, `make_schedule` output, `Prepared`, `RunConfig`, `RunResult`, `run_one`.
- Produces: `RunSummary(done: int, skipped: int, failed: int, paused_seconds: float, stopped_reason: str)` (`stopped_reason` in `finished|wall_clock|interrupted`); `run_all(schedule: Sequence[tuple[Question, Arm]], prepared: Mapping[str, Prepared], cfg: RunConfig, store: ResultStore, *, workers: int, wall_clock_s: float, max_attempts: int = 3, progress_path: Path | None = None, run_fn: Callable[..., RunResult] = run_one, sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> RunSummary`. Behavior: skips pairs already `completed()`; dispatches question-major across a thread pool so a question's arms finish together; a result carrying `limit_reset` pauses all workers until that time (paused time counted separately, the pair is retried); infrastructure errors and isolation problems are retried up to `max_attempts` with backoff; never starts a new run after `wall_clock_s` of wall clock but waits for in-flight runs (bounded grace); `KeyboardInterrupt` stops new work and flushes; writes `progress.json` after every result.

- [ ] **Step 1: Write failing tests** with a fake `run_fn` and a fake clock/sleep: `test_completed_pairs_are_skipped`; `test_limit_pauses_all_workers_then_resumes_and_retries`; `test_isolation_failures_are_retried_then_given_up_after_max_attempts`; `test_no_new_runs_start_after_the_wall_clock`; `test_stopping_midway_leaves_complete_arm_sets_for_a_prefix_of_questions`; `test_no_pair_is_run_twice_under_concurrency`; `test_progress_file_reflects_counts`; `test_keyboard_interrupt_flushes_and_reports_interrupted`.
- [ ] **Step 2: Run** `uv run pytest benchmarks/tests/test_orchestrate.py -q` -> FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** -> PASS; gate.
- [ ] **Step 5: Commit** `feat(bench): resumable orchestrator with limit pauses and wall clock`.

### Task 10: Statistics

**Files:**
- Create: `benchmarks/vmme/stats.py`
- Test: `benchmarks/tests/test_stats.py`

**Interfaces:**
- Consumes: `RunResult`, `Question`, `Arm`.
- Produces: `wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]`; `Accuracy(k: int, n: int, p: float, lo: float, hi: float, invalid: int)`; `accuracy(results: Sequence[RunResult], arm: Arm, question_ids: Collection[str] | None = None) -> Accuracy` (counts only results with no isolation problems or errors; the last valid attempt per question); `mcnemar_exact(b: int, c: int) -> float` (two-sided exact binomial); `Paired(n: int, a_only: int, b_only: int, both: int, neither: int, diff: float, diff_lo: float, diff_hi: float, p_mcnemar: float)`; `paired(results: Sequence[RunResult], a: Arm, b: Arm, seed: int = 0, resamples: int = 10_000) -> Paired` (over questions answered validly by both arms; `diff = acc_a - acc_b`; seeded paired bootstrap interval); `BreakdownRow(group: str, n: int, p: float, lo: float, hi: float, too_few: bool)`; `breakdown(results, questions: Mapping[str, Question], arm: Arm, key: Callable[[Question], str], min_n: int = 10) -> list[BreakdownRow]`.

- [ ] **Step 1: Write failing tests**: `test_wilson_matches_known_values` (50/100 -> about (0.404, 0.596); 0/10 lower bound 0, upper about 0.278; 10/10 upper bound 1); `test_mcnemar_exact_known_values` (0,0 -> 1.0; 5,0 -> 0.0625; 3,3 -> 1.0); `test_paired_counts_and_sign`; `test_paired_uses_only_questions_both_arms_answered`; `test_bootstrap_is_deterministic_for_a_seed_and_brackets_the_diff`; `test_invalid_answers_count_as_wrong_and_are_reported`; `test_results_with_isolation_problems_are_excluded`; `test_breakdown_flags_small_groups`.
- [ ] **Step 2: Run** `uv run pytest benchmarks/tests/test_stats.py -q` -> FAIL.
- [ ] **Step 3: Implement** (numpy is available).
- [ ] **Step 4: Run** -> PASS; gate.
- [ ] **Step 5: Commit** `feat(bench): statistics with intervals and paired tests`.

### Task 11: Published-results registry, claims, and report

**Files:**
- Create: `benchmarks/vmme/published.py`, `benchmarks/vmme/claims.py`, `benchmarks/vmme/report.py`, `benchmarks/data/published_videomme.json` (initially `[]`)
- Test: `benchmarks/tests/test_published.py`, `benchmarks/tests/test_claims.py`, `benchmarks/tests/test_report.py`

**Interfaces:**
- Consumes: `Accuracy`, `Paired`, `BreakdownRow`, `Split`, `Selection`, `RunSummary`, `Prepared`.
- Produces: `class UnsourcedResult(ValueError)`; `PublishedResult(model: str, paper: str, venue: str, year: int, split: str, setting: str, accuracy: float, source_url: str, quote: str, retrieved_on: str, notes: str = "")` (frozen; `split` in `overall|short|medium|long`; `setting` in `no_subtitles|subtitles`; `accuracy` in 0-100); `load_published(path: Path) -> list[PublishedResult]` (raises `UnsourcedResult` unless `source_url` starts with `https://`, `quote` is non-empty and contains the accuracy as written (for example `64.3`), and `retrieved_on` is an ISO date); `Claim(text: str, verdict: Literal["clearly better", "better", "not distinguishable", "worse"])`; `evaluate_claims(acc: Mapping[Arm, Accuracy], paired_vs: Mapping[Arm, Paired], published: Sequence[PublishedResult]) -> list[Claim]` (versus another arm: "better" only if the paired 95% interval excludes zero in `video_lens`'s favour, "worse" if it excludes zero against, else "not distinguishable"; versus a published number: "clearly better" if the lower end of `video_lens`'s interval exceeds it, "better" if only the point estimate does, "worse" if the upper end is below it, else "not distinguishable"); `build_report(*, results, questions, split, selection, summary, prepared, published, protocol: Mapping[str, str], partial: bool) -> str` (sections: headline, protocol and reproducibility, selection and exclusions, all arms with intervals and invalid rates, paired comparisons, breakdowns by task type and domain, cost and time, interruptions, published comparison with the caveat paragraph, generated claims, limitations; a `PARTIAL` banner when `partial`; every arm and every claim verdict is printed even when losing).

- [ ] **Step 1: Write failing tests**: `test_published_rejects_missing_https_quote_or_date`; `test_published_rejects_a_quote_that_does_not_contain_the_number`; `test_valid_published_entry_loads`; `test_claim_verdicts_for_every_interval_position` (table covering above, straddling, below, for arms and published); `test_report_lists_every_arm_even_the_losers`; `test_report_contains_the_setup_difference_caveat_and_exclusions`; `test_partial_run_is_bannered`; `test_report_is_deterministic_for_fixed_input`; `test_report_refuses_unvalidated_published_rows`.
- [ ] **Step 2: Run** `uv run pytest benchmarks/tests/test_published.py benchmarks/tests/test_claims.py benchmarks/tests/test_report.py -q` -> FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** -> PASS; gate.
- [ ] **Step 5: Commit** `feat(bench): sourced published results, claims, and report`.

### Task 12: CLI, freeze guard, pilot command, docs

**Files:**
- Create: `benchmarks/vmme/cli.py`, `benchmarks/vmme/__main__.py`, `benchmarks/README.md`
- Test: `benchmarks/tests/test_cli.py`

**Interfaces:**
- Consumes: everything above.
- Produces: `main(argv: Sequence[str] | None = None) -> int`; subcommands: `select` (metadata, durations, selection, split; writes `benchmarks/results/stage1/selection.json` and `split.json`), `fetch`, `prepare`, `pilot --questions N` (dev split only), `freeze` (writes `freeze.json` with the git commit (clean tree required), split checksum, prompt hash, model id, `claude --version`, seeds), `run --hours H --workers N` (test split; **refuses** unless `freeze.json` exists and matches the current commit, a clean tree, the split checksum, and the prompt hash), `report` (writes `benchmarks/results/stage1/report.md` and `results.csv`; labelled `PARTIAL` when the run did not finish).

- [ ] **Step 1: Write failing tests** (fake `claude`, tiny fixtures): `test_run_refuses_without_a_freeze_record`; `test_run_refuses_a_dirty_git_tree_or_a_changed_prompt_or_split`; `test_pilot_refuses_the_test_split`; `test_freeze_records_commit_split_prompt_and_model`; `test_report_command_marks_partial_runs`; `test_select_then_split_end_to_end_with_fake_metadata`.
- [ ] **Step 2: Run** `uv run pytest benchmarks/tests/test_cli.py -q` -> FAIL.
- [ ] **Step 3: Implement**; `benchmarks/README.md` explains the stages, the honesty rules, how to read the report, and how to resume an interrupted run.
- [ ] **Step 4: Run** the whole benchmark suite and the gate -> PASS.
- [ ] **Step 5: Commit** `feat(bench): CLI, freeze guard, pilot, docs`.

---

## Run book (operational steps after Task 12; the executor does these with the user)

These are not code tasks. Each result is written to `benchmarks/results/stage1/` and committed.

1. **Select and split:** `select` (reads Video-MME, probes durations, picks ~5-minute medium videos, writes `selection.json` and the frozen `split.json`); report how many videos and questions qualify.
2. **Fetch and prepare:** `fetch`, then `prepare` (records ingest time per video).
3. **Verify the real CLI:** run one real `claude -p` per arm on one dev question; inspect each init event; fix `build_command` flag spellings and the isolation expectations in Task 7 if the CLI differs; capture the real usage-limit message (if encountered) as a test fixture.
4. **Pilot:** `pilot --questions 10`; record seconds, tokens, and worker count; choose the sample size.
5. **Tune (optional, dev only):** change `video-lens` only if the dev results show a fixable weakness; re-run the gate.
6. **Gather published numbers:** read the Video-MME paper and the A* papers' own tables; add each number to `published_videomme.json` with URL, verbatim quote, and date; `load_published` must pass.
7. **Freeze:** `freeze`. Show the user the freeze record.
8. **Test run:** on the user's go-ahead, `run --hours 5 --workers N`.
9. **Report:** `report`; present the headline, the claims verdicts, losses, exclusions, and limitations exactly as generated.
