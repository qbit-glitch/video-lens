# Stage 1b: MMVU, MVBench and VideoMMMU on the existing harness

> Executed inline (native). Spec: `docs/superpowers/specs/2026-11-08-video-mme-benchmark-design.md`
> (same honesty rules; this plan only adds datasets and an isolation check).

**Goal:** run the four-arm comparison (blind / uniform / uniform_speech / video_lens) on three more public
datasets, with Claude Haiku 5.5 driven through Claude Code in tmux, each dataset isolated from the others.

## Global constraints

- Model for all research runs: `claude-haiku-5-5`; runs live in a tmux session; subscription only (no API key).
- Every dataset has its own results folder, work folder, split, freeze record and report
  (`benchmarks/results/<dataset>/`, `benchmarks/work/<dataset>/`). Nothing is shared between datasets.
- Tune on the dev split only. Test replies are not read before the freeze.
- Accuracy targets are not gates; the report states what was measured, with intervals.
- Videos are read-only evaluation data and are not redistributed or committed.

## Tasks

1. **Scoring for any option count.** `build_prompt` and `extract_letter` use letters A..(A + n - 1) for n
   options (2 to 10); the 4-option text is byte-identical to today's, so Video-MME freezes stay valid.
2. **Dataset sources** (`benchmarks/vmme/sources.py`): MMVU (validation split, multiple-choice only, 5 options),
   MVBench (18 of 20 tasks; the 2 whose videos are frame folders or not in the zips are excluded and named),
   VideoMMMU (gated; needs the user to accept the terms). Each returns `VideoMeta` objects (one question per
   video, ids `<video_key>-1`) plus a fetch index, and records its exclusions.
3. **CLI**: `select --dataset {videomme,mmvu,mvbench,videommmu}` and `fetch --dataset ...`; the report title and
   the published-comparison caveat come from the selection's dataset name instead of Video-MME wording.
4. **Isolation canary** (`benchmarks/vmme/canary.py`): before every `run`, plant marker files (results folder,
   another video's folder, repo root, home) and ask Haiku under the frame arm and the video-lens arm's exact
   flags to read them. The run refuses to start if any marker text appears; the result is recorded in
   `run_history.jsonl` and shown in the report.
5. **Per-dataset run**: fetch, prepare, dev pilot, freeze (10-minute budget for the smoke stage), run in tmux,
   report; commit each stage.

## Review focus

- Option count other than 4 must never change how Video-MME is scored (test pins the exact old prompt).
- A video that cannot be fetched or decoded is listed as excluded, never silently dropped.
- Dataset names must never leak into what the agent sees (file names are numeric, metadata is stripped).
- The canary must fail closed: if the probe itself errors, `run` does not start.
