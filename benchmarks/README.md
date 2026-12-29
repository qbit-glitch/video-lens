# video-lens benchmark: Video-MME, stage 1 (videos of about 5 minutes)

Measures how well Claude, driven through Claude Code **on a subscription only (no API key)**,
answers Video-MME multiple-choice questions about real videos in four ways, with the same model,
prompt and questions:

| arm | what Claude gets |
|---|---|
| `blind` | the question only (how much is answerable without the video) |
| `uniform` | K evenly spaced frames |
| `uniform_speech` | the same frames plus the speech transcript |
| `video_lens` | the `video-lens` MCP server, used as a person would |

K equals the number of frames `video-lens` kept for that video (at least 8), so the comparison
isolates how frames are chosen and how the tools are used, not how many frames there are.

Design: `docs/superpowers/specs/2026-11-08-video-mme-benchmark-design.md`.
Plan: `docs/superpowers/plans/2026-11-08-video-mme-benchmark.md`.

## Honesty rules (enforced by code)

- The dev/test split is checksummed when it is made. Tune on **dev** only.
- `freeze` records the git commit, split checksum, prompt hash, system prompt hash, model and
  CLI version. `run` **refuses** to start unless all of them still match and nothing outside
  `benchmarks/results/` has changed since.
- Every run is isolated: empty working directory, only its arm's tools, no hooks, skills,
  plugins or foreign MCP servers, no `ANTHROPIC_*` variables. The init event of each run is
  checked (including `apiKeySource == "none"`, i.e. the subscription); a run that differs is
  rejected and re-run.
- Answers are extracted by code, strictly: hedged, negated or multi-option replies are invalid
  and count as wrong. No model grades anything.
- Published numbers are accepted only with an https source, a verbatim quote containing the
  number, and a retrieval date. `data/published_videomme.json` starts **empty**; fill it by
  reading the papers, never from memory.
- Verdicts ("better", "worse", ...) are computed from confidence intervals that resample whole
  videos, and every arm and every verdict is printed, including losses.

## Procedure

Run from the `video-lens/` folder (`uv sync --group bench` once). All commands accept
`--model`, `--workers`, `--results-dir`, `--work-dir`.

```bash
uv run python -m benchmarks.vmme select            # pick ~5-min videos, freeze the split
git add benchmarks/results && git commit -m "bench: selection and split"
uv run python -m benchmarks.vmme fetch             # videos from the official zips (range reads)
uv run python -m benchmarks.vmme prepare           # video-lens ingest + control-arm inputs
uv run python -m benchmarks.vmme pilot --questions 10   # dev split only: speed, tokens, limits
# 1. read every INVALID pilot reply per arm; fix scoring.extract_letter on DEV replies only
# 2. tune video-lens on DEV only if the pilot shows a fixable weakness, then RE-RUN `prepare`
#    (the freeze pins a manifest of the prepared data, so stale preparation is refused)
# 3. add sourced rows (with quote + locator) to benchmarks/data/published_videomme.json
git commit -am "bench: ready"
uv run python -m benchmarks.vmme freeze --hours 5  # clean tree; pins code, split, prompt, model,
                                                   # selection, registry, prepared data, settings
git add benchmarks/results/stage1/freeze.json && git commit -m "bench: freeze"
uv run python -m benchmarks.vmme run --workers 4   # the test run; budget = the frozen hours,
                                                   # shared across ALL invocations
uv run python -m benchmarks.vmme report            # report.md + results.csv
```

Start the test run **right after your 5-hour usage window resets** (the pilot prints the reset
time). The run pauses itself when a limit is hit or the window is nearly used, and can be
interrupted and re-run: finished (question, arm) pairs are skipped, and stopping always leaves
whole questions, so earlier questions have all four arms.

Every `run` invocation is appended to `run_history.jsonl` and shown in the report, so stopping
and resuming cannot hide. Timeouts and errors by the method count as wrong answers (after one
retry); crashes, rate-limit pauses and isolation failures are retried and excluded.

## Known open items before a real run

- `extract_letter` (scoring.py) still misses some phrasings and accepts a few wrong ones; calibrate
  it on dev pilot replies before freezing (see the build ledger).
- The pilot must show how many frames the frame arms actually open (K can be 100+).
- Two simultaneous `run` processes are not locked against each other.

## Reading the report

`report.md` opens with the headline and the best arm. Then: protocol, exclusions, accuracy per
arm with intervals and invalid-answer rates, paired comparisons, breakdowns by task type and
domain, cost and time, run history, the published comparison with its caveat, the generated
claims, and the limitations. A `PARTIAL` banner means the run did not finish.

Large files (videos, frames, caches) live in `benchmarks/work/` (git-ignored). Committed:
`selection.json`, `split.json`, `freeze.json`, `results.jsonl`, `report.md`, `results.csv`.

## Datasets and citations

The questions, answer options and answers under `benchmarks/results/*/selection.json` are
copied from the benchmarks below, and the videos are fetched from their original hosts at run
time. They are **not** covered by this repository's MIT license: they remain the work of the
original authors and keep the original terms. If you use these results, cite the original papers.

| Dataset | Source | Terms stated by the authors |
|---|---|---|
| Video-MME | [MME-Benchmarks/Video-MME](https://github.com/MME-Benchmarks/Video-MME), data via `lmms-eval/Video-MME` | Academic research only; commercial use in any form is prohibited; video copyright belongs to the video owners. |
| MVBench | [OpenGVLab/MVBench](https://huggingface.co/datasets/OpenGVLab/MVBench) | Dataset card: MIT; video copyright belongs to the original creators or platforms, academic research use only. |
| MMVU | [yale-nlp/MMVU](https://huggingface.co/datasets/yale-nlp/MMVU) (validation split) | The dataset card states no license; check it before reuse. |

```bibtex
@inproceedings{fu2025video,
  title={Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-modal LLMs in Video Analysis},
  author={Fu, Chaoyou and Dai, Yuhan and Luo, Yongdong and Li, Lei and Ren, Shuhuai and Zhang, Renrui and Wang, Zihan and Zhou, Chenyu and Shen, Yunhang and Zhang, Mengdan and others},
  booktitle={CVPR},
  year={2025}
}

@inproceedings{li2024mvbench,
  title={MVBench: A Comprehensive Multi-modal Video Understanding Benchmark},
  author={Li, Kunchang and Wang, Yali and He, Yinan and Li, Yizhuo and Wang, Yi and Liu, Yi and Wang, Zun and Xu, Jilan and Chen, Guo and Luo, Ping and others},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={22195--22206},
  year={2024}
}

@misc{zhao2025mmvu,
  title={MMVU: Measuring Expert-Level Multi-Discipline Video Understanding},
  author={Yilun Zhao and Lujing Xie and Haowei Zhang and Guo Gan and Yitao Long and Zhiyuan Hu and Tongyan Hu and Weiyuan Chen and Chuhan Li and Junyang Song and Zhijian Xu and Chengye Wang and Weifeng Pan and Ziyao Shangguan and Xiangru Tang and Zhenwen Liang and Yixin Liu and Chen Zhao and Arman Cohan},
  year={2025},
  eprint={2501.12380},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2501.12380}
}
```
