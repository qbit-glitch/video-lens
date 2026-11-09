# v3: does the retrieval layer help? (MMVU and MVBench, Haiku 5.5)

Protocol: same frozen selection and split as v2 (MMVU 75 test questions, MVBench 108), agent
`claude-haiku-5-5` through Claude Code on a subscription, tmux, isolation canary before every run.
Each run is frozen separately (`benchmarks/results/<dataset>-v3-<ev|w><n>/freeze.json`).
`ev` = prompt points at `video_evidence` (3 runs per dataset); `w` = original `video_watch`
prompt on the new build (2 runs per dataset); `v2` = the earlier build, one run. Control arms
(uniform, uniform_speech, blind) were re-run inside every run, so they give 6 repeats each.
Index layers (embed + OCR) were pre-built in each prepared video's cache; captions were off.

Caveats: `mvbench-v3-w2` was finished after a `/login` switched the account (the first account hit its
5-hour window); the model, CLI version and prompts are unchanged. Short clips (22 s on average
for MMVU) are not the long-video case the papers report gains on. Invalid answers count as wrong
(MVBench evidence runs: 11, 11, 23 of 432 pairs invalid; watch runs: 13, 15).

## MMVU

## Accuracy by condition

| condition | arm | repeats | per repeat (%) | mean ± sd (%) | questions |
|---|---|---|---|---|---|
| old engine, watch prompt (v2) | video_lens | 1 | 82.7 | 82.7 ± 0.0 | 75 |
| new engine, watch prompt | video_lens | 2 | 81.3 / 81.3 | 81.3 ± 0.0 | 75 |
| new engine, evidence prompt | video_lens | 3 | 84.0 / 82.7 / 80.0 | 82.2 ± 2.0 | 75 |
| uniform (all runs) | uniform | 6 | 84.0 / 84.0 / 85.3 / 80.0 / 84.0 / 80.0 | 82.9 ± 2.3 | 75 |
| uniform_speech (all runs) | uniform_speech | 6 | 80.0 / 80.0 / 78.7 / 77.3 / 80.0 / 84.0 | 80.0 ± 2.2 | 75 |
| blind (all runs) | blind | 6 | 62.7 / 62.7 / 64.0 / 61.3 / 57.3 / 61.3 | 61.6 ± 2.3 | 75 |

## Paired differences

Per-question mean correctness across repeats, resampled over videos (10,000 resamples). A verdict of 'better' or 'worse' needs the interval to exclude zero.

| comparison | difference (points) | 95% interval | verdict |
|---|---|---|---|
| new engine, evidence prompt vs new engine, watch prompt | +0.9 | [-4.4, +6.9] | not distinguishable |
| new engine, evidence prompt vs old engine, watch prompt (v2) | -0.4 | [-5.3, +4.9] | not distinguishable |
| new engine, watch prompt vs old engine, watch prompt (v2) | -1.3 | [-5.3, +2.7] | not distinguishable |
| new engine, evidence prompt vs uniform (all runs) | -0.7 | [-6.2, +4.7] | not distinguishable |
| new engine, evidence prompt vs uniform_speech (all runs) | +2.2 | [-3.8, +8.0] | not distinguishable |
| new engine, watch prompt vs uniform (all runs) | -1.6 | [-7.6, +4.0] | not distinguishable |
| old engine, watch prompt (v2) vs uniform (all runs) | -0.2 | [-6.7, +5.8] | not distinguishable |
| new engine, evidence prompt vs blind (all runs) | +20.7 | [+10.0, +31.6] | better |

## Tool use and cost

| condition | tool calls | tokens | seconds | tools used (share of runs) |
|---|---|---|---|---|
| old engine, watch prompt (v2) | 1.3 | 15,180 | 6 | n/a |
| new engine, watch prompt | 1.3 | 19,514 | 7 | video_watch 100%, video_segment 15%, video_evidence 9%, video_frames 6% |
| new engine, evidence prompt | 1.6 | 23,037 | 9 | video_watch 100%, video_evidence 48%, video_segment 5%, video_frames 1% |
| uniform (all runs) | 12.1 | 13,198 | 10 |  |
| uniform_speech (all runs) | 11.8 | 13,188 | 9 |  |
| blind (all runs) | 0.0 | 1,046 | 4 | n/a |

## MVBench

## Accuracy by condition

| condition | arm | repeats | per repeat (%) | mean ± sd (%) | questions |
|---|---|---|---|---|---|
| old engine, watch prompt (v2) | video_lens | 1 | 73.1 | 73.1 ± 0.0 | 108 |
| new engine, watch prompt | video_lens | 2 | 75.0 / 75.0 | 75.0 ± 0.0 | 108 |
| new engine, evidence prompt | video_lens | 3 | 75.0 / 72.2 / 68.5 | 71.9 ± 3.3 | 108 |
| uniform (all runs) | uniform | 6 | 69.4 / 68.5 / 71.3 / 66.7 / 71.3 / 69.4 | 69.4 ± 1.8 | 108 |
| uniform_speech (all runs) | uniform_speech | 6 | 62.0 / 75.9 / 73.1 / 73.1 / 74.1 / 71.3 | 71.6 ± 4.9 | 108 |
| blind (all runs) | blind | 6 | 24.1 / 25.0 / 25.9 / 24.1 / 22.2 / 21.3 | 23.8 ± 1.7 | 108 |

## Paired differences

Per-question mean correctness across repeats, resampled over videos (10,000 resamples). A verdict of 'better' or 'worse' needs the interval to exclude zero.

| comparison | difference (points) | 95% interval | verdict |
|---|---|---|---|
| new engine, evidence prompt vs new engine, watch prompt | -3.1 | [-8.3, +2.0] | not distinguishable |
| new engine, evidence prompt vs old engine, watch prompt (v2) | -1.2 | [-7.7, +5.2] | not distinguishable |
| new engine, watch prompt vs old engine, watch prompt (v2) | +1.9 | [-4.6, +7.9] | not distinguishable |
| new engine, evidence prompt vs uniform (all runs) | +2.5 | [-2.5, +7.4] | not distinguishable |
| new engine, evidence prompt vs uniform_speech (all runs) | +0.3 | [-5.1, +5.6] | not distinguishable |
| new engine, watch prompt vs uniform (all runs) | +5.6 | [-0.2, +11.3] | not distinguishable |
| old engine, watch prompt (v2) vs uniform (all runs) | +3.7 | [-2.6, +9.9] | not distinguishable |
| new engine, evidence prompt vs blind (all runs) | +48.1 | [+39.7, +56.5] | better |

## Tool use and cost

| condition | tool calls | tokens | seconds | tools used (share of runs) |
|---|---|---|---|---|
| old engine, watch prompt (v2) | 2.1 | 24,167 | 8 | n/a |
| new engine, watch prompt | 2.2 | 29,925 | 10 | video_watch 100%, video_segment 62%, video_frames 31%, video_evidence 12% |
| new engine, evidence prompt | 2.5 | 33,924 | 11 | video_watch 100%, video_evidence 86%, video_segment 41%, video_frames 16%, video_find 0%, video_search 0% |
| uniform (all runs) | 8.4 | 11,477 | 9 |  |
| uniform_speech (all runs) | 9.4 | 12,062 | 9 |  |
| blind (all runs) | 0.0 | 988 | 4 | n/a |

## Reading

- Nothing here shows video-lens beating plain uniform frames, and nothing shows the new
  `video_evidence` prompt beating the old `video_watch` prompt: every such interval spans zero.
- video-lens beats the blind arm by a wide margin in both datasets, as before.
- The evidence prompt does change behaviour (video_evidence used in 48% of MMVU and 86% of
  MVBench video_lens runs) and costs more tokens (+18% / +13% over the watch prompt).
- Run-to-run spread of identical arms is 2-5 points (uniform_speech on MVBench: 62.0 to 75.9),
  so differences under about 5 points cannot be resolved at this size.
- Not measured: long videos (Video-MME long, LVBench), which is where query-aware search is
  expected to matter. That needs the long split and more disk space than is free.
