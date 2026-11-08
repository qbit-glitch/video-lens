# video-lens on Video-MME: stage 1 (videos of about 5 minutes)

> **PARTIAL RESULTS.** Not every selected question was answered by every arm (the run did not finish, or some selected videos were not prepared); numbers cover only what was answered.

## Headline

video_lens answered 5 of 5 questions correctly: **100.0%** (95% interval 100.0 to 100.0).
Best arm by accuracy: **uniform** (100.0%).
Verdicts: 3 not distinguishable.

## Protocol and reproducibility

| item | value |
|---|---|
| claude_version | 2.1.319 (Claude Code) |
| created_at | 2026-11-08T13:00:08+00:00 |
| effort |  |
| git_commit | dce9792b017a9f073444f7e2ed4ca0dc1df03fad |
| max_hours | 0.16667 |
| model | claude-haiku-5-5 |
| platform | macOS-26.6.2-arm64-arm-64bit |
| prepared_sha256 | 6dd78b0d7df1aa5c724c8eab32d98b7cf67afd25f169bb8837813769b835a40d |
| prompt_hash | 1fe315329aae2aedbbd9596965ff7f8146b6187a679cec3e14670bd6c13f2df1 |
| published_sha256 | 37517e5f3dc66819f61f5a7bb8ace1921282415f10551d2defa5c3eb0985b570 |
| python | 3.12.11 |
| questions | 27 |
| schedule_seed | 20261108 |
| selection_range_s | (270.0, 330.0) |
| selection_sha256 | a21bb93648aa786e6d195339910e943b6e2e0a7143c630530f95bc28ea8dede9 |
| split_checksum | cd0dfa1682b7ff9c8cb6fa46fb13e14e69cad37c5cc96da37c4098e4241229b3 |
| system_prompt_sha256 | f81ea18c780034e146416f16550d0aa62b1176cdb997a42536485f87200daee9 |
| timeout_s | 900 |
| videos (test) | 9 |
| whisper_model | small |

## Selection and exclusions

- Videos: 3 dev, 9 test (split seed 20261108).
- Selection criteria: {'class': 'medium', 'dataset': 'lmms-eval/Video-MME', 'max_videos': 12, 'range': [270.0, 330.0]}
- Excluded by the selection (888), by reason: duration unknown: 221, not sampled (max-videos): 7, outside range: 60, wrong class: 600. The full list is in `selection.json`.
- Dropped because they could not be probed or fetched, named here: 307, 312, 313, 315, 327, 340, 342, 343, 346, 355, 357, 359, 360, 365, 368, 369, 371, 374, 375, 377, 378, 379, 380, 382, 383, 384, 387, 388, 390, 391, 396, 397, 398, 399, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 414, 415, 416, 417, 418, 419, 420, 421, 424, 425, 426, 428, 429, 430, 431, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477, 478, 479, 480, 481, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492, 493, 494, 495, 496, 497, 498, 499, 500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515, 516, 517, 518, 519, 520, 521, 522, 523, 524, 525, 526, 527, 528, 529, 530, 531, 532, 533, 534, 535, 536, 537, 538, 539, 540, 541, 542, 543, 544, 545, 546, 547, 548, 549, 550, 551, 552, 553, 554, 555, 556, 557, 558, 559, 560, 561, 562, 563, 564, 565, 566, 567, 568, 569, 570, 571, 572, 573, 574, 575, 576, 577, 578, 579, 580, 581, 582, 583, 584, 585, 586, 587, 588, 589, 590, 591, 592, 593, 594, 595, 596, 597, 598, 599, 600
- Selected but not prepared (unavailable or undecodable) (0): none

## Results by arm

| arm | n | correct | accuracy % | 95% interval (videos resampled) | invalid answers | method failures | tool calls | seconds | tokens |
|---|---|---|---|---|---|---|---|---|---|
| blind | 5 | 3 | 60.0 | 25.0 to 100.0 (Wilson 23.1 to 88.2) | 0 (0.0%) | 0 | 0.0 | 4 | 1,057 |
| uniform | 5 | 5 | 100.0 | 100.0 to 100.0 (Wilson 56.6 to 100.0) | 0 (0.0%) | 0 | 15.6 | 9 | 29,614 |
| uniform_speech | 5 | 5 | 100.0 | 100.0 to 100.0 (Wilson 56.6 to 100.0) | 0 (0.0%) | 0 | 8.4 | 7 | 25,210 |
| video_lens | 5 | 5 | 100.0 | 100.0 to 100.0 (Wilson 56.6 to 100.0) | 0 (0.0%) | 0 | 3.8 | 8 | 32,151 |

Accuracy is computed over the 5 questions that every arm answered. A timeout or error by the method counts as a wrong answer (a method failure); 4 question(s) were left out because an arm had an infrastructure failure or has not been run yet.

## Paired comparisons

- video_lens vs blind: +40.0 points (95% CI +0.0 to +75.0; 5 paired questions; video_lens only 2, blind only 0; McNemar p=0.500) → **not distinguishable**
- video_lens vs uniform: +0.0 points (95% CI +0.0 to +0.0; 5 paired questions; video_lens only 0, uniform only 0; McNemar p=1.000) → **not distinguishable**
- video_lens vs uniform_speech: +0.0 points (95% CI +0.0 to +0.0; 7 paired questions; video_lens only 0, uniform_speech only 0; McNemar p=1.000) → **not distinguishable**

## Breakdowns

### By task type

| group | blind | uniform | uniform_speech | video_lens |
|---|---|---|---|---|
| Action Reasoning | 100.0% (n=1, too few) | 100.0% (n=1, too few) | 100.0% (n=2, too few) | 100.0% (n=2, too few) |
| Attribute Perception | - | - | 0.0% (n=1, too few) | 0.0% (n=1, too few) |
| Information Synopsis | 0.0% (n=1, too few) | 100.0% (n=1, too few) | 100.0% (n=1, too few) | 100.0% (n=1, too few) |
| OCR Problems | 0.0% (n=1, too few) | 100.0% (n=2, too few) | 100.0% (n=2, too few) | 100.0% (n=1, too few) |
| Object Reasoning | 100.0% (n=1, too few) | 100.0% (n=1, too few) | 100.0% (n=1, too few) | 100.0% (n=1, too few) |
| Object Recognition | 100.0% (n=1, too few) | 100.0% (n=1, too few) | 100.0% (n=1, too few) | 100.0% (n=1, too few) |
| Temporal Reasoning | - | - | 100.0% (n=1, too few) | - |

### By domain

| group | blind | uniform | uniform_speech | video_lens |
|---|---|---|---|---|
| Artistic Performance | 0.0% (n=1, too few) | 100.0% (n=1, too few) | 100.0% (n=1, too few) | 100.0% (n=1, too few) |
| Film & Television | 100.0% (n=1, too few) | 100.0% (n=1, too few) | 100.0% (n=2, too few) | 100.0% (n=2, too few) |
| Knowledge | 66.7% (n=3, too few) | 100.0% (n=4, too few) | 83.3% (n=6, too few) | 75.0% (n=4, too few) |

## Cost and time

- video-lens ingest: mean 186 s per video over 12 videos (paid once, before questions).
- Frames offered to the frame arms (K) per video: min 21, median 42, max 150; the tool-call column shows how many files each arm actually opened.
- Token counts above are per question. Runs use the subscription, so nothing is billed per token; the list-price equivalent is recorded in the raw results.

## Run history

| started | stopped because | completed | gave up | method failures | paused s | elapsed s |
|---|---|---|---|---|---|---|
| 2026-11-08T13:10:38+00:00 | wall_clock | 27 | 0 | 0 | 7192 | 626 |

- Stopped because: **wall_clock**
- Completed 27, skipped (already done) 0, gave up on 0
- Time paused for usage limits: 7192 s

## Comparison with published results

These published numbers come from the full medium split (about 900 questions over 300 videos of 4 to 15 minutes), with each paper's own prompt, frame budget and model. This run used a sample of videos of about 5 minutes, one prompt, and a Claude model driven through Claude Code. It is a different setup, so a difference of a few points in either direction cannot be taken as evidence. Videos of about 5 minutes sit at the shorter end of the medium class and are probably easier than the class average, so a score here is weaker evidence than the same score on the full split. Each arm is compared only with the setting it matches: video_lens, which is given the speech, with the 'with subtitles' rows, and the frames-only arm with the 'without subtitles' rows.

No published results have been added to the registry yet, so no comparison with the literature is made.

## Claims

- **not distinguishable**: video_lens vs blind: +40.0 points (95% CI +0.0 to +75.0; 5 paired questions; video_lens only 2, blind only 0; McNemar p=0.500)
- **not distinguishable**: video_lens vs uniform: +0.0 points (95% CI +0.0 to +0.0; 5 paired questions; video_lens only 0, uniform only 0; McNemar p=1.000)
- **not distinguishable**: video_lens vs uniform_speech: +0.0 points (95% CI +0.0 to +0.0; 7 paired questions; video_lens only 0, uniform_speech only 0; McNemar p=1.000)

## Limitations

- The sample is small, so only large differences are detectable; the intervals say how large.
- The three questions about a video are correlated; claims use intervals that resample whole videos.
- All arms use the same Claude model and prompt; only the way the video is given differs. Other models would behave differently.
- Video-MME is public and may appear in a model's training data; the blind arm shows how much can be answered without the video.
- The frame arms are offered as many frames as video-lens kept for the same video; how many they actually viewed is shown as tool calls per question.
- A usage-limit pause, a crash or an isolation failure is retried and never counted as a wrong answer; a timeout or error by the method itself is scored as a wrong answer after one retry and is shown as a method failure.
- The video-lens arm works on a metadata-free copy of the video, without web access, so it cannot look the video up.
