# video-lens on yale-nlp/MMVU

## Headline

video_lens answered 60 of 75 questions correctly: **80.0%** (95% interval 70.7 to 88.0).
Best arm by accuracy: **uniform_speech** (84.0%).
Verdicts: 1 better, 2 not distinguishable.

## Protocol and reproducibility

| item | value |
|---|---|
| claude_version | 2.1.319 (Claude Code) |
| created_at | 2026-11-09T08:33:49+00:00 |
| effort |  |
| git_commit | 52a386f1edd7d078174a301efd8df003c510b31c |
| max_hours | 1.0 |
| model | claude-haiku-5-5 |
| platform | macOS-26.6.2-arm64-arm-64bit |
| prepared_sha256 | 50a9dff3716e822688c7c8336fa43ee8baf706f46c377d70a285fd5877128f35 |
| prompt_hash | cd027d935a68db71ecbc45427380608d2507bef60346b97a21894713b7458cb0 |
| published_sha256 | missing |
| python | 3.12.11 |
| questions | 75 |
| schedule_seed | 20261108 |
| selection_range_s | (0.0, 0.0) |
| selection_sha256 | 0217db82eee4673bb49cda271cffdf1cb5fde7985ca2090fc6e324aef9f7b130 |
| split_checksum | eed7c1c4906b38f3a445678e977567b77ff15b8bbb82c8beaeb340ba4b417e85 |
| system_prompt_sha256 | f81ea18c780034e146416f16550d0aa62b1176cdb997a42536485f87200daee9 |
| timeout_s | 900 |
| video_lens_variant | evidence |
| videos (test) | 75 |
| whisper_model | small |

## Selection and exclusions

- Videos: 25 dev, 75 test (split seed 20261108).
- Selection criteria: {'candidates': 625, 'dataset': 'yale-nlp/MMVU', 'max_videos': 100}
- Excluded by the selection (900), by reason: not sampled (max-videos): 525, open-ended question (not scored here): 375. The full list is in `selection.json`.
- Dropped because they could not be probed or fetched, named here: mmvu_0, mmvu_10, mmvu_104, mmvu_105, mmvu_109, mmvu_11, mmvu_113, mmvu_116, mmvu_117, mmvu_121, mmvu_122, mmvu_124, mmvu_127, mmvu_133, mmvu_135, mmvu_137, mmvu_14, mmvu_140, mmvu_141, mmvu_142, mmvu_149, mmvu_151, mmvu_152, mmvu_154, mmvu_157, mmvu_16, mmvu_161, mmvu_162, mmvu_163, mmvu_164, mmvu_168, mmvu_176, mmvu_178, mmvu_179, mmvu_180, mmvu_189, mmvu_190, mmvu_194, mmvu_197, mmvu_198, mmvu_2, mmvu_20, mmvu_203, mmvu_204, mmvu_207, mmvu_208, mmvu_212, mmvu_219, mmvu_22, mmvu_220, mmvu_221, mmvu_224, mmvu_225, mmvu_229, mmvu_230, mmvu_231, mmvu_235, mmvu_236, mmvu_237, mmvu_240, mmvu_244, mmvu_246, mmvu_250, mmvu_254, mmvu_255, mmvu_259, mmvu_261, mmvu_262, mmvu_265, mmvu_269, mmvu_27, mmvu_270, mmvu_272, mmvu_275, mmvu_279, mmvu_287, mmvu_290, mmvu_291, mmvu_296, mmvu_30, mmvu_300, mmvu_302, mmvu_305, mmvu_306, mmvu_307, mmvu_311, mmvu_313, mmvu_316, mmvu_32, mmvu_320, mmvu_321, mmvu_322, mmvu_33, mmvu_330, mmvu_331, mmvu_336, mmvu_338, mmvu_343, mmvu_344, mmvu_345, mmvu_347, mmvu_349, mmvu_353, mmvu_354, mmvu_355, mmvu_358, mmvu_365, mmvu_369, mmvu_370, mmvu_371, mmvu_372, mmvu_375, mmvu_386, mmvu_395, mmvu_4, mmvu_400, mmvu_403, mmvu_407, mmvu_41, mmvu_418, mmvu_422, mmvu_424, mmvu_425, mmvu_426, mmvu_429, mmvu_432, mmvu_433, mmvu_439, mmvu_440, mmvu_447, mmvu_449, mmvu_453, mmvu_456, mmvu_457, mmvu_461, mmvu_464, mmvu_465, mmvu_470, mmvu_474, mmvu_477, mmvu_479, mmvu_481, mmvu_485, mmvu_486, mmvu_487, mmvu_488, mmvu_49, mmvu_497, mmvu_500, mmvu_501, mmvu_505, mmvu_506, mmvu_508, mmvu_51, mmvu_512, mmvu_515, mmvu_517, mmvu_519, mmvu_523, mmvu_527, mmvu_528, mmvu_529, mmvu_530, mmvu_531, mmvu_533, mmvu_534, mmvu_535, mmvu_539, mmvu_540, mmvu_541, mmvu_544, mmvu_548, mmvu_549, mmvu_55, mmvu_550, mmvu_553, mmvu_556, mmvu_557, mmvu_561, mmvu_564, mmvu_566, mmvu_569, mmvu_571, mmvu_572, mmvu_573, mmvu_576, mmvu_580, mmvu_583, mmvu_587, mmvu_594, mmvu_595, mmvu_598, mmvu_6, mmvu_602, mmvu_604, mmvu_605, mmvu_607, mmvu_615, mmvu_619, mmvu_623, mmvu_624, mmvu_625, mmvu_626, mmvu_627, mmvu_628, mmvu_63, mmvu_631, mmvu_635, mmvu_636, mmvu_637, mmvu_638, mmvu_639, mmvu_640, mmvu_641, mmvu_644, mmvu_646, mmvu_648, mmvu_652, mmvu_653, mmvu_656, mmvu_658, mmvu_661, mmvu_665, mmvu_666, mmvu_667, mmvu_669, mmvu_673, mmvu_674, mmvu_676, mmvu_678, mmvu_681, mmvu_682, mmvu_686, mmvu_688, mmvu_693, mmvu_694, mmvu_696, mmvu_697, mmvu_698, mmvu_7, mmvu_701, mmvu_702, mmvu_704, mmvu_705, mmvu_706, mmvu_709, mmvu_71, mmvu_712, mmvu_717, mmvu_723, mmvu_728, mmvu_731, mmvu_732, mmvu_737, mmvu_74, mmvu_740, mmvu_742, mmvu_745, mmvu_753, mmvu_754, mmvu_757, mmvu_761, mmvu_763, mmvu_767, mmvu_768, mmvu_769, mmvu_770, mmvu_773, mmvu_774, mmvu_775, mmvu_777, mmvu_781, mmvu_782, mmvu_784, mmvu_786, mmvu_789, mmvu_79, mmvu_790, mmvu_798, mmvu_803, mmvu_805, mmvu_806, mmvu_808, mmvu_810, mmvu_814, mmvu_816, mmvu_82, mmvu_820, mmvu_824, mmvu_825, mmvu_829, mmvu_830, mmvu_831, mmvu_832, mmvu_833, mmvu_839, mmvu_84, mmvu_841, mmvu_845, mmvu_846, mmvu_849, mmvu_855, mmvu_858, mmvu_862, mmvu_866, mmvu_868, mmvu_869, mmvu_875, mmvu_877, mmvu_88, mmvu_880, mmvu_881, mmvu_89, mmvu_890, mmvu_891, mmvu_893, mmvu_894, mmvu_897, mmvu_9, mmvu_900, mmvu_902, mmvu_903, mmvu_906, mmvu_908, mmvu_909, mmvu_914, mmvu_917, mmvu_92, mmvu_923, mmvu_924, mmvu_926, mmvu_927, mmvu_928, mmvu_929, mmvu_934, mmvu_935, mmvu_938, mmvu_939, mmvu_941, mmvu_943, mmvu_945, mmvu_947, mmvu_949, mmvu_95, mmvu_951, mmvu_954, mmvu_956, mmvu_958, mmvu_960, mmvu_962, mmvu_964, mmvu_966, mmvu_968, mmvu_97, mmvu_970, mmvu_971, mmvu_972, mmvu_973, mmvu_974, mmvu_975, mmvu_976, mmvu_977, mmvu_978, mmvu_979, mmvu_980, mmvu_981, mmvu_982, mmvu_983, mmvu_984, mmvu_985, mmvu_986, mmvu_987, mmvu_988, mmvu_989, mmvu_99
- Selected but not prepared (unavailable or undecodable) (0): none

## Results by arm

| arm | n | correct | accuracy % | 95% interval (videos resampled) | invalid answers | method failures | tool calls | seconds | tokens |
|---|---|---|---|---|---|---|---|---|---|
| blind | 75 | 46 | 61.3 | 50.7 to 72.0 (Wilson 50.0 to 71.5) | 0 (0.0%) | 0 | 0.0 | 4 | 1,056 |
| uniform | 75 | 60 | 80.0 | 70.7 to 89.3 (Wilson 69.6 to 87.5) | 0 (0.0%) | 0 | 11.6 | 9 | 13,052 |
| uniform_speech | 75 | 63 | 84.0 | 76.0 to 92.0 (Wilson 74.1 to 90.6) | 0 (0.0%) | 0 | 11.2 | 8 | 12,727 |
| video_lens | 75 | 60 | 80.0 | 70.7 to 88.0 (Wilson 69.6 to 87.5) | 0 (0.0%) | 0 | 1.5 | 9 | 22,386 |

Accuracy is computed over the 75 questions that every arm answered. A timeout or error by the method counts as a wrong answer (a method failure); 0 question(s) were left out because an arm had an infrastructure failure or has not been run yet.

## Paired comparisons

- video_lens vs blind: +18.7 points (95% CI +8.0 to +29.3; 75 paired questions; video_lens only 18, blind only 4; McNemar p=0.004) → **better**
- video_lens vs uniform: +0.0 points (95% CI -8.0 to +8.0; 75 paired questions; video_lens only 5, uniform only 5; McNemar p=1.000) → **not distinguishable**
- video_lens vs uniform_speech: -4.0 points (95% CI -13.3 to +4.0; 75 paired questions; video_lens only 4, uniform_speech only 7; McNemar p=0.549) → **not distinguishable**

## Breakdowns

### By task type

| group | blind | uniform | uniform_speech | video_lens |
|---|---|---|---|---|
| multiple-choice | 61.3% (n=75) | 80.0% (n=75) | 84.0% (n=75) | 80.0% (n=75) |

### By domain

| group | blind | uniform | uniform_speech | video_lens |
|---|---|---|---|---|
| Art | 100.0% (n=1, too few) | 0.0% (n=1, too few) | 100.0% (n=1, too few) | 0.0% (n=1, too few) |
| Basic Medicine | 50.0% (n=2, too few) | 100.0% (n=2, too few) | 100.0% (n=2, too few) | 100.0% (n=2, too few) |
| Biology | 100.0% (n=4, too few) | 100.0% (n=4, too few) | 100.0% (n=4, too few) | 100.0% (n=4, too few) |
| Biomedical Engineering | 100.0% (n=4, too few) | 100.0% (n=4, too few) | 75.0% (n=4, too few) | 100.0% (n=4, too few) |
| Chemistry | 75.0% (n=4, too few) | 75.0% (n=4, too few) | 75.0% (n=4, too few) | 75.0% (n=4, too few) |
| Civil Engineering | 25.0% (n=4, too few) | 100.0% (n=4, too few) | 75.0% (n=4, too few) | 50.0% (n=4, too few) |
| Clinical Medicine | 75.0% (n=4, too few) | 100.0% (n=4, too few) | 100.0% (n=4, too few) | 100.0% (n=4, too few) |
| Computer Science | 66.7% (n=3, too few) | 100.0% (n=3, too few) | 100.0% (n=3, too few) | 33.3% (n=3, too few) |
| Dentistry | 50.0% (n=4, too few) | 100.0% (n=4, too few) | 100.0% (n=4, too few) | 100.0% (n=4, too few) |
| Economics | 75.0% (n=4, too few) | 100.0% (n=4, too few) | 100.0% (n=4, too few) | 100.0% (n=4, too few) |
| Electrical Engineering | 0.0% (n=1, too few) | 0.0% (n=1, too few) | 100.0% (n=1, too few) | 100.0% (n=1, too few) |
| Electromagnetism | 50.0% (n=2, too few) | 100.0% (n=2, too few) | 100.0% (n=2, too few) | 100.0% (n=2, too few) |
| Electronics and Communication | 75.0% (n=4, too few) | 75.0% (n=4, too few) | 75.0% (n=4, too few) | 75.0% (n=4, too few) |
| Geography | 25.0% (n=4, too few) | 75.0% (n=4, too few) | 75.0% (n=4, too few) | 75.0% (n=4, too few) |
| History | 100.0% (n=2, too few) | 100.0% (n=2, too few) | 100.0% (n=2, too few) | 100.0% (n=2, too few) |
| Law | 33.3% (n=3, too few) | 66.7% (n=3, too few) | 66.7% (n=3, too few) | 66.7% (n=3, too few) |
| Literature | 75.0% (n=4, too few) | 50.0% (n=4, too few) | 100.0% (n=4, too few) | 75.0% (n=4, too few) |
| Management | 33.3% (n=3, too few) | 66.7% (n=3, too few) | 100.0% (n=3, too few) | 66.7% (n=3, too few) |
| Materials Science | 0.0% (n=1, too few) | 0.0% (n=1, too few) | 0.0% (n=1, too few) | 0.0% (n=1, too few) |
| Mechanical Engineering | 100.0% (n=2, too few) | 50.0% (n=2, too few) | 50.0% (n=2, too few) | 100.0% (n=2, too few) |
| Mechanics | 33.3% (n=3, too few) | 66.7% (n=3, too few) | 66.7% (n=3, too few) | 66.7% (n=3, too few) |
| Modern Physics | 100.0% (n=2, too few) | 100.0% (n=2, too few) | 100.0% (n=2, too few) | 50.0% (n=2, too few) |
| Neurobiology | 100.0% (n=3, too few) | 66.7% (n=3, too few) | 66.7% (n=3, too few) | 100.0% (n=3, too few) |
| Pharmacy | 50.0% (n=2, too few) | 100.0% (n=2, too few) | 100.0% (n=2, too few) | 100.0% (n=2, too few) |
| Preventive Medicine | 0.0% (n=3, too few) | 33.3% (n=3, too few) | 33.3% (n=3, too few) | 66.7% (n=3, too few) |
| Thermodynamics | 50.0% (n=2, too few) | 100.0% (n=2, too few) | 100.0% (n=2, too few) | 100.0% (n=2, too few) |

## Cost and time

- video-lens ingest: mean 2 s per video over 100 videos (paid once, before questions).
- Frames offered to the frame arms (K) per video: min 8, median 9, max 47; the tool-call column shows how many files each arm actually opened.
- Token counts above are per question. Runs use the subscription, so nothing is billed per token; the list-price equivalent is recorded in the raw results.

## Run history

| started | stopped because | completed | gave up | method failures | paused s | elapsed s | isolation check |
|---|---|---|---|---|---|---|---|
| 2026-11-09T08:43:55+00:00 | finished | 300 | 0 | 0 | 0 | 585 | passed (uniform_speech, video_lens) |

- Stopped because: **finished**
- Completed 300, skipped (already done) 0, gave up on 0
- Time paused for usage limits: 0 s

## Comparison with published results

Published numbers, when present, come from each paper's own prompt, frame budget and model; this run used one prompt and a Claude model driven through Claude Code on a sample, so a difference of a few points in either direction cannot be taken as evidence.

No published results have been added to the registry yet, so no comparison with the literature is made.

## Claims

- **better**: video_lens vs blind: +18.7 points (95% CI +8.0 to +29.3; 75 paired questions; video_lens only 18, blind only 4; McNemar p=0.004)
- **not distinguishable**: video_lens vs uniform: +0.0 points (95% CI -8.0 to +8.0; 75 paired questions; video_lens only 5, uniform only 5; McNemar p=1.000)
- **not distinguishable**: video_lens vs uniform_speech: -4.0 points (95% CI -13.3 to +4.0; 75 paired questions; video_lens only 4, uniform_speech only 7; McNemar p=0.549)

## Limitations

- The sample is small, so only large differences are detectable; the intervals say how large.
- All arms use the same Claude model and prompt; only the way the video is given differs. Other models would behave differently.
- yale-nlp/MMVU is public and may appear in a model's training data; the blind arm shows how much can be answered without the video.
- The frame arms are offered as many frames as video-lens kept for the same video; how many they actually viewed is shown as tool calls per question.
- A usage-limit pause, a crash or an isolation failure is retried and never counted as a wrong answer; a timeout or error by the method itself is scored as a wrong answer after one retry and is shown as a method failure.
- The video-lens arm works on a metadata-free copy of the video, without web access, so it cannot look the video up.
