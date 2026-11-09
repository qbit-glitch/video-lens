# video-lens on OpenGVLab/MVBench

## Headline

video_lens answered 74 of 108 questions correctly: **68.5%** (95% interval 59.3 to 76.9).
Best arm by accuracy: **uniform_speech** (71.3%).
Verdicts: 1 better, 2 not distinguishable.

## Protocol and reproducibility

| item | value |
|---|---|
| claude_version | 2.1.319 (Claude Code) |
| created_at | 2026-11-09T08:43:56+00:00 |
| effort |  |
| git_commit | 35b2a057baa50736f89afda27afa6afd39369ce3 |
| max_hours | 1.0 |
| model | claude-haiku-5-5 |
| platform | macOS-26.6.2-arm64-arm-64bit |
| prepared_sha256 | 41705941754dbdc9dcc3042d9b964bc99fcf9e34fb011478f693b7371c3c3d98 |
| prompt_hash | cd027d935a68db71ecbc45427380608d2507bef60346b97a21894713b7458cb0 |
| published_sha256 | missing |
| python | 3.12.11 |
| questions | 108 |
| schedule_seed | 20261108 |
| selection_range_s | (0.0, 0.0) |
| selection_sha256 | ea85be90c3b72bfc7fc479f6c4f626a4a34c1aec22053846ca7fff4c69445860 |
| split_checksum | 6a7caad9f8e3e1e4faab1fbfaa134a199cf12eb8c6e5783148cb6ed5f860ea5c |
| system_prompt_sha256 | f81ea18c780034e146416f16550d0aa62b1176cdb997a42536485f87200daee9 |
| timeout_s | 900 |
| video_lens_variant | evidence |
| videos (test) | 108 |
| whisper_model | small |

## Selection and exclusions

- Videos: 36 dev, 108 test (split seed 20261108).
- Selection criteria: {'candidates': 3498, 'dataset': 'OpenGVLab/MVBench', 'max_videos': 144}
- Excluded by the selection (3856), by reason: no multiple-choice question with a unique correct option: 5, not sampled (max-videos): 3354, video name is ambiguous across zips: 97, video not found in the official zips: 400. The full list is in `selection.json`.
- Dropped because they could not be probed or fetched, named here: mvb_action_count_139, mvb_action_count_146, mvb_action_count_171, mvb_action_count_186, mvb_action_localization_002, mvb_action_localization_042, mvb_action_localization_074, mvb_action_localization_081, mvb_action_localization_097, mvb_action_localization_102, mvb_action_localization_105, mvb_action_localization_109, mvb_action_localization_156, mvb_action_localization_157, mvb_action_localization_184, mvb_action_localization_198, mvb_action_prediction_005, mvb_action_prediction_021, mvb_action_prediction_023, mvb_action_prediction_028, mvb_action_prediction_060, mvb_action_prediction_084, mvb_action_prediction_086, mvb_action_prediction_104, mvb_action_prediction_106, mvb_action_prediction_115, mvb_action_prediction_123, mvb_action_prediction_138, mvb_action_prediction_160, mvb_action_prediction_193, mvb_action_sequence_036, mvb_action_sequence_054, mvb_action_sequence_065, mvb_action_sequence_076, mvb_action_sequence_081, mvb_action_sequence_091, mvb_action_sequence_093, mvb_action_sequence_094, mvb_action_sequence_118, mvb_action_sequence_128, mvb_action_sequence_136, mvb_action_sequence_146, mvb_action_sequence_152, mvb_action_sequence_156, mvb_action_sequence_165, mvb_action_sequence_177, mvb_action_sequence_197, mvb_character_order_004, mvb_character_order_021, mvb_character_order_035, mvb_character_order_043, mvb_character_order_046, mvb_character_order_052, mvb_character_order_099, mvb_character_order_111, mvb_counterfactual_inference_003, mvb_counterfactual_inference_030, mvb_counterfactual_inference_037, mvb_counterfactual_inference_075, mvb_counterfactual_inference_081, mvb_counterfactual_inference_098, mvb_counterfactual_inference_101, mvb_counterfactual_inference_105, mvb_counterfactual_inference_111, mvb_counterfactual_inference_137, mvb_counterfactual_inference_162, mvb_counterfactual_inference_165, mvb_episodic_reasoning_000, mvb_episodic_reasoning_001, mvb_episodic_reasoning_002, mvb_episodic_reasoning_003, mvb_episodic_reasoning_004, mvb_episodic_reasoning_005, mvb_episodic_reasoning_006, mvb_episodic_reasoning_007, mvb_episodic_reasoning_008, mvb_episodic_reasoning_009, mvb_episodic_reasoning_010, mvb_episodic_reasoning_011, mvb_episodic_reasoning_012, mvb_episodic_reasoning_013, mvb_episodic_reasoning_014, mvb_episodic_reasoning_015, mvb_episodic_reasoning_016, mvb_episodic_reasoning_017, mvb_episodic_reasoning_018, mvb_episodic_reasoning_019, mvb_episodic_reasoning_020, mvb_episodic_reasoning_021, mvb_episodic_reasoning_022, mvb_episodic_reasoning_023, mvb_episodic_reasoning_024, mvb_episodic_reasoning_025, mvb_episodic_reasoning_026, mvb_episodic_reasoning_027, mvb_episodic_reasoning_028, mvb_episodic_reasoning_029, mvb_episodic_reasoning_030, mvb_episodic_reasoning_031, mvb_episodic_reasoning_032, mvb_episodic_reasoning_033, mvb_episodic_reasoning_034, mvb_episodic_reasoning_035, mvb_episodic_reasoning_036, mvb_episodic_reasoning_037, mvb_episodic_reasoning_038, mvb_episodic_reasoning_039, mvb_episodic_reasoning_040, mvb_episodic_reasoning_041, mvb_episodic_reasoning_042, mvb_episodic_reasoning_043, mvb_episodic_reasoning_044, mvb_episodic_reasoning_045, mvb_episodic_reasoning_046, mvb_episodic_reasoning_047, mvb_episodic_reasoning_048, mvb_episodic_reasoning_049, mvb_episodic_reasoning_050, mvb_episodic_reasoning_051, mvb_episodic_reasoning_052, mvb_episodic_reasoning_053, mvb_episodic_reasoning_054, mvb_episodic_reasoning_055, mvb_episodic_reasoning_056, mvb_episodic_reasoning_057, mvb_episodic_reasoning_058, mvb_episodic_reasoning_059, mvb_episodic_reasoning_060, mvb_episodic_reasoning_061, mvb_episodic_reasoning_062, mvb_episodic_reasoning_063, mvb_episodic_reasoning_064, mvb_episodic_reasoning_065, mvb_episodic_reasoning_066, mvb_episodic_reasoning_067, mvb_episodic_reasoning_068, mvb_episodic_reasoning_069, mvb_episodic_reasoning_070, mvb_episodic_reasoning_071, mvb_episodic_reasoning_072, mvb_episodic_reasoning_073, mvb_episodic_reasoning_074, mvb_episodic_reasoning_075, mvb_episodic_reasoning_076, mvb_episodic_reasoning_077, mvb_episodic_reasoning_078, mvb_episodic_reasoning_079, mvb_episodic_reasoning_080, mvb_episodic_reasoning_081, mvb_episodic_reasoning_082, mvb_episodic_reasoning_083, mvb_episodic_reasoning_084, mvb_episodic_reasoning_085, mvb_episodic_reasoning_086, mvb_episodic_reasoning_087, mvb_episodic_reasoning_088, mvb_episodic_reasoning_089, mvb_episodic_reasoning_090, mvb_episodic_reasoning_091, mvb_episodic_reasoning_092, mvb_episodic_reasoning_093, mvb_episodic_reasoning_094, mvb_episodic_reasoning_095, mvb_episodic_reasoning_096, mvb_episodic_reasoning_097, mvb_episodic_reasoning_098, mvb_episodic_reasoning_099, mvb_episodic_reasoning_100, mvb_episodic_reasoning_101, mvb_episodic_reasoning_102, mvb_episodic_reasoning_103, mvb_episodic_reasoning_104, mvb_episodic_reasoning_105, mvb_episodic_reasoning_106, mvb_episodic_reasoning_107, mvb_episodic_reasoning_108, mvb_episodic_reasoning_109, mvb_episodic_reasoning_110, mvb_episodic_reasoning_111, mvb_episodic_reasoning_112, mvb_episodic_reasoning_113, mvb_episodic_reasoning_114, mvb_episodic_reasoning_115, mvb_episodic_reasoning_116, mvb_episodic_reasoning_117, mvb_episodic_reasoning_118, mvb_episodic_reasoning_119, mvb_episodic_reasoning_120, mvb_episodic_reasoning_121, mvb_episodic_reasoning_122, mvb_episodic_reasoning_123, mvb_episodic_reasoning_124, mvb_episodic_reasoning_125, mvb_episodic_reasoning_126, mvb_episodic_reasoning_127, mvb_episodic_reasoning_128, mvb_episodic_reasoning_129, mvb_episodic_reasoning_130, mvb_episodic_reasoning_131, mvb_episodic_reasoning_132, mvb_episodic_reasoning_133, mvb_episodic_reasoning_134, mvb_episodic_reasoning_135, mvb_episodic_reasoning_136, mvb_episodic_reasoning_137, mvb_episodic_reasoning_138, mvb_episodic_reasoning_139, mvb_episodic_reasoning_140, mvb_episodic_reasoning_141, mvb_episodic_reasoning_142, mvb_episodic_reasoning_143, mvb_episodic_reasoning_144, mvb_episodic_reasoning_145, mvb_episodic_reasoning_146, mvb_episodic_reasoning_147, mvb_episodic_reasoning_148, mvb_episodic_reasoning_149, mvb_episodic_reasoning_150, mvb_episodic_reasoning_151, mvb_episodic_reasoning_152, mvb_episodic_reasoning_153, mvb_episodic_reasoning_154, mvb_episodic_reasoning_155, mvb_episodic_reasoning_156, mvb_episodic_reasoning_157, mvb_episodic_reasoning_158, mvb_episodic_reasoning_159, mvb_episodic_reasoning_160, mvb_episodic_reasoning_161, mvb_episodic_reasoning_162, mvb_episodic_reasoning_163, mvb_episodic_reasoning_164, mvb_episodic_reasoning_165, mvb_episodic_reasoning_166, mvb_episodic_reasoning_167, mvb_episodic_reasoning_168, mvb_episodic_reasoning_169, mvb_episodic_reasoning_170, mvb_episodic_reasoning_171, mvb_episodic_reasoning_172, mvb_episodic_reasoning_173, mvb_episodic_reasoning_174, mvb_episodic_reasoning_175, mvb_episodic_reasoning_176, mvb_episodic_reasoning_177, mvb_episodic_reasoning_178, mvb_episodic_reasoning_179, mvb_episodic_reasoning_180, mvb_episodic_reasoning_181, mvb_episodic_reasoning_182, mvb_episodic_reasoning_183, mvb_episodic_reasoning_184, mvb_episodic_reasoning_185, mvb_episodic_reasoning_186, mvb_episodic_reasoning_187, mvb_episodic_reasoning_188, mvb_episodic_reasoning_189, mvb_episodic_reasoning_190, mvb_episodic_reasoning_191, mvb_episodic_reasoning_192, mvb_episodic_reasoning_193, mvb_episodic_reasoning_194, mvb_episodic_reasoning_195, mvb_episodic_reasoning_196, mvb_episodic_reasoning_197, mvb_episodic_reasoning_198, mvb_episodic_reasoning_199, mvb_fine_grained_pose_000, mvb_fine_grained_pose_001, mvb_fine_grained_pose_002, mvb_fine_grained_pose_003, mvb_fine_grained_pose_004, mvb_fine_grained_pose_005, mvb_fine_grained_pose_006, mvb_fine_grained_pose_007, mvb_fine_grained_pose_008, mvb_fine_grained_pose_009, mvb_fine_grained_pose_010, mvb_fine_grained_pose_011, mvb_fine_grained_pose_012, mvb_fine_grained_pose_013, mvb_fine_grained_pose_014, mvb_fine_grained_pose_015, mvb_fine_grained_pose_016, mvb_fine_grained_pose_017, mvb_fine_grained_pose_018, mvb_fine_grained_pose_019, mvb_fine_grained_pose_020, mvb_fine_grained_pose_021, mvb_fine_grained_pose_022, mvb_fine_grained_pose_023, mvb_fine_grained_pose_024, mvb_fine_grained_pose_025, mvb_fine_grained_pose_026, mvb_fine_grained_pose_027, mvb_fine_grained_pose_028, mvb_fine_grained_pose_029, mvb_fine_grained_pose_030, mvb_fine_grained_pose_031, mvb_fine_grained_pose_032, mvb_fine_grained_pose_033, mvb_fine_grained_pose_034, mvb_fine_grained_pose_035, mvb_fine_grained_pose_036, mvb_fine_grained_pose_037, mvb_fine_grained_pose_038, mvb_fine_grained_pose_039, mvb_fine_grained_pose_040, mvb_fine_grained_pose_041, mvb_fine_grained_pose_042, mvb_fine_grained_pose_043, mvb_fine_grained_pose_044, mvb_fine_grained_pose_045, mvb_fine_grained_pose_046, mvb_fine_grained_pose_047, mvb_fine_grained_pose_048, mvb_fine_grained_pose_049, mvb_fine_grained_pose_050, mvb_fine_grained_pose_051, mvb_fine_grained_pose_052, mvb_fine_grained_pose_053, mvb_fine_grained_pose_054, mvb_fine_grained_pose_055, mvb_fine_grained_pose_056, mvb_fine_grained_pose_057, mvb_fine_grained_pose_058, mvb_fine_grained_pose_059, mvb_fine_grained_pose_060, mvb_fine_grained_pose_061, mvb_fine_grained_pose_062, mvb_fine_grained_pose_063, mvb_fine_grained_pose_064, mvb_fine_grained_pose_065, mvb_fine_grained_pose_066, mvb_fine_grained_pose_067, mvb_fine_grained_pose_068, mvb_fine_grained_pose_069, mvb_fine_grained_pose_070, mvb_fine_grained_pose_071, mvb_fine_grained_pose_072, mvb_fine_grained_pose_073, mvb_fine_grained_pose_074, mvb_fine_grained_pose_075, mvb_fine_grained_pose_076, mvb_fine_grained_pose_077, mvb_fine_grained_pose_078, mvb_fine_grained_pose_079, mvb_fine_grained_pose_080, mvb_fine_grained_pose_081, mvb_fine_grained_pose_082, mvb_fine_grained_pose_083, mvb_fine_grained_pose_084, mvb_fine_grained_pose_085, mvb_fine_grained_pose_086, mvb_fine_grained_pose_087, mvb_fine_grained_pose_088, mvb_fine_grained_pose_089, mvb_fine_grained_pose_090, mvb_fine_grained_pose_091, mvb_fine_grained_pose_092, mvb_fine_grained_pose_093, mvb_fine_grained_pose_094, mvb_fine_grained_pose_095, mvb_fine_grained_pose_096, mvb_fine_grained_pose_097, mvb_fine_grained_pose_098, mvb_fine_grained_pose_099, mvb_fine_grained_pose_100, mvb_fine_grained_pose_101, mvb_fine_grained_pose_102, mvb_fine_grained_pose_103, mvb_fine_grained_pose_104, mvb_fine_grained_pose_105, mvb_fine_grained_pose_106, mvb_fine_grained_pose_107, mvb_fine_grained_pose_108, mvb_fine_grained_pose_109, mvb_fine_grained_pose_110, mvb_fine_grained_pose_111, mvb_fine_grained_pose_112, mvb_fine_grained_pose_113, mvb_fine_grained_pose_114, mvb_fine_grained_pose_115, mvb_fine_grained_pose_116, mvb_fine_grained_pose_117, mvb_fine_grained_pose_118, mvb_fine_grained_pose_119, mvb_fine_grained_pose_120, mvb_fine_grained_pose_121, mvb_fine_grained_pose_122, mvb_fine_grained_pose_123, mvb_fine_grained_pose_124, mvb_fine_grained_pose_125, mvb_fine_grained_pose_126, mvb_fine_grained_pose_127, mvb_fine_grained_pose_128, mvb_fine_grained_pose_129, mvb_fine_grained_pose_130, mvb_fine_grained_pose_131, mvb_fine_grained_pose_132, mvb_fine_grained_pose_133, mvb_fine_grained_pose_134, mvb_fine_grained_pose_135, mvb_fine_grained_pose_136, mvb_fine_grained_pose_137, mvb_fine_grained_pose_138, mvb_fine_grained_pose_139, mvb_fine_grained_pose_140, mvb_fine_grained_pose_141, mvb_fine_grained_pose_142, mvb_fine_grained_pose_143, mvb_fine_grained_pose_144, mvb_fine_grained_pose_145, mvb_fine_grained_pose_146, mvb_fine_grained_pose_147, mvb_fine_grained_pose_148, mvb_fine_grained_pose_149, mvb_fine_grained_pose_150, mvb_fine_grained_pose_151, mvb_fine_grained_pose_152, mvb_fine_grained_pose_153, mvb_fine_grained_pose_154, mvb_fine_grained_pose_155, mvb_fine_grained_pose_156, mvb_fine_grained_pose_157, mvb_fine_grained_pose_158, mvb_fine_grained_pose_159, mvb_fine_grained_pose_160, mvb_fine_grained_pose_161, mvb_fine_grained_pose_162, mvb_fine_grained_pose_163, mvb_fine_grained_pose_164, mvb_fine_grained_pose_165, mvb_fine_grained_pose_166, mvb_fine_grained_pose_167, mvb_fine_grained_pose_168, mvb_fine_grained_pose_169, mvb_fine_grained_pose_170, mvb_fine_grained_pose_171, mvb_fine_grained_pose_172, mvb_fine_grained_pose_173, mvb_fine_grained_pose_174, mvb_fine_grained_pose_175, mvb_fine_grained_pose_176, mvb_fine_grained_pose_177, mvb_fine_grained_pose_178, mvb_fine_grained_pose_179, mvb_fine_grained_pose_180, mvb_fine_grained_pose_181, mvb_fine_grained_pose_182, mvb_fine_grained_pose_183, mvb_fine_grained_pose_184, mvb_fine_grained_pose_185, mvb_fine_grained_pose_186, mvb_fine_grained_pose_187, mvb_fine_grained_pose_188, mvb_fine_grained_pose_189, mvb_fine_grained_pose_190, mvb_fine_grained_pose_191, mvb_fine_grained_pose_192, mvb_fine_grained_pose_193, mvb_fine_grained_pose_194, mvb_fine_grained_pose_195, mvb_fine_grained_pose_196, mvb_fine_grained_pose_197, mvb_fine_grained_pose_198, mvb_fine_grained_pose_199, mvb_moving_attribute_048, mvb_moving_attribute_103, mvb_moving_attribute_113, mvb_moving_attribute_125, mvb_moving_count_094, mvb_moving_count_178, mvb_moving_direction_007, mvb_moving_direction_026, mvb_moving_direction_097, mvb_moving_direction_107, mvb_moving_direction_109, mvb_moving_direction_187, mvb_object_existence_010, mvb_object_interaction_022, mvb_object_interaction_050, mvb_object_interaction_066, mvb_object_interaction_067, mvb_object_interaction_068, mvb_object_interaction_070, mvb_object_interaction_090, mvb_object_interaction_126, mvb_object_interaction_128, mvb_object_interaction_137, mvb_object_interaction_140, mvb_object_interaction_155, mvb_object_interaction_169, mvb_object_interaction_170, mvb_object_shuffle_067, mvb_object_shuffle_080, mvb_object_shuffle_100, mvb_object_shuffle_101, mvb_object_shuffle_108, mvb_object_shuffle_193, mvb_state_change_075, mvb_state_change_142
- Selected but not prepared (unavailable or undecodable) (0): none

## Results by arm

| arm | n | correct | accuracy % | 95% interval (videos resampled) | invalid answers | method failures | tool calls | seconds | tokens |
|---|---|---|---|---|---|---|---|---|---|
| blind | 108 | 23 | 21.3 | 13.9 to 29.6 (Wilson 14.6 to 29.9) | 23 (21.3%) | 0 | 0.0 | 5 | 1,002 |
| uniform | 108 | 75 | 69.4 | 61.1 to 77.8 (Wilson 60.2 to 77.3) | 0 (0.0%) | 0 | 8.5 | 8 | 11,462 |
| uniform_speech | 108 | 77 | 71.3 | 63.0 to 79.6 (Wilson 62.1 to 79.0) | 0 (0.0%) | 0 | 9.4 | 9 | 12,072 |
| video_lens | 108 | 74 | 68.5 | 59.3 to 76.9 (Wilson 59.3 to 76.5) | 0 (0.0%) | 0 | 2.5 | 11 | 33,905 |

Accuracy is computed over the 108 questions that every arm answered. A timeout or error by the method counts as a wrong answer (a method failure); 0 question(s) were left out because an arm had an infrastructure failure or has not been run yet.

## Paired comparisons

- video_lens vs blind: +47.2 points (95% CI +36.1 to +58.3; 108 paired questions; video_lens only 56, blind only 5; McNemar p=0.000) → **better**
- video_lens vs uniform: -0.9 points (95% CI -10.2 to +8.3; 108 paired questions; video_lens only 12, uniform only 13; McNemar p=1.000) → **not distinguishable**
- video_lens vs uniform_speech: -2.8 points (95% CI -11.1 to +4.6; 108 paired questions; video_lens only 8, uniform_speech only 11; McNemar p=0.648) → **not distinguishable**

## Breakdowns

### By task type

| group | blind | uniform | uniform_speech | video_lens |
|---|---|---|---|---|
| action_antonym | 0.0% (n=5, too few) | 80.0% (n=5, too few) | 80.0% (n=5, too few) | 80.0% (n=5, too few) |
| action_count | 12.5% (n=8, too few) | 25.0% (n=8, too few) | 75.0% (n=8, too few) | 62.5% (n=8, too few) |
| action_localization | 0.0% (n=5, too few) | 60.0% (n=5, too few) | 60.0% (n=5, too few) | 40.0% (n=5, too few) |
| action_prediction | 50.0% (n=6, too few) | 50.0% (n=6, too few) | 50.0% (n=6, too few) | 50.0% (n=6, too few) |
| action_sequence | 25.0% (n=8, too few) | 50.0% (n=8, too few) | 50.0% (n=8, too few) | 62.5% (n=8, too few) |
| character_order | 33.3% (n=6, too few) | 100.0% (n=6, too few) | 83.3% (n=6, too few) | 83.3% (n=6, too few) |
| counterfactual_inference | 0.0% (n=5, too few) | 40.0% (n=5, too few) | 40.0% (n=5, too few) | 20.0% (n=5, too few) |
| egocentric_navigation | 33.3% (n=6, too few) | 33.3% (n=6, too few) | 50.0% (n=6, too few) | 50.0% (n=6, too few) |
| fine_grained_action | 14.3% (n=7, too few) | 71.4% (n=7, too few) | 71.4% (n=7, too few) | 42.9% (n=7, too few) |
| moving_attribute | 33.3% (n=6, too few) | 83.3% (n=6, too few) | 83.3% (n=6, too few) | 66.7% (n=6, too few) |
| moving_count | 28.6% (n=7, too few) | 85.7% (n=7, too few) | 100.0% (n=7, too few) | 85.7% (n=7, too few) |
| moving_direction | 16.7% (n=6, too few) | 100.0% (n=6, too few) | 83.3% (n=6, too few) | 100.0% (n=6, too few) |
| object_existence | 20.0% (n=5, too few) | 80.0% (n=5, too few) | 80.0% (n=5, too few) | 100.0% (n=5, too few) |
| object_interaction | 16.7% (n=6, too few) | 66.7% (n=6, too few) | 66.7% (n=6, too few) | 83.3% (n=6, too few) |
| object_shuffle | 0.0% (n=5, too few) | 80.0% (n=5, too few) | 40.0% (n=5, too few) | 60.0% (n=5, too few) |
| scene_transition | 14.3% (n=7, too few) | 100.0% (n=7, too few) | 100.0% (n=7, too few) | 100.0% (n=7, too few) |
| state_change | 14.3% (n=7, too few) | 71.4% (n=7, too few) | 71.4% (n=7, too few) | 57.1% (n=7, too few) |
| unexpected_action | 100.0% (n=3, too few) | 100.0% (n=3, too few) | 100.0% (n=3, too few) | 100.0% (n=3, too few) |

### By domain

| group | blind | uniform | uniform_speech | video_lens |
|---|---|---|---|---|
| MVBench | 21.3% (n=108) | 69.4% (n=108) | 71.3% (n=108) | 68.5% (n=108) |

## Cost and time

- video-lens ingest: mean 20 s per video over 144 videos (paid once, before questions).
- Frames offered to the frame arms (K) per video: min 8, median 8, max 20; the tool-call column shows how many files each arm actually opened.
- Token counts above are per question. Runs use the subscription, so nothing is billed per token; the list-price equivalent is recorded in the raw results.

## Run history

| started | stopped because | completed | gave up | method failures | paused s | elapsed s | isolation check |
|---|---|---|---|---|---|---|---|
| 2026-11-09T08:59:14+00:00 | finished | 432 | 0 | 0 | 0 | 892 | passed (uniform_speech, video_lens) |

- Stopped because: **finished**
- Completed 432, skipped (already done) 0, gave up on 0
- Time paused for usage limits: 0 s

## Comparison with published results

Published numbers, when present, come from each paper's own prompt, frame budget and model; this run used one prompt and a Claude model driven through Claude Code on a sample, so a difference of a few points in either direction cannot be taken as evidence.

No published results have been added to the registry yet, so no comparison with the literature is made.

## Claims

- **better**: video_lens vs blind: +47.2 points (95% CI +36.1 to +58.3; 108 paired questions; video_lens only 56, blind only 5; McNemar p=0.000)
- **not distinguishable**: video_lens vs uniform: -0.9 points (95% CI -10.2 to +8.3; 108 paired questions; video_lens only 12, uniform only 13; McNemar p=1.000)
- **not distinguishable**: video_lens vs uniform_speech: -2.8 points (95% CI -11.1 to +4.6; 108 paired questions; video_lens only 8, uniform_speech only 11; McNemar p=0.648)

## Limitations

- The sample is small, so only large differences are detectable; the intervals say how large.
- All arms use the same Claude model and prompt; only the way the video is given differs. Other models would behave differently.
- OpenGVLab/MVBench is public and may appear in a model's training data; the blind arm shows how much can be answered without the video.
- The frame arms are offered as many frames as video-lens kept for the same video; how many they actually viewed is shown as tool calls per question.
- A usage-limit pause, a crash or an isolation failure is retried and never counted as a wrong answer; a timeout or error by the method itself is scored as a wrong answer after one retry and is shown as a method failure.
- The video-lens arm works on a metadata-free copy of the video, without web access, so it cannot look the video up.
