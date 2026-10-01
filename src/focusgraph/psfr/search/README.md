# PSFR search inputs and provenance

These modules are ports of three local OpenEvolve examples. The engine is an external dependency (`openevolve==0.2.25`); its source checkout used for verification is recorded in `provenance.json`. The example files were locally available, including untracked files, so the engine commit alone does not identify them. The manifest also records individual source and release SHA-256 hashes.

## Source mapping

| Release directory | Original example directory |
| --- | --- |
| `findingdory/` | `examples/psfr_findingdory_intersection_maximization/` |
| `gens/` | `examples/psfr_gens_intersection_maximization/` |
| `combined/` | `examples/psfr_fg_optimization/` |
| `programs/findingdory_inclusion_785.py` | `examples/psfr_findingdory_intersection_maximization/evolved_programs/findingdory_inclusion_785.py` |

Metric formulas, candidate construction, timeout behavior, worker limits, and initial programs are retained. Package imports replace the original `sys.path` modifications; environment variables replace private paths; private demo invocations are removed. The CLI adapts `start_evolution.py`, including automatic selection of the latest numbered checkpoint. Original YAML prompts and settings are retained, with API keys replaced by `${DEEPSEEK_API_KEY}`. These changes are recorded so that the original behavior can be compared with the port.

## Input formats

The original evaluators load NumPy object archives with `allow_pickle=True`; use archives you generated or trust. Every feature array is `(T, 6)` and every histogram array is `(T, 432)`. Preserve the original six-channel order and frame indexing. An array with the right shape but different cue definitions is not interchangeable with a historical search cache.

### FindingDory standalone

- `--fd-scores`: an NPZ archive containing `scores` and `hsv_hists` as per-video sequences of arrays. It also contains `lengths` and `schema`, which the original evaluator reads. Video at position `i` corresponds to episode `ep_{i+1}`.
- `--fd-segments`: JSON list of `[video_index, allowed_indices]` entries, one per question. Video indices are zero-based; frame indices refer to that video's feature arrays.
- `--fd-gt`: an aligned JSON list of answer groups, such as `[[12, 13], [48]]`. `[[-1]]` marks a negative question.

The original filter removes negative questions and questions with negative candidate indices. It asserts that at least one question was filtered; that assertion is preserved. A small input consisting only of positive questions therefore does not pass the source evaluator. It scores each remaining question independently, with a hard-coded budget of 96 frames. Its `combined_score` is runtime-weighted intersection; the inherited `average_gt_fbeta_score` field actually contains unweighted intersection.

### GenS standalone

- `--gens-scores`: an NPZ archive with `scores` and `hsv_hists`, each a pickled dictionary mapping video IDs to arrays.
- `--gens-gt`: JSON list of objects with `video_id`, `frames_indices`, and corresponding `gpt_scores` (weights from 1 to 5).

The evaluator runs the candidate once per full video and reuses its output for that video's questions. Questions without reference frames are skipped. The standalone runner hard-codes a 96-frame budget.

### Combined search

Provide all five input flags. This variant uses a 16-frame budget. GenS inputs are as above. FindingDory uses the dictionary form of the feature archive, keyed by `ep_1`, `ep_2`, and so on, rather than the standalone evaluator's sequence form. FindingDory JSON files keep the same structure. The combined evaluator uses only the video index from each segment record: the candidate set is the full video, not the per-question list.

The combined source normalizes each dataset's intersection, inclusion and F-score against its hard-coded ranges and takes a geometric mean. It then combines the two dataset scores using baselines 0.36 and 0.64. These constants and the handling of invalid candidate programs are unchanged.

## Preparing inputs

The source examples expect already prepared archives and JSON files. This port does not supply a replacement data generator or infer the historical split. Build the arrays using the same source sampling and cue definitions as the experiment, preserve the episode-to-array mapping, and join candidates and ground truth by question identity before writing the two aligned JSON files. For an exact replay, the original cache schema/channel definitions, input hashes, and train-split manifest must first be recovered. The CLI records hashes of the inputs supplied to each run; those hashes establish the new run's inputs, not the historical run's provenance.

## Running the other variants

Use `--variant gens` with `--gens-scores` and `--gens-gt`, or `--variant combined` with all five input flags. `paths --variant <name>` prints the bundled evaluator, initial program and configuration paths. `evaluate` requires no service credentials; `search` uses the original DeepSeek configuration and requires `DEEPSEEK_API_KEY`. `search --check-only` validates paths and YAML structure only; run `evaluate` to exercise the data loaders and candidate program.

The original six-channel `programs/findingdory_inclusion_785.py` is included unchanged for evaluation through `--program`. It is distinct from the five-channel downstream QA adapter in `psfr/selection_psfr.py`.

## License

The source OpenEvolve project is Apache-2.0 licensed. Its license is retained in `LICENSE-OpenEvolve.txt`. The source mapping and modifications above identify the adapted files.

## Port verification

All 84 copied function bodies and the subprocess payloads were compared structurally with the local source; they match apart from corrected docstrings. The three parsed YAML configurations match the originals after replacing API keys. Local tests cover all three evaluators, invalid candidate outputs, configuration preflight, and checkpoint selection.

A real-video smoke check used FindingDory episode `ep_15` (724 frames, 59 validation questions). After the source filter removed two negative questions, the original and ported standalone evaluator selected identical frames for all 57 questions. Their metrics also matched when elapsed times were fixed to isolate scoring from process scheduling. Features were computed in memory and discarded. This checks the port on real media; it does not establish the provenance of historical search caches or reproduce an LLM-driven search.
