# Spatial wording freeze — retain original labels

Recorded November 10, 2026, 21:07 PST (November 11, 05:07 UTC), before
question-only classification or VLM inference on the derived questions.
Original registration: `268552d465de0eced37c92e67ce53be8878eb4f5`.

The owner completed the 600-question text review with no problems, completed
the 100-question blind converse review, reviewed its conflicts, and explicitly
instructed: **“Retain the original labels.”** All 150 source spatial pairs
remain in O, P and C. Labels are the original frozen **human gold answers**,
including their disagreement with generator labels. No label is replaced by
the new converse response. No pair is excluded for a new Can't tell response
or an opposite binary response. No hand-edited question, model-based filter,
or additional performance gate is introduced.

The blind review remains evidence of uncertainty: 90/100 questions and 41/50
pairs agree with the carried labels; eight responses were Can't tell and two
were opposite binary answers. The 10 disagreements span nine pairs. This
is not described as unanimous semantic validation. The complete rows and
registered image-cluster intervals remain in
`CONVERSE_REVIEW_20261110_v2.md` and the immutable review receipt
`outputs/reviewer_response/gold_spatial_wording_v1/converse_review_20261110_v1/manifest_v2.json`
(SHA-256 `f5f4a8a8cc1a6b180a9c1152e875f3f8e006798b76f494005d71fb9916b1e824`).

## Frozen derived inputs

Freeze timestamp: `2026-11-11T05:06:49.374764+00:00`.
Manifest: `outputs/reviewer_response/gold_spatial_wording_v1/frozen_v1/manifest.json`.
Manifest SHA-256: `15ad8f19fa406d2834c046f30e19a62978bfa6e1306de2a59c1caf9b5cac8cb1`.
Each version contains 150 pairs / 300 questions: 73 left/right and 77
above/below; parse exclusions, review-based exclusions and relabeled cells
are all zero.

| Version | File in the manifest's directory | SHA-256 |
|---|---|---|
| O | `O_pairs.jsonl` | `a80a97c57e067a170ca21e18ed8ac09b48bdcf0de5d2e8523295425081af2abd` |
| P | `P_pairs.jsonl` | `fca9dc840ac9abc2d2c6244d9ca930ad2a5d5d05e91ba13559a8c874e8a59637` |
| C | `C_pairs.jsonl` | `fbde460eb4f75adc364a7acc31ac7ad1937c87a9771d132e5bd613bd56f51a22` |

Only question strings differ across derived records. All other fields are
unchanged source provenance; inherited targets, wrappers and resolved slots
refer to O and are **not** newly generated training data. The evaluator uses
the new `questions` with the registered P0 wrapper. It does not consume those
inherited target/wrapper strings. Original gold and all annotations remain
byte-identical and read-only.

## Execution after committing this amendment

First apply the saved TRAIN-only question classifier, without refitting, to
P/C and record their cue memberships and overlap with O. These diagnostics
cannot change questions, labels, eligibility or the registered findings.
Then admit the original registered 23 checkpoints: sighted P/C for every
checkpoint; ZEROED P/C only for BASE and VFR seeds 42–46. Reuse O predictions.

The original model, processor, native image dimensions, P0 prompt, binary
scorer, tie rule and seed remain fixed. Intervals retain the same 2,000
global gold image-cluster draws, seed 20261026, followed by spatial/axis/cue
masks. No TEST access, API calls, training, new Muse instance or recipe
selection. Use the live coordinated scheduler and its resource rules; no
standalone competing GPU launch.

Validation before freeze: 18 relevant tests passed, including human-versus-
stored-label preservation, exact transformation reproduction, review gating,
schema/JSONL/debug tests; `validate_debug_data.py` passed. The original
registration and all previously saved results are unchanged.
