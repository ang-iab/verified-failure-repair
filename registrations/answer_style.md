# Answer-Style Experiment Preregistration

Registered: `2026-09-03T21:38:00Z`  
Repository commit at registration: `7a7dc7281f623979b7b104d2c220b3b1991e3f23`

## Question

Does corrective, fact-grounded answer training outperform terse binary-answer
training under the current frozen data, wrapper, replay-v2, optimization, and
evaluation protocol?

This is not an answer-style-only comparison. Style and wrapper necessarily
co-vary: terse targets use `terse_v2`, while corrective targets use
`corrective_v1`. The latter differs from the former only by replacing `Answer
Yes or No.` with `Answer Yes or No, then briefly explain in one sentence.`.

## Registered arms

| run | target style | wrapper | frozen TRAIN pairs | replay-v2 prefix |
|---|---|---|---:|---:|
| S1 | terse | terse_v2 | 12,000 | 0 |
| S2 | terse | terse_v2 | 12,000 | 12,000 |
| S3 | corrective | corrective_v1 | 12,000 | 0 |
| S4 | corrective | corrective_v1 | 12,000 | 12,000 |

The replay prefix is the first 12,000 rows by ascending `replay_rank` from the
frozen Replay v2 self-replay artifact. S2 and S4 use the same byte-identical
derived prefix. All four arms use the complete frozen TRAIN split: 2,400 pairs
for each of five failure types. Validation is never used for training, and the
frozen TEST split is neither read nor evaluated.

The mixed arms are exactly 50/50 at the pair/example level: 12,000 repair pairs
and 12,000 replay examples. Repair pairs still contribute two forward cells,
with the existing within-pair mean loss.

## Constants

- Base: `Qwen/Qwen3-VL-8B-Instruct`, revision
  `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, Transformers `4.57.6`.
- Base precision: bf16; no QLoRA.
- LoRA: rank 32, alpha 64, dropout 0.05; language projection modules only.
- Vision encoder, visual connector, base language weights, and LM head frozen.
- Optimization: learning rate `5e-5`, cosine schedule, 3% warmup, one complete
  traversal, seed 42, and `supervise_turn_end=false`.
- Replay: frozen Replay v2 targets and nested-rank prefix; source instructions
  are preserved.
- Resume checkpoints preserve model, optimizer, scheduler, sampler, and RNG
  state. Each arm writes one midpoint and one final checkpoint; checkpoint
  cadence is operational and does not change the objective.

The only registered arm dimensions are (1) target style plus its minimally
matched wrapper and (2) absence versus presence of the fixed replay prefix.
Batch composition, update budget, and checkpoint positions are deterministic
consequences of the replay dimension and the one-epoch rule, not additional
tuned variables.

## Evaluation

Only `data/frozen/v1/val.jsonl` is evaluated.

1. **Repair:** full 1,500-pair VAL, `terse_v2`, binary logprob at the first
   generated position; overall/per-type cell and pair accuracy, decision-token
   margin, and Yes-prediction rate.
2. **Shortcut:** the same full VAL with a same-size all-black image in pixel
   space and the normal processor; cell/pair accuracy and sighted-minus-blind
   gaps overall and per type.
3. **Generation:** the already frozen 500-pair VAL subset (100 per type),
   `corrective_v1`, greedy, `max_new_tokens=128`, no stop strings or custom
   stopping; raw token IDs/text, EOS, overrun, length, slot accuracy,
   polarity-aware answer/justification agreement, and lenient unverified
   content in first-sentence and overrun regions.

The unadapted base is a reference row under the identical protocol. The exact
base VAL logprob and generation artifacts from the preregistered blind/EOS
experiments may be reused only after their hashes and protocol fields pass.

## Predictions

- **P1.** In-distribution typed accuracy may barely separate the styles. It is
  shortcut-satisfiable and is the least informative comparison.
- **P2.** Corrective training will have a larger sighted-minus-blind gap because
  the fact tokens are predictable only from the image.
- **P3.** Corrective training will dominate the generation axis: higher slot
  accuracy, much higher answer/justification agreement, and lower unverified
  content.

The result report will mark each prediction held or not held.

## Mechanical decision rule

The decision compares S4 with S2.

1. If S4 typed pair accuracy is more than 2.0 percentage points below S2,
   recommend **TERSE**.
2. Otherwise, if S4's sighted-minus-blind pair gap is at least 3.0 points above
   S2's, recommend **CORRECTIVE**.
3. Otherwise, if S4's answer/justification agreement is at least 20 points
   higher, or its lenient any-region unverified-content rate is strictly lower,
   while typed pair accuracy remains within 2.0 points, recommend
   **CORRECTIVE**. The any-region rate flags a generation when either the
   first-sentence or overrun-region lenient screen finds an unverified content
   word; the two component rates are also reported separately.
4. Otherwise recommend **CORRECTIVE** by default, because it is the only arm
   supporting the generative-transfer claim, and label accuracy inconclusive.

Any typed pair-accuracy difference within 1.0--1.5 points is reported as
**STATISTICALLY TIED**, based on the prior EOS experiment's across-seed
variability. This experiment has one seed per arm.

Retention is deliberately not measured. The decision therefore concerns
repair, grounding, and generation quality only; retention across styles remains
future work. The ratio sweep remains blocked until the user confirms this
experiment's style decision.

## Safety declarations

- No frozen TEST access.
- No external benchmark or retention evaluation.
- No changes to frozen failures, Replay v2, templates, or frozen recipes.
- No ratio sweep and no production-default change.
