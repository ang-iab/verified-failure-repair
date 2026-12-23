# Failure:replay ratio sweep — preregistration

Registered: **2026-09-07T05:12:29Z** (2026-09-06 22:12:29 PDT).
Status: preparation only; awaiting the user's go-ahead. No new training,
inference, external benchmark, or frozen TEST read has occurred for this sweep.

## Fixed design and reference reuse

All five ratios use all 12,000 frozen TRAIN pairs, 100% corrective targets,
the corrective_v1 training wrapper, renormalized decision-token weight 2.0 on
repair cells only, and no turn-end supervision. Replay uses existing Replay v2
self-replay targets selected in memory as the first N records by replay_rank.
No new replay subset files, resampling, or target generation are permitted.

Fixed: seed 42, bf16 Qwen/Qwen3-VL-8B-Instruct revision
`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, Transformers 4.57.6, LoRA rank 32,
alpha 64, dropout .05, LR 5e-5, cosine schedule, 3% warmup, one epoch;
language projections only; vision/connector/base/lm_head frozen. Existing
per-cell and per-pair loss normalization is preserved.

| Run | Replay prefix | Failure:replay ratio | Optimizer steps |
|---|---:|---|---:|
| R1 | 3,000 | 80/20 | 938 |
| R2 | 6,000 | 66.67/33.33 | 1,125 |
| R3 | 12,000 | 50/50 | 1,500, reused U2 |
| R4 | 24,000 | 33.33/66.67 | 2,250 |
| R5 | 48,000 | 20/80 | 3,750 |

The update size remains 16 objective units (one pair or one replay example).
Cumulative integer allocation apportions the two sources proportionally,
without replacement within the epoch. R1 ends with eight units; do not pad or
drop that batch. At R3, every batch is exactly U2's 8 pairs + 8 replay examples,
with the same samplers, source order, seeds, microbatch size, and loss scaling.
Non-R3 ratios require an explicit integration with the existing training loop;
do not run them through its unmodified hard-coded 50/50 path.

Total compute and step counts vary by design. Per-update loss still averages
actual objective units; this is not equalization of compute budgets. Warmup
steps and the cosine learning-rate trajectory are derived from each arm's
total steps, using the same schedule policy. Changing these derived quantities
is not an additional independently tuned hyperparameter.

R3 is U2, not an independent replicate. Reuse its adapter and complete VAL
metrics after full config/content/batch-plan equivalence checks. Include base,
S2, and S4 as recorded reference rows, never rerun them for this sweep.

## Predictions (registered before new results)

- P1. Repair accuracy is highest at low replay (R1) and declines as replay
  grows, since fewer optimizer steps are spent on repair data.
- P2. The blind-accuracy / grounding gap is WORST at low replay: with little
  clean data to anchor against, the model has more freedom to fit label
  priors in the typed distribution.
- P3. Generation quality (slot accuracy, agreement, unverified content) is
  worse at low replay, since replay is the only anchor for normal
  instruction-following.
- P4. The Week-7 pilot showed 0% replay cost 8.8 points on NaturalBench while
  50/50 recovered it, so external robustness should degrade sharply below
  the 50/50 point. This sweep cannot test that directly (no external
  benchmarks here), but R1/R2 should show the internal precursors: higher
  blind accuracy and a smaller sighted-blind gap.
- P5. The curve is flat across the middle. R3/R4/R5 should be within the
  measured 0.87-point seed spread of each other on pair accuracy.

Interpretation note for P1: the prediction above is retained as requested,
but the literal exposure mechanism is not fewer repair examples or fewer
total updates. Every arm sees exactly 12,000 repair pairs once. Increasing
replay reduces their *fraction* of training units and changes their position
on the derived learning-rate schedule; total updates increase.

Report each prediction as supported/not supported or inconclusive, showing
the measured values. P4's external claim is NOT TESTED in this experiment;
only its internal precursor can be assessed. P5 uses the max-minus-min pair
accuracy among R3/R4/R5 against 0.87 pp.

## Evaluation and selection

Frozen VAL only: full 1,500 pairs for real and pixel-space same-size ZEROED
binary-logprob evaluation under terse_v2. Compare the existing Yes/No token
IDs 9454/2753. Report cell/pair accuracy, gold margin, Yes-rate, and the
sighted-minus-blind gaps, overall and by failure type.

Generation reuses the existing 500-pair VAL subset (100 per type, selection
seed 20260827): corrective_v1, greedy, max_new_tokens 128, no stop strings or
custom stopping criteria. Preserve raw outputs and the existing slot and
polarity-aware metrics. Report slot accuracy, agreement, lenient unverified
content in first-sentence and overrun regions separately, overrun, EOS,
median/p90/max length, and generation decision accuracy.

Rank by typed pair accuracy. Label pairwise differences <=0.87 pp
**STATISTICALLY TIED**, as requested, while explicitly stating that this is
a descriptive two-seed spread heuristic, not a significance test. Report
attribute_swap separately in every table; its observed 65.33→68.00 seed
swing makes its individual ranking especially noisy.

Proposed shortcut warning for approval: flag any arm whose blind pair
accuracy is >0.87 pp higher, or whose pair gap is >0.87 pp lower, than either
adjacent replay-prefix arm. Also show the cell-level quantities. This is a
descriptive warning threshold, not a measured standard error for blind/gap.
Do not silently veto the accuracy winner; state the tradeoff and prefer a
less shortcut-prone tied arm when recommending the mix.

Plots: log replay-prefix x-axis, twin axes for typed pair accuracy and pair
gap; a separate per-type gap plot. External benchmarks are not run here;
external retention of the top candidates remains follow-up work.

## Gate and hardware

Proposed longest-first schedule: GPU4 / vlm-repair2: R5;
GPU5 / vlm-repair3: R4; GPU9 / vlm-repair4: R2 then R1.
Each arm's VAL passes follow its final checkpoint on the same assigned GPU.
Pin CUDA_VISIBLE_DEVICES; retain resumable optimizer/scheduler/sampler/RNG
state and prediction journals; tee per-run logs. Recheck availability before
launch, using >=35 GiB free and five-minute checks. No session contents may
be overwritten and no GPU reassignment may happen silently.

No launch is authorized until the user approves the preflight. No production
defaults, frozen data, replay data, adapters, templates, or recipes are changed.
