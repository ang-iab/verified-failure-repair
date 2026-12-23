# R3 learning-rate and effective-batch sweep v1

Registered: 2026-10-21 16:08 PDT. Owner-authorized before any new sweep training.

## Scope and reference

This explicitly uses external DEVELOPMENT benchmarks for hyperparameter selection.
It is not a held-out external evaluation. Selection uses FULL MMBench-Dev-En v1.1
circular accuracy, NaturalBench group accuracy, HallusionBench qAcc, and RePOPE
macro F1. RePOPE macro Yes-rate and frozen VAL pair accuracy are guardrails;
VAL sighted-minus-ZEROED gap is reported. Generation is report-only.
AMBER is excluded from selection and from regular sweep execution. Final-checkpoint
AMBER/other evaluations wait for owner review; existing R3 AMBER remains reusable.
Never open frozen failure TEST, gold examples, or proposed held-out benchmarks.

Reference R3 is the existing U2 seed-42 adapter, LR 5e-5, eight repair pairs
and eight replay rows per optimizer update, 1,500 updates. Reuse its recorded
scores; do not retrain it. Repair is frozen TRAIN (12,000 pairs); replay is
the unchanged first 12,000 replay-v2 ranks, using U2's archived exact prefix.
All repair targets are corrective/corrective_v1, decision-token weight 2.0
renormalized repair-only, no turn-end supervision. LoRA rank 32, alpha 64,
dropout .05, bf16, language projections only, cosine, 3% warmup, one epoch.
The base/tokenizer revision is 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b,
Transformers 4.57.6. No recipe/data/template/adapter is changed in place.

## Runs and controls

Stage 1: seed 42, batch 8+8, LR 1e-5, 2e-5, 1e-4, 2e-4, in that order;
the reused 5e-5 reference participates in selection. Stage 2 follows
automatically: batch 16+16 (750 updates) and 32+32 (375 updates), each at the
best eligible Stage-1 LR and twice that LR. Larger batches retain the existing
microbatch sizes and accumulate gradients; no multi-GPU training. Exactly
12,000 repair pairs and 12,000 replay rows are presented per run. Only LR,
effective batch, and its derived update budget may change scientifically.
Output paths and GPU safety metadata are operational differences. Seed changes
only for the explicitly conditional replication below. Checkpoint saves use
quarter-epoch boundaries for safe resume, final checkpoint only for evaluation;
this does not change the optimizer trajectory or select an intermediate model.

All evaluation reuses existing pinned scorers/native prompts, bf16, greedy,
inference seed 42. Internal decision evaluation is terse_v2; generation is the
existing 500-VAL-pair slice, corrective_v1, greedy 128 tokens, no stop strings.
General-suite caps and extraction are unchanged. VLMEvalKit:
aec2f4e90d0b6a8c75384c8b55c1a0a81dd76fdd; HallusionBench:
744007c232c292942c7f80eb61edb2465482da31; RePOPE:
bcf22e5690d587cce34e1728af3efdcfaf747d29. No Muse or paid judge.
Retain the existing general-suite below-random sanity checks; a failed check
halts that scientific run for diagnosis, not silently dropping the metric.

## Mechanical selection and adoption

All differences are percentage points, using unrounded recorded metrics.
Objective = mean of the four external headline deltas against R3 seed 42.
Eligibility requires VAL pair delta >= -1.33; absolute RePOPE macro Yes-rate
delta <= 2.0; and each external headline delta >= -max(1.0, R3's observed
three-seed max-minus-min spread for that exact metric on FULL benchmarks).
Select the eligible configuration with highest objective. Exact numeric ties
prefer the reference, then lower LR, then smaller batch, then stable run ID.
No statistical significance is inferred from this deterministic tie-break.

Use existing R3 internal seeds 42/43/44 and the parallel session's recorded
external seed replications. Never estimate external spreads from internal
spread. If any required external seed metric is missing, report PENDING and
wait for it before Stage-1 selection/Stage-2 launch or adoption; Stage-1 runs
may proceed. This avoids selecting with provisional eligibility thresholds.
AMBER completion is not required to use completed, validated four-metric
seed artifacts; bind each reused source hash and require its sanity pass.

If the selected seed-42 objective exceeds the mean of the four R3 external
seed spreads, train that SAME selected config at seeds 43 and 44 and evaluate
on the same development set (generation remains report-only). Recommend
adoption only if its three-seed mean objective also exceeds that threshold.
Otherwise retain LR 5e-5 / batch 8 and report robustness evidence. Never choose
a different candidate after replication. Report each replication's eligibility
descriptively; do not invent additional adoption gates. No automatic edit to
production settings, root documents, or frozen recipes. Stop after reporting
for owner review before further evaluation.

## Coordination and persistence

At most TWO GPUs, selected by current memory and low activity; NEVER 0, 6, 8.
Use the shared advisory GPU locks without changing their contents. One model
per GPU; no preemption. Recheck before each stage. Initial thresholds: training
42 GiB free; inference 35 GiB free; utilization <=10%. Poll every 300 seconds.
No-memory conditions are WAITING, not failures. Retry CUDA out-of-memory on
the same saved protocol after memory is available; do not reduce batch/caps.
Other errors halt for diagnosis. Resuming training restores checkpoint optimizer,
sampler, scheduler, RNG and validates recovered metric rows. Predictions resume
using existing identity/signature-checked runners. Pin the first external GPU
per run because its native prediction-cache identity includes GPU metadata.

All new artifacts/logs live under outputs/hp_sweep/v1; reports here. No edits
to README.md or RESEARCH_PLAN.md. The earlier Sheet A/gold review awaits owner
labels; this queue does not load a backbone probe or any other GPU workload.

## Reports

Record source/config/code hashes, resolved config diffs, adapter hashes,
examples/updates, elapsed time, every run's internal/individual external/
generation metrics, objective, eligibility, selection and adoption. Plot
objective and RePOPE Yes-rate versus LR by effective batch. Seed count is one
unless conditional replication is actually completed. External development
selection must be disclosed in any later paper table.
