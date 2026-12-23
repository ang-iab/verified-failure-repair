# VisMin learning-rate and effective-batch amendment

Registered: 2026-10-22 21:30 PDT, before any VisMin tuning training or own-format
validation result. The original seven same-recipe/sensitivity trainings and
their internal results already exist. No new LR or batch result exists.
This supersedes the smaller LR-check registration without changing it in place.

The owner's consolidated instruction requires the R3 session's tuning protocol.
Its committed [registration](../hp_sweep/v1/PREREGISTRATION.md) selects on FULL
development benchmarks. Therefore this amendment changes the earlier proposed
decontaminated-view selection to FULL; both views remain reported. No held-out
benchmark, frozen TEST, or gold result enters tuning.

Independently for controlled (decision weight 2) and native (uniform weighting):
Stage 1 uses seed 42, batch 8 repair units + 8 replay rows, and LR 1e-5, 2e-5,
1e-4, 2e-4, with the existing 5e-5 checkpoint reused as reference. Stage 2 follows
automatically after Stage-1 selection: batches 16+16 and 32+32, each at the
selected eligible Stage-1 LR and twice that LR. Budgets are 1,500, 750 and 375
updates respectively; every run sees the same 12,000 repair units and 12,000
replay rows once. Preserve microbatch sizes, data order/seed, loss composition,
LoRA settings, native/corrective formats, and all other scientific settings.
Use final checkpoints only. Quarter-epoch resumable saves follow the R3 sweep.

Reuse the built, disjoint own-format validation: 2,000 edits, 2,000 controlled
units / 4,000 native units. Its unit accuracy is the validation eligibility
metric. Typed frozen-VAL sighted/ZEROED and the existing generation slice are
report-only diagnostics; do not select on their performance.

Cost rule: if own-format validation is lower than the arm's original reference
by more than 1.33 pp, mark the point ineligible and skip its four development
benchmarks. Report its internal diagnostics; missing external metrics stay
missing. This rule is applied uniformly before any new VisMin tuning results.

For other points, objective is the arithmetic mean of four FULL development
headline deltas versus that arm's 5e-5 seed-42 checkpoint: MMBench circular,
NaturalBench group, HallusionBench qAcc and RePOPE macro F1. Eligibility also
requires absolute RePOPE macro Yes-rate change <=2 pp, and each headline delta
>= -max(1 pp, the arm's own three-seed full-view range for that metric).
Use unrounded values. Missing arm-specific seed spreads prevent selection,
not training/validation of Stage 1. AMBER is excluded from selection and need
not finish before complete, sanity-validated four-metric artifacts are used.

Ties prefer the original reference, then lower LR, then smaller batch, then
stable run ID, matching R3. Stage 2 is preregistered adaptive work, not a further
owner approval gate. After both stages, if the selected point's objective
exceeds the mean four-metric R3 external seed range, report and wait before
tuned seeds 43/44 or any full tuned suite. Same-recipe results remain separate.

This session has four shared GPU slots; training is always single-GPU and
queued behind the existing campaign. Muse and approved held-out BASE smoke
also consume these slots. No model evaluation on the held-out set may tune a
config. All new tuning artifacts go to `outputs/vismin_lr/v2`; v1 data/configs
and registrations remain intact.
