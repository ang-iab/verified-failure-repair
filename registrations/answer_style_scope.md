# Answer-style experiment scope amendment

Timestamp: 2026-09-03T15:07:58-07:00

The user reduced the experiment from four arms to the replay-matched style
comparison before either retained arm completed training or produced evaluation
results.

- Retain S2: terse_v2 + terse targets, 12,000 frozen repair pairs and the first
  12,000 replay-v2 examples by replay rank.
- Retain S4: corrective_v1 + corrective targets, with the identical repair and
  replay mix.
- Do not run S1 or S3.

The pre-registered primary comparison and decision rule already compare S4
against S2, so those thresholds are unchanged. The reduced design estimates the
style/wrapper effect at the 50/50 pair-level repair/replay mix. It no longer
estimates the replay effect within either style or the style effect without
replay; consequently, the originally requested 2x2 contrast table is out of
scope.

The first launch included S1 and S3 as queued follow-up commands, but neither
started. Removing those shell queues required restarting the still-early S2 and
S4 processes before their first checkpoints. Their partial startup artifacts
were preserved under
`outputs/answer_style_experiment/interrupted_initial_four_arm_launch_20260903T220532Z/`
and corresponding logs under
`logs/answer_style_experiment/interrupted_initial_four_arm_launch_20260903T220532Z/`.
They are excluded from analysis. Clean S2-only and S4-only runs restarted from
update zero.

All other pre-registered constraints remain unchanged: frozen VAL only for
evaluation, seed 42, 12,000 frozen TRAIN pairs, 12,000 ranked replay examples,
no frozen TEST access, no external benchmarks, no retention suite, and no ratio
sweep before the answer-style decision.
