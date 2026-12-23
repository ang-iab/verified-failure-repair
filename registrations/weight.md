# Decision-Token Upweighting Probe: Preregistration

Registered at: `2026-09-04T00:02:49-07:00`

Git commit before implementation: `de91e79348c8ee8749a0d4aedfc49b762f7ee651`

Status: **frozen before U2/U4 training or evaluation results**.

## Question

Test whether reallocating corrective-target loss toward the first supervised
binary decision token recovers the 3.47-point typed pair-accuracy loss from S4
to S2 without discarding S4's grounded-generation advantage.

Generation is co-primary. An apparent binary-accuracy gain that comes from
starving the later fact tokens is a substantive tradeoff, not a successful
guardrail pass.

## Frozen comparison rows

S2 and S4 will not be rerun. Their completed answer-style metrics are reused.

| run | target/replay | pair accuracy (%) | margin | slot accuracy (%) | agreement (%) | unverified (%) | overrun (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| S2 | terse + replay | 84.00 | 4.77 | 82.62 | 21.80 | 41.90 | 17.80 |
| S4 | corrective + replay | 80.53 | 3.38 | 96.38 | 84.70 | 14.00 | 0.00 |

Attribute-swap pair accuracy is 69.00% for S2 and 60.67% for S4, an
8.33-point S4 regression that will be reported separately.

## Registered runs

- U2: corrective + Replay v2 prefix, `decision_token_weight: 2.0`.
- U4: corrective + Replay v2 prefix, `decision_token_weight: 4.0`.

Both runs use seed 42 and must resolve identically to S4 except for
`objective.decision_token_weight`. The inherited protocol is:

- Qwen/Qwen3-VL-8B-Instruct revision
  `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, bf16;
- all 12,000 frozen TRAIN pairs, 2,400 per failure type;
- Replay v2 ranks 1–12,000, with the same 50/50 pair-level objective as S4;
- `corrective_v1`, 100% corrective targets, and
  `supervise_turn_end: false`;
- language-projection LoRA only: rank 32, alpha 64, dropout 0.05;
- learning rate 5e-5, cosine schedule, 3% warmup, zero weight decay,
  maximum gradient norm 1.0, and 1,500 updates/one repair epoch;
- vision encoder, visual connector, base language model, and LM head frozen;
- eight repair pairs and eight replay examples per optimizer update, with
  repair/replay objective weights 0.5/0.5.

U2 then U4 will run sequentially on physical GPU 3 in tmux session
`vlm-repair4`, always with `CUDA_VISIBLE_DEVICES=3`. Runs are resumable and
completed matching outputs are never overwritten.

## Weighting intervention

The intervention applies to repair cells only. The first supervised target
position must contain token ID 9454 (`Yes`) or 2753 (`No`); any other ID aborts
the run. Replay examples retain the original unweighted per-example mean CE.

For a repair cell with `n` supervised tokens and registered weight `w`, the
decision-token weight is `w*n/(w+n-1)` and every later fact-token weight is
`n/(w+n-1)`. Thus the weights sum to `n`, and the cell loss remains normalized
by `n`. The intervention changes where gradient is allocated inside a cell,
not the cell's total loss weight. A one-token terse cell receives weight 1.0
for every `w`, so the intervention is an exact no-op for terse targets.

The unrenormalized variant is diagnostic only and will not be trained.

## Frozen evaluation protocol

Only frozen VAL is eligible. Frozen TEST must not be opened, read, scored, or
named by a runtime data loader.

- Repair: all 1,500 VAL pairs under `terse_v2`, complete-string binary
  logprob scoring; typed cell/pair accuracy, decision margin, and Yes rate.
- Shortcut: the existing blind harness with a pixel-space black image;
  blind cell/pair accuracy and sighted-minus-blind gaps, overall and by type.
- Generation: the existing 500-pair stratified VAL subset (100/type),
  `corrective_v1`, greedy decoding, 128 new-token maximum, no stop strings,
  and raw output retention. Metrics are slot accuracy, polarity-aware
  answer/justification agreement, first-sentence and overrun-region lenient
  unverified-content rates, overrun, EOS emission, output-token distribution,
  and generation decision accuracy.

## Predictions

- P1: Decision margin rises monotonically: S4 3.38 < U2 < U4.
- P2: Pair accuracy rises from S4's 80.53% toward S2's 84.00%.
- P3: Generation quality degrades as weight rises because renormalization
  reallocates weight away from fact tokens; the exchange rate is the result.
- P4: U4 may overshoot, with flattened accuracy gains and a sharper fall in
  slot accuracy or agreement.

## Mechanical decision rule

`BEST` is whichever of U2/U4 has higher typed pair accuracy.

- D1: If BEST is within 1.5 points of S2's 84.00%, agreement is above 70%,
  and slot accuracy is above 90%, recommend corrective targets with that
  upweighting value.
- D2: Otherwise, if BEST improves over S4 by more than 1.5 points but
  agreement falls below 70% or slot accuracy below 90%, report a real
  accuracy/grounding tradeoff, recommend no upweighting, and quantify the
  exchange rate.
- D3: If neither U2 nor U4 improves over S4 by more than 1.5 points, reject
  uniform decision-gradient dilution as the explanation and investigate
  type-specific causes, especially attribute swap.
- D4: Differences within the prior 1.0–1.5-point across-seed band are marked
  tied because this probe uses one seed.

No ratio sweep, training-data modification, recipe modification, external
benchmark, or TEST evaluation is part of this probe.
