# Decision-token upweighting extension: preregistration

Registered at: `2026-09-05T01:44:01-07:00`.
Git commit before extension preparation: `2a89bc42a45758a15a77abba4898beca87dd9dd9`.
Status: registered before U6, U8, or U4b training/evaluation; launch requires
the user's go-ahead after the preflight report.

## Registered intervention and runs

Run U6 (weight 6, seed 42), U8 (weight 8, seed 42), then U4b (weight 4,
seed 43) sequentially on GPU 9, tmux `vlm-repair4`, with explicit
`CUDA_VISIBLE_DEVICES=9`. Recheck GPU occupancy and session availability before
launch. Do not displace unrelated jobs or choose another GPU.

Resolve each configuration directly from the recorded S4 config. Only
`objective.decision_token_weight` may differ for U6/U8; U4b may additionally
change `runtime.seed` from 42 to 43. All other fields must compare equal,
including inactive reference seeds. Store output paths and the strict GPU-9
launch restriction outside the resolved training config, as in U2/U4.

The inherited protocol is all 12,000 frozen training pairs, Replay v2 ranks
1–12,000, 100% corrective targets with `corrective_v1`, no supervised turn-end
token, bf16 LoRA rank 32/alpha 64/dropout 0.05, LR 5e-5, cosine scheduler,
3% warmup, one epoch/1,500 updates, eight repair pairs and eight replay examples
per update with 0.5/0.5 objective weights. Only language projection LoRA
parameters train; vision, connector, base weights and LM head remain frozen.
The base revision remains
`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`.

Use the existing repair-only renormalized weighting: first supervised token
must be Yes (9454) or No (2753), identified by position. Its token weight is
`w*n/(w+n-1)`; other supervised tokens have weight `n/(w+n-1)`. Weights sum to
`n`, then divide the weighted loss sum by `n`. This changes the allocation
within each cell while holding its total loss weight fixed. Replay remains
unweighted. Production default remains 1.0. Terse one-token loss and gradients
must be bit-identical at every registered weight.

Report decision share `w/(w+mean(n)-1)` at the measured mean corrective cell
length, plus the mean of per-cell shares as a separate diagnostic. Report W3
`1+(w-1)/n`, both at the mean length and averaged over cells, without training
that unrenormalized variant.

## Recorded references (reused, never rerun)

| Run | Pair accuracy % | Margin | Slot % | Agreement % | Unverified % | Overrun % | Attribute-swap pair % |
|---|---:|---:|---:|---:|---:|---:|---:|
| S2 | 84.00 | 4.77 | 82.62 | 21.80 | 41.90 | 17.80 | 69.00 |
| S4 | 80.53 | 3.38 | 96.38 | 84.70 | 14.00 | 0.00 | 60.67 |
| U2 | 82.80 | 3.65 | 96.64 | 85.60 | 15.30 | 0.00 | 65.67 |
| U4 | 83.73 | 3.89 | 96.76 | 86.20 | 16.00 | 0.00 | 65.33 |

Reuse full-precision recorded metrics for decisions, rounding only for display.

## Frozen VAL evaluation

Use precisely the existing U2/U4 evaluator and scoring functions:

- Repair: all 1,500 frozen VAL pairs, `terse_v2`, binary logprob; cell/pair
  accuracy, gold-vs-other decision margin, and Yes rate overall and per type.
- Shortcut: same pairs, pixel-space black images with source dimensions;
  blind cell/pair accuracy and sighted-minus-blind gaps overall and per type.
- Generation (co-primary): the same existing 500 VAL pairs, 100 per type,
  `corrective_v1`, greedy generation, max 128 new tokens, no stop strings.
  Retain raw outputs; score slot accuracy, polarity-aware answer/justification
  agreement, lenient unverified content in first-sentence and overrun regions
  separately, overrun, EOS emission, median/p90/max tokens and generation
  decision accuracy.

Report attribute_swap separately alongside all aggregate outcome tables.
Do not open or evaluate frozen TEST or start the ratio sweep. No source data,
replay, templates, frozen recipes or previous outputs may be modified.

## Predictions (registered before new results)

- P1: Margin rises monotonically: U4 3.89 < U6 < U8, with smaller increments
  than the S4-to-U4 increase of approximately 0.51.
- P2: Pair gains flatten: U8 minus U4 is smaller than U4 minus U2 (0.93 pp).
- P3: Unverified content continues rising: S4 14.00 < U2 15.30 < U4 16.00
  < U6 < U8, and is the first grounding metric to degrade materially.
- P4: Slot accuracy and agreement hold longer but may decline at 8x as fact
  token share falls. Use the measured length diagnostics, not an assumed 12.
- P5: U4b pair accuracy lies within 1.5 points of U4 (83.73%).

## Mechanical decision rule

Let BEST initially be the highest pair-accuracy run among U2, U4, U4b, U6,
U8. Apply D3's exclusion regardless of accuracy before recommending a weight.

- D1: If BEST exceeds U4 by strictly more than 1.5 pp, agreement is strictly
  above 70%, slot accuracy strictly above 90%, and unverified content strictly
  below 20%, recommend that weight.
- D2: Otherwise, if no run exceeds U4 by more than 1.5 pp, declare SATURATED
  and recommend 4x; note that 2x is the more conservative grounding choice.
  The earlier U2/U4 tie used the assumed band; the new comparison must use D4
  and must explicitly report if its tie classification changes.
- D3: If any run has unverified content above 20%, agreement below 70%, or
  slot accuracy below 90%, mark its weight PAST THE KNEE and exclude it.
  These thresholds apply to aggregate metrics; the attribute table remains a
  separately reported diagnostic. A failed replication excludes its weight.
- D4: The measured tie threshold is the absolute U4–U4b pair-accuracy
  difference in percentage points. Report every pairwise comparison among all
  seven rows as TIED when its absolute difference is at most this threshold,
  otherwise SEPARATED. This is a descriptive two-seed threshold, not a
  statistical significance test. Report the U4/U4b values and their spread.

If the strict rules leave an uncovered boundary or contradictory recommendation
(for example all improving weights fail D3), report that outcome rather than
inventing an additional selection rule.

## Outputs after approval and completion

Seven-row summary in S2/S4/U2/U4/U4b/U6/U8 order, per-type table, combined raw
generations, per-run logs, input SHA-256 registry and DECISION.md under the
requested `decision_upweight_ext` paths. Plot weights 1/2/4/6/8 against pair
accuracy and unverified content on twin axes, using S4 for corrective 1x and
displaying U4b as a distinct 4x replicate. Display S2 as a labeled terse
reference, not a corrective 1x observation. No result rows or curve are
fabricated during preflight.
