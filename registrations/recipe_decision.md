# HP-sweep adoption decision: KEEP_REFERENCE

Recorded: 2026-11-02T05:46:32Z (2026-11-01 21:46:32 PST).
Repository revision inspected: `f0131c1acbc760af66ecd43961b3b4548b3fc3e5`.

## Outcome

Keep R3: **learning rate 5e-5, effective batch 8 repair pairs + 8 replay rows per optimizer update**.

The best eligible sweep configuration is `LR1e4` (learning rate 1e-4, batch 8+8),
but its seed-42 objective of **+0.3923294483770512 pp** does not exceed the registered
adoption threshold of **0.8182380006529115 pp**. It falls short by
**0.42590855227586033 pp**. Selection of an eligible leader is not adoption.

The first adoption gate fails, so the candidate's three-seed confirmation gate is
**not reached**, not failed. No adoption seeds were launched or newly scheduled.
The owner's latest instruction also requires review before any such launch.
No production settings were changed. The draft recipe remains R3.

This is a fresh CPU-only application of the registered functions to the completed
recorded scores. It reproduces the `KEEP_REFERENCE` decision already present in
the October 31 immutable sweep snapshot; it does not revise scores or thresholds.

## R3 seed spread used

Spread means **maximum minus minimum across training seeds 42, 43, and 44**,
not standard deviation or a confidence interval. Scores are FULL-benchmark
percentages; ranges and allowed drops are percentage points.

| Development headline | R3 seed 42 | R3b seed 43 | R3c seed 44 | Three-seed range | Allowed decrease for eligibility |
|---|---:|---:|---:|---:|---:|
| MMBench circular accuracy | 84.055728 | 83.900929 | 83.900929 | 0.154799 | 1.000000 |
| NaturalBench group accuracy | 39.894737 | 38.473684 | 39.473684 | 1.421053 | 1.421053 |
| HallusionBench qAcc | 41.538462 | 41.978022 | 42.637363 | 1.098901 | 1.098901 |
| RePOPE macro F1 | 93.015375 | 92.417175 | 92.633110 | 0.598200 | 1.000000 |

Source: [completed R3 seed-spread artifact](../../../outputs/seed_replication/v3_objective_spread/spreads.json),
also independently bound in the [immutable HP snapshot](../../../outputs/hp_sweep/v1/reports/1368dae39fb116580bb72b8668761e68045b7ab479eaa853b9d592b5c70c3ea8.json).
Eligibility uses `max(1.0, range)` for each headline metric.

The exact adoption threshold is the mean of those four ranges:

```text
(0.15479876160991068 + 1.4210526315789451
 + 1.098901098901095 + 0.5981995105216953) / 4
 = 0.8182380006529115 percentage points
```

RePOPE macro Yes-rate is a separate guardrail, not a fifth objective metric.
Its three seed values are 43.579395991349514%, 43.3225867306566%, and
43.81358846739962% (range 0.4910017367430157 pp). The registered Yes-rate
tolerance remains **+/-2.0 pp**; its observed range does not enter the adoption
threshold. AMBER is excluded entirely from selection and adoption.

## Selected candidate: eligibility and objective

Every difference below is `LR1e4 minus R3 seed 42`. All checks use unrounded
recorded values; displayed values are rounded only for reading.

| Check | R3 | LR1e4 | Delta pp | Requirement | Result |
|---|---:|---:|---:|---|---|
| VAL pair accuracy | 82.800000 | 82.600000 | -0.200000 | Delta >= -1.33 | PASS |
| RePOPE macro Yes-rate | 43.579396 | 44.253369 | +0.673973 | Absolute delta <= 2.0 | PASS |
| MMBench circular | 84.055728 | 83.823529 | -0.232198 | Delta >= -1.000000 | PASS |
| NaturalBench group | 39.894737 | 39.210526 | -0.684211 | Delta >= -1.421053 | PASS |
| HallusionBench qAcc | 41.538462 | 44.615385 | +3.076923 | Delta >= -1.098901 | PASS |
| RePOPE macro F1 | 93.015375 | 92.424178 | -0.591197 | Delta >= -1.000000 | PASS |
| Mean of four headline deltas | 0.000000 | +0.392329 | +0.392329 | Strictly > 0.818238 to trigger confirmation | FAIL |

Source: [immutable HP snapshot, rows R3 and LR1e4](../../../outputs/hp_sweep/v1/reports/1368dae39fb116580bb72b8668761e68045b7ab479eaa853b9d592b5c70c3ea8.json).
The objective is the unweighted mean of the four external headline deltas, not
the mean of all six guardrail rows. The HallusionBench gain offsets small
declines on the other three benchmarks but does not clear the registered noise
threshold.

## All configurations after the final seed-spread recheck

All candidate rows use one training seed, 42. The R3 spread calculation above
uses three seeds. A missing objective is not zero: development evaluation was
skipped for the two VAL-cost-rule failures.

| Run | Learning rate | Effective batch, repair+replay | Updates | Objective pp | Eligible | Reason if ineligible |
|---|---:|---:|---:|---:|---|---|
| R3 reference | 5e-5 | 8+8 | 1,500 | 0.000000 | Yes | -- |
| LR1e5 | 1e-5 | 8+8 | 1,500 | Not evaluated | No | VAL pair delta -7.800000 pp |
| LR2e5 | 2e-5 | 8+8 | 1,500 | Not evaluated | No | VAL pair delta -2.866667 pp |
| LR1e4 | 1e-4 | 8+8 | 1,500 | +0.392329 | Yes; selected | -- |
| LR2e4 | 2e-4 | 8+8 | 1,500 | -1.790498 | No | All four external headline guards |
| B16x1 | 1e-4 | 16+16 | 750 | +0.014406 | Yes | -- |
| B16x2 | 2e-4 | 16+16 | 750 | +0.201645 | Yes | -- |
| B32x1 | 1e-4 | 32+32 | 375 | +0.286941 | Yes | -- |
| B32x2 | 2e-4 | 32+32 | 375 | -0.040424 | No | MMBench circular guard |

Source: [immutable HP snapshot](../../../outputs/hp_sweep/v1/reports/1368dae39fb116580bb72b8668761e68045b7ab479eaa853b9d592b5c70c3ea8.json).
Both stages are complete. Final R3 seed spreads leave the provisional Stage-1
leader unchanged, so no extra Stage-2 configurations are required.

The [paper-ready wrap-up](../wrapup_v2/RESULTS.md) retains every per-benchmark
delta, generation metric source, grounding-gap comparison, and the four-panel
figure covering all effective batch sizes. LR1e4's sighted-minus-ZEROED pair
gap is 31.933333 pp versus R3 seed 42's 34.466667 pp and R3's three-seed range
34.466667--37.933333 pp. This is a report-only diagnostic, **not a new adoption
gate**. These are development-set results, not held-out evidence, and the
empirical seed ranges are not external statistical-significance thresholds.

## Provenance and checks

The [registration](../v1/PREREGISTRATION.md), the recorded cost rule, and the
provisional-selection amendment are unchanged. The pure functions
`eligibility`, `objective`, `select`, and `adoption` in
`scripts/hp_sweep/common.py`, plus `decisions(..., advance=False)` in
`scripts/hp_sweep/report.py`, were applied to saved artifacts. No dispatcher or
launch-enabled reporting entry point was invoked.

Source integrity: **80 source files matched their recorded SHA-256 values
directly; one historical score container was verified by exact reconstruction**.
R3b's `official_scores_partial.json` was removed by the existing scorer when
AMBER completed and `official_scores.json` became complete. Taking only the
RePOPE and HallusionBench entries from that complete container and serializing
them with the scorer's original format reproduces the historical partial
file's exact SHA-256:
`3544acb47d4a9225d0e804801f6fba9b86657d4e9163dd133edf152ebe765f4d`.
Both entries also equal their individual official-score sidecars. Thus this
is a container lifecycle change, not development-score drift. The final
container's SHA-256 is
`5220eb7e17f35d8355d46366e7d10182399c858768bd261e11bd38a3ccc9b31e`.
No files were restored, overwritten, or rescored for this check.

Input hashes, exact numbers, and the decision are also recorded in the
[machine-readable decision receipt](../../../outputs/hp_sweep/adoption_v1/decision_20261101.json).

Tests: **8 passed, 25 deselected**, covering eligibility boundaries, strict
adoption inequality, required three-seed confirmation, cost exclusion, and
provisional/final selection:

```bash
CUDA_VISIBLE_DEVICES='' .venv/vlmevalkit/bin/python -m pytest -q \
  tests/test_hp_sweep.py tests/test_hp_sweep_policy_20261025.py \
  -k 'missing_spreads or eligibility or selection or adoption or stage2_and_replication or cost_rule or spread_recheck'
```

No training, model inference, benchmark rerun, or adoption-seed launch occurred.
Gold data/results, frozen failure TEST, and held-out benchmark results were not
read or used for this decision. README.md, RESEARCH_PLAN.md, production recipes,
and the ongoing gold evaluation were left untouched.
