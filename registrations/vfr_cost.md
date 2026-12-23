# R3 sweep: owner cost rule and infrastructure recovery

Registered amendment: 2026-10-22 21:08 PDT (2026-10-23 04:08 UTC).
The original committed PREREGISTRATION.md and protocol lock remain unchanged.
This amendment implements the owner's consolidated instructions, not a
retrospective change to an evaluation protocol or any recorded score.

## Evidence already available when amended

LR1e5 and LR2e5 had finished 1,500-update seed-42 training. LR1e5 alone had
completed internal evaluation: VAL pair accuracy 75.00%, versus reference
82.80% (delta -7.80 percentage points). Its first development-launch attempt
failed during configuration validation before model inference. No new sweep
external result existed. LR2e5 had no internal results yet; LR1e4/LR2e4 and
all batch-size arms were unstarted. Sources are the unchanged completed.json
files, internal/LR1e5.json and failed launch receipt under outputs/hp_sweep/v1.

## Cost rule (owner decision after the above internal result)

An arm with VAL pair accuracy below reference minus 1.33 pp is ineligible and
skips all four development benchmarks. Internal sighted/ZEROED evaluation and
report-only generation still run for every arm. Apply this identically to
every learning rate, batch and conditional replication, using unrounded values.
Missing external metrics remain missing, never imputed as zero. A cost-skipped
arm counts as finished for scheduling but cannot win selection. LR1e5's failed
development launch is cancelled and will not be retried; its old receipt/log
are preserved, and a separate cancellation artifact records the decision.

The objective, external guardrails, seed-spread wait, selection and adoption
rules do not change. If a conditional seed replication is cost-excluded, the
required three-seed external mean cannot be established; retain the reference
and report the missing evidence, without substituting another configuration.

## Infrastructure-only correction

The isolated hp_sweep_v1 validator accepts any nonempty, duplicate-free integer
subset of this session's allowed physical GPUs: 1, 2, 3, 4, 5, 7, 9. Runtime
selection verifies NVIDIA RTX 6000 Ada Generation hardware. GPUs 0, 6 and 8
remain forbidden; at most two GPUs concurrently, no Muse, no preemption.
Only the private copy passed to the legacy validator normalizes its historical
allowlist. Runtime configuration/provenance retain the restricted allowlist
and actual physical device. Predictive-config equality and adapter hashes
are still checked. No shared validator, scorer, prompt, decoding parameter,
model/dataset pin or recorded result is edited.

An additive recovery lock records old/new hashes of the four isolated sweep
entrypoints and hashes this amendment. All other original lock entries must
still match. The old lock, checkpoints, raw predictions and annotations remain
intact. Memory waits continue polling every 300 seconds. Infrastructure faults
may be repaired without further approval only if no protocol/result changes;
scientific gate failures, corrupted work and CUDA assertions still require
owner review. Never pull or alter the parallel session's files.

## Reporting additions

The single sweep table includes both ZEROED accuracies, generation diagnostics,
eligibility and selection/adoption state. Four LR panels report VAL pair
accuracy, sighted-minus-ZEROED pair gap, development objective and RePOPE
Yes-rate. Skipped metrics are omitted. ROOT documents remain owner-managed.
