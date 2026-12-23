# Eight-checkpoint MMBench scope and R0 relation priority

Recorded November 6, 2026, 23:25 PST / November 7, 07:25 UTC, before any
robust MMBench extraction or score. Authority: the owner's four-part scope,
order, literal-first budget and R0 dependency amendment.

This supersedes the scope and ordering portions of the November 6
[decision amendment](../../vismin_lr/ROBUST_MMBENCH_AMENDMENT_20261106.md).
Its decision rule, frozen earlier choices, scorers, prompts, decoding,
canaries, reproduction gates and all resource rules remain unchanged.

## Authorized scope and order

Run only **BASE, R3, RO42, R0, VBN42, VBNlr1e4, VBN43, VBN44**, in that order.
Require the preceding checkpoint's score before admitting the next extraction.
The other 27 prepared populations are **DEFERRED by owner**, not canceled or
failed. Preserve their manifests and completed preparation. Do not
automatically add future tuning populations to extraction. The retrospective
all-checkpoint audit also waits for authorization of its deferred inputs.

Every active extraction and its queued preparation remains behind remaining
Tier A held-out work, RP42 evaluations including its held-out evaluation, and
R0's relation probe. Existing GPU workers are not interrupted.

The robust MMBench tier still governs the pending native LR/batch decision;
report the official decision alongside and flag disagreement. The eight
authorized populations suffice for native Stage 1. Later native Stage-2
robust scores and the R3b/R3c robust seed spread required by final adoption
are outside this scope, so those decisions wait for their required inputs;
do not substitute official scores or relax their gates. Already authorized
training and non-Muse evaluation may continue at their existing priorities.

## Literal-first census

Re-read each saved prediction workbook, verify its recorded SHA-256, and
classify the entire stripped response against that item's allowed option
labels. Reproduce the existing routing manifest exactly. A response such as
`A. option text` is non-literal under the unchanged D6 rule.

All eight populations have 4,876 responses, **zero exact option-label
literals**, and 4,876 non-literals each. Therefore each needs 4,876 Muse
requests and zero literal canaries; the existing routing already implements
literal-first. Where literals exist, score them directly and send only the
seeded canary sample, capped at 200, to Muse.

At the recorded planning rate of 495.0864207867632 requests per instance-hour,
the revised scope is **39,008 requests / 78.79028460932275 instance-hours /
157.5805692186455 GPU-hours**. Each checkpoint is 9.848785576165344
instance-hours. This is the saved BASE batch-four throughput proxy, not a
measured MMBench rate; loading, gates and resource waits are additional.
The [new census and budget](BUDGET.md) records the saved source paths and hashes.
Earlier manifests and the 35-checkpoint budget remain immutable history.

## R0 relation before AMBER

Replace the scheduling dependency `R0/relation -> R0/collect` with
`R0/relation -> R0/generation`, retaining the completed training, internal
evaluation and generation prerequisites. The relation implementation needs
the registered checkpoint and relation inputs, not general-suite metrics.
Keep its own preparation, fresh reproduction, canaries, extraction and merge,
and all existing protected Tier A/RP42 dependencies.

Add `R0/muse-merge` as a prerequisite of `R0/amber/infer`. AMBER remains queued;
its scorer, collection and final reporting follow normally. Recompute the
protected dependency closure so no obsolete AMBER ancestor keeps the relation
probe blocked. Use any eligible single GPU for target inference, preserving
headroom, utilization, disk and any required saved-cache overlap check.

Commit this amendment before activating the revised queue. Verify the full
dependency graph is acyclic, deferred checkpoints cannot dispatch, active
extractions follow the exact order, R0 AMBER follows its relation merge, and
all running workers and existing scientific commands remain unchanged.
No API calls are authorized or required by this amendment.
