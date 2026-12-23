# Uniform robust MMBench and the pending native LR decision

Registered November 6, 2026, 22:32 PST / November 7, 06:32 UTC, after
official development results and before any robust MMBench extraction or score.
Authority: the owner's approval and subsequent four-part scope/priority
clarification. This amendment supersedes the native parse-bound owner hold;
it does not waive any extraction, canary, eligibility or adoption gate.

## Decision fixed before results

For the still-pending **VB-native LR/batch check**, the **robust MMBench tier
decides**. Substitute robust circular MMBench accuracy for the MMBench component
in the registered four-development-metric objective, eligibility check and
native three-seed MMBench range. The other three metrics, validation cost rule,
degenerate-output exclusions, thresholds, tie-breaks, adaptive Stage 2 grid and
adoption review rule remain as registered in `AMENDMENT_20261022.md`.
For this prospective adoption check, compute R3's MMBench seed range in the
same robust tier; the other three R3 seed ranges remain unchanged.

Publish an official-tier decision alongside each robust-tier decision. If the
eligible winner differs, show both candidates and flag the disagreement;
the robust winner governs this pending native check. A candidate lacking
required robust scores is WAITING, never implicitly eligible or discarded.
Cost-skipped/degenerate configurations remain ineligible; do not complete their
skipped target inference merely for this rescoring.

**VFR/R3's recipe and every earlier registered selection are frozen.** Do not
re-select target style, decision weight, replay size or learning rate. Recompute
their comparisons as explicitly post hoc sensitivity audits; report any case
where the robust scores would have changed an earlier registered choice.
Where an earlier choice was judgment-based rather than a mechanical winner,
report changed evidence without inventing a retrospective decision rule.
The already-recorded VB-controlled Stage-1 choice and its running Stage-2
jobs also remain fixed. No held-out, gold or frozen TEST result enters selection.

## Uniform scoring and immutable sources

Use saved, complete current-protocol MMBench-Dev-En v1.1 outputs for every
compared checkpoint and eligible tuning configuration. Preserve all official
results and source predictions byte-for-byte. Save new artifacts only under
`outputs/development_mmbench_robust/v1/`; bind every input by SHA-256.
Historical non-current decoding populations remain separately labeled and
are not substituted into current-protocol comparisons.

Use the approved D6 policy uniformly: an exact whole response, after surrounding
whitespace is stripped, matching an allowed option label is scored directly.
Every other response goes to the locked Muse extractor, including responses
that the official parser resolved. Use the existing generic choice prompt,
weights, parser, greedy decoding and token limit, batch-four serving with the
registered singleton OOM fallback, and launch blocking ON. Each checkpoint has
the seeded 200-literal canary (all literals if fewer than 200), seed 20261019.
Retain admitted placements, fresh 50/50 reproduction per model load, canary
failure halts and PARSE_FAIL handling. NONE remains incorrect.

Keep the pinned circular group aggregation and saved decontamination exclusions.
Report full and decontaminated views, official and robust scores, unresolved/NONE
rates and cap rates with the available token provenance. Do not rerun target
inference or recalculate exclusion identities. Paired external intervals retain
the registered shared-cluster resampling, seed 20261014, 2,000 replicates.

## Order and protected work

First: VBN42 and its LR candidates, plus VBN43/44 as required to compute the
native eligibility range. Then: BASE, R3, RO42 and R0. Then remaining compared
checkpoints and eligible tuning points; R3b/c precede a native adoption decision
that needs their robust seed spread. Newly completed eligible native Stage-2
points enter the first group by the same rule, without using their results to
prioritize candidates. Publish per-checkpoint request counts and estimated
Muse instance-hours, and the total, **before launching this work**.

Neither new MMBench rescoring nor RO42 AMBER may delay remaining Tier A held-out
work (including MI42, S4 and robust extraction), any remaining RP42 evaluation,
or R0's VisMin relation probe. These are protected queue dependencies, not merely
numerical priority preferences. Existing workers continue. RO42 AMBER is released
from its explicit owner pause, but starts only with validated saved rows on an
eligible GPU that none of this protected work is waiting for. Preserve its
cross-GPU overlap requirement, measured headroom plus five percent, and all
other admission rules. If readiness cannot prove non-interference, WAIT.

## State at registration

Only the controlled Stage-1 selection artifact exists in
`outputs/vismin_lr/v2/selection/`; it selected `VBClr1e4`. Native Stage 1 remains
unselected under the previous parse-bound hold. No robust MMBench score exists.
RO42 AMBER's paused prefix contains 170 saved rows; validate and bind that
prefix before allowing continuation. The resident Muse worker is processing
MI42 held-out outputs; it is not interrupted by this amendment.

Scheduling clarification, November 6, 22:38 PST: the older broad R0 Muse
barrier includes every RO42 stage, including its paused AMBER. The owner's
new R0-before-RO42-AMBER priority supersedes that scheduling edge. Remove
only RO42 stage dependencies from R0's relation-extraction shards, retaining
their own target-inference preparation, Tier A and RP42 prerequisites. Gate
new MMBench extraction and RO42 AMBER behind the protected work and its
ancestors. This avoids a cycle without changing a scientific dependency,
input, inference protocol or scorer. Publish and test the resulting DAG.
