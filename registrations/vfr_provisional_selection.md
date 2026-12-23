# Unresolved scoring, provisional Stage 2, and launch priority

Owner authorization recorded: 2026-10-25 14:10 PDT (21:10 UTC).
This is an additive amendment; original registrations and results are preserved.

## Information already available

All four Stage-1 runs had finished training, internal VAL, and generation.
LR1e5/LR2e5 failed the registered VAL cost guard. LR1e4 had completed MMBench,
NaturalBench, and HallusionBench; its RePOPE inference had not started.
LR2e4 had completed all development inference, but RePOPE scoring rejected
four Unknown responses out of 8,185. The separate parse audit also recorded
124/4,876 unresolved LR2e4 MMBench responses, above the new two-percent limit.
No Stage-2 run had been registered or launched. External R3 seed spreads were
not yet complete. These observations precede the changed policy, not predictions.

## Unresolved outputs

Keep every locked extractor unchanged. Unknown is incorrect, never a correct
negative. For RePOPE positive-class metrics, Unknown is not-yes: a gold-Yes
Unknown contributes FN; a gold-No Unknown contributes neither TP nor FP nor
correct TN. Accuracy is correct divided by the complete population. Yes-rate
includes Unknown in the denominator but never the numerator. Preserve the
official metric definitions and record the small accounting extension explicitly.
Prior results are not overwritten or rescored in place.

For each development benchmark/checkpoint record unresolved counts. A rate
strictly greater than 2% causes diagnosis and a halt of the HP sweep and its
dependent stages only; smaller rates do not halt. Exactly 2% is permitted.
Historical accepted reference scores remain provenance; historical flags are
reported, not grounds to rewrite them. New LR2e4 MMBench requires owner review
under this rule, independently of its now-scoreable RePOPE outputs.

## Provisional Stage 2

After every non-cost-excluded Stage-1 config has completed development scoring
and all applicable gates clear, select the best eligible LR using a 1.0-pp
per-metric floor when the actual R3 external ranges are unavailable. The VAL
and Yes-rate guards and the four-metric objective are unchanged. Start batch
16+16 and 32+32 at that LR and twice it. Include the existing R3 reference.

Record provisional selection separately. When the true spreads arrive,
recheck Stage-1 eligibility and selection. If its winning LR changes, add
missing batch/LR combinations; preserve all provisional runs, configs and
results. Do not reuse a run ID for different hyperparameters. Only after
all required additional runs finish may final selection/adoption proceed.
The adoption threshold, conditional seeds 43/44 and three-seed-mean criterion
remain unchanged; no adoption or conditional replication uses provisional ranges.

## Cost and resource priority

The owner's separate October 25 cost rule applies to tuning runs: more than
25 cap hits in any 100 consecutive saved development responses marks a config
DEGENERATE/ineligible, preserving outputs and skipping remaining development
evaluation. Main-arm evaluations are exempt. Unknown is not a cap hit; where
historical raw token counts were not stored, report missing evidence rather
than treating it as zero or inferring exact token counts from decoded text.

Hold new non-Muse GPU launches until Muse is running. Existing jobs may finish;
CPU scoring/reporting can proceed. This session never loads Muse, uses at most
two GPUs, and excludes physical 0/6/8. Read the parallel session's shared launch
receipts for priority; do not modify its scheduler, jobs or artifacts. Its Muse
placement and R3c AMBER identity work remain with that session. No root-document
edits, frozen TEST/gold reads, or frozen artifact changes are authorized here.
