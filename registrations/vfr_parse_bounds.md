# Owner-reviewed parse bounds and diagnostic whitespace sensitivity

Recorded: 2026-10-25 16:39 PDT (2026-10-25 23:39 UTC).

This additive amendment supersedes only the unconditional above-2% halt in
`SCORING_AND_PROVISIONAL_STAGE2_AMENDMENT_20261025.md`. Original registration,
prediction files, score artifacts, pinned extractors and scorer code remain
unchanged. Unknown continues to count as incorrect in official results.

## Information known before this amendment

Stage-1 training and internal evaluation were complete. LR1e5/LR2e5 were
VAL-cost-ineligible. LR1e4 RePOPE inference was pending. LR2e4 development
inference/scoring was complete, including its four Unknown RePOPE responses.
Its MMBench parse flag was 124/4,876. R3's external seed spreads remained
incomplete. The owner reviewed that flag and authorized the checks below before
releasing the HP-sweep track. No Stage-2 training had started.

## Bound-aware gate

For a checkpoint/benchmark with more than 2% unresolved responses, compute the
optimistic score with **all unresolved responses correct**, preserving the
benchmark's group aggregation and leaving known wrong responses wrong. Keep
the official score unchanged. Record the evidence and decision context.

Release the flag only when the optimistic bound cannot change eligibility or
selection. Otherwise halt the HP track for review. Missing decision metrics are
not imputed: if the proof requires them and they are unavailable, retain the
hold. Recompute the proof when actual R3 seed spreads become available; never
treat a provisional release as permanent. RePOPE's non-monotone Yes-rate guard
must also be checked over the possible unresolved-label range.

For the current LR2e4 flag, additionally require its optimistic four-metric
objective to remain below R3's zero, using both circular and row-level MMBench
aggregation. Compare row-level MMBench to **R3 row-level MMBench**, not to R3
circular accuracy. The row-level objective is a sensitivity calculation, never
the registered selection objective.

## Whitespace sensitivity — not a scorer change

On saved R3/U2, LR1e4 and LR2e4 MMBench predictions only, add a diagnostic
pre-match: compare the complete response with each complete option after
stripping edge whitespace; accept exactly one matching option. Matching is
case-sensitive, with no punctuation removal, substring search, or paraphrase
matching. If no unique exact match exists, use the locked matcher unchanged.
This pre-match may override a locked match to a different option; report these
separately from recovered unresolved responses.

Report official/sensitivity scores and unresolved counts. If sensitivity would
change eligibility or the selected configuration, retain the hold for review.
Selection always uses official scores. The initial checks and hashes are frozen
in `outputs/hp_sweep/v1/parse_bounds_v1/initial_sensitivity.json` before resuming.
Subsequent bound reviews use current metrics and current seed-spread context.

## Resume and unchanged rules

After these checks pass, resume LR1e4 RePOPE on its pinned GPU when headroom is
available. Preserve the first external placement/cache identity. Poll every
five minutes; never preempt another job. Use at most two GPUs, never 0/6/8,
and never load Muse. Preserve the separate Muse-priority observation.

Once Stage 1 completes, select provisionally with the 1.0-pp floor and add the
registered batch-16/32 runs at the winning LR and twice that LR. Recheck against
actual seed spreads when available, adding missing combinations if necessary.
The adoption rule is unchanged. No TEST/gold content, root documentation,
frozen data, replay, existing adapters, templates or recipes is modified.
