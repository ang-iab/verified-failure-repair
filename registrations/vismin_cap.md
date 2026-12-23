# Owner amendment: generation-cap cost rule and Muse priority

Recorded: 2026-10-25 14:06 PDT (2026-10-25 21:06 UTC).

This amendment follows owner review of the ongoing native LR 2e-4 MMBench
outputs. All eight Stage-1 trainings and own-format validation results already
exist. It is not a pre-results registration of this additional cost rule.

During any development benchmark of a tuning configuration, more than 25 cap
hits in any 100 consecutive saved responses marks the configuration
**DEGENERATE**, ineligible for selection, and stops its remaining development
evaluation. Exactly 25 does not trigger. Windows do not cross benchmarks.
Preserve every completed response and existing result. Do not score incomplete
populations as complete. Internal diagnostics remain authorized.

The main controlled/native seeds 42/43/44 and share-sensitivity run are exempt;
their evaluations finish. Report their cap rates and any window exceeding the
threshold. Apply the same numerical criterion to every tuning configuration,
including subsequent batch-sweep configurations. Earlier validation cost skips
remain intact. This session enforces the rule for its VisMin tuning campaign;
the other session's scheduler and artifacts are not modified here.

Historical development outputs store decoded text without original token IDs.
The retrospective audit records reconstructed lengths with the pinned tokenizer
and discloses that limitation. Future launches record generated lengths from
the actual returned token IDs in separate sidecars, without altering the saved
response or generation arguments. Each cap hit uses that row's registered cap.
For batches, remove padding after the first EOS before determining the length.
Historical cache insertion order and JSONL append order define the available
saved-response order; duplicate/reused copies are not counted again.

This is an owner-added eligibility and compute-cost rule. A high cap-hit rate
alone does not prove failure of the four-metric non-regression constraint. The
counterfactual full-suite selection outcome of a stopped run is unobserved.

Muse now takes priority over new non-Muse GPU launches even while waiting for
headroom. Let existing workers finish. Use the original admitted pair or an
approved alternate placement test, whichever becomes available; preserve all
locked placement, precision, reproduction and canary requirements. After Muse
starts, give the R3c AMBER identity stages the next suitable single-GPU slot.
Its original GPU-8 reference requirement remains until actual token identity
permits a move. CPU audits/scoring may continue. The four-GPU cap is unchanged.
