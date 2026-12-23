# Owner amendment: mapping checks on resolved units

Recorded: 2026-10-26 21:22 PDT (2026-10-27 04:22 UTC), after owner review of
the IQ_Test diagnostic and before registration or final adapter evaluation.

For every held-out BASE smoke population, compute the ROBUST mapping gate on
fully resolved independent units. Exclude a whole unit if any constituent
response is NONE. Retain the original chance probability, one-sided lower-tail
exact-binomial threshold (failure at p < 0.01), and minimum of 30 **resolved**
units per stratum. Report smaller and empty resolved strata without gating
them. Zero PARSE_FAIL remains mandatory across all responses, including those
excluded from the mapping denominator.

The mapping gate detects label or option-mapping errors. An answer truncated
before committing to a choice is not a mapping error. In the reviewed BASE
BLINK IQ_Test smoke, 59 NONE responses reconstructed to the 4,096-token cap;
the 14/41 resolved responses showed no below-chance signal. This amendment is
explicitly informed by that diagnostic and changes only the gate population.

NONE remains incorrect in every reported score, in both the full population
and all strata. No scoring denominator, label, prompt, decoding setting,
extractor, pin, or exclusion changes. Report NONE and generation-cap-hit rates
per stratum and checkpoint alongside scores. Use saved generated token IDs
when available; identify historical decoded-text reconstruction explicitly.
The original failed gate and both tiers' scores remain preserved. New gate
assessments and diagnostics use a new versioned path.

Re-apply the gate to all five smoke populations, commit only
`reports/heldout_benchmarks/REGISTRATION.md` by explicit path, and release the
pre-authorized final evaluation with Tier A before Tier B. Existing campaign
resource limits, Muse priority, earlier stage priorities, fresh reproduction,
literal canaries and track-scoped scientific halts remain in force. No held-out
result may tune any model or recipe.

[Reviewed diagnostic](IQ_TEST_GATE_20261026.md).
[Previous gate and two-tier amendment](AMENDMENT_20261023.md).
[Final evaluation authorization](../first_arxiv_20261026/OWNER_AMENDMENT.md).
