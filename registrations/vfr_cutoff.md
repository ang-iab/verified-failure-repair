# Session addendum: gold priority, cutoff, sweep wrap-up, disk

Recorded: 2026-10-30 20:54 PDT / 2026-10-31 03:54 UTC.

The owner moves the cutoff to **November 3, 2026, 23:59 PDT**, explicitly
UTC-07:00: **November 4, 06:59 UTC**. Los Angeles civil time is PST on that
date, so this fixed-PDT instant is November 3, 22:59 local PST. This preserves
the literal owner instruction and the parallel session's versioned campaign
policy; it does not silently reinterpret PDT as PST.

Until the gold set has passed blind review, adjudication and freeze, this
session launches **no GPU jobs**. One logical slot is reserved for gold; the
parallel session may use the second. This is not a physical GPU allocation:
never occupy VRAM merely to reserve capacity, preempt anyone, load Muse, or
take an admitted Muse pair. GPUs 6 and 8 remain excluded. Backbone work stays
paused. Existing annotations, stored datasets and scientific recipes remain
read-only. The HP dispatcher continues CPU-only collection and decisions.

Apply the existing registered HP eligibility, objective, cost and adoption
functions without threshold changes when R3c NaturalBench becomes available.
If seed-43/44 selected-config replication is required, it must not launch
before the new cutoff and belongs to the revision. Gold retains priority.
The first draft uses R3 regardless of the sweep outcome.

The wrap-up adds signed per-benchmark deltas for every configuration, a
four-panel LR figure with every effective batch, and a comparison of every
grounding gap with the exact R3 three-seed range from saved internal results.
These are development-set selection results, not held-out evidence. Keep
cost-skipped results missing, not zero, and distinguish provisional eligibility
from final eligibility while the external seed spread is incomplete.

Disk accounting uses the October 26 per-file allocation ledger as the baseline,
with separate totals for this session's four output roots. Propose non-temporary
deletions with exact paths and sizes; no such deletion is authorized. No file
is deleted by this amendment's implementation.

The gold roster extension and unchanged scoring protocol are recorded in
`reports/gold_test/ADDENDUM_20261030.md`. The cutoff snapshot remains
`reports/V1_SNAPSHOT_SWEEP_GOLD_SHEETA.md` and is written only at the cutoff.
