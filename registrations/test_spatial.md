# Missing spatial TEST cells — execution binding

Recorded 2026-11-09 01:20 PST (09:20 UTC), before any new TEST inference.
Authority: owner November 9 Task 1, permitting inference only for missing cells.

The saved-output audit found all 23 checkpoints complete on gold and all six
requested BASE/VFR checkpoints complete on VAL. On TEST, BASE and R3 seeds
42–44 are complete; seeds 45/46 have no saved predictions. Evaluate only the
300 spatial pairs for these two missing checkpoints, P0 sighted and ZEROED,
through the existing registered worker/scorer. The other 1,200 TEST pairs are
not included in this completion job. No existing checkpoint/population is rerun.

Use the registered native processor, bf16 model, pinned revision/Transformers,
batch one, deterministic seed 42, Yes 9454 / No 2753, margin tolerance 1e-8
(ties incorrect), same-sized black images. Preserve per-cell raw scores,
input/tensor identities, physical GPU and durable resume. Existing BASE TEST
predictions provide image-invariant checks; no BASE inference is scheduled.

Derived input and new outputs live under
`outputs/reviewer_response/spatial_test_missing_v1/`; frozen TEST is unchanged.
Final per-axis and five-seed tables use all original TEST image clusters for
the registered 2,000 bootstrap draws, seed 20261014, then mask spatial/axis
subsets. Gold intervals remain 2,000 draws, seed 20261026. No choice of recipe,
configuration or protocol follows from these results.

Admission must retain the live coordinated scheduler, its recovery wrappers,
Muse priority, at most four campaign GPU slots when this session is active,
and at most two reviewer-session GPU jobs. Use one allowed GPU per job, never
preempt, preserve all running workers during any controller-only handoff.
No API calls, Muse loading, training, or wording-study inference is authorized
by this execution binding.
