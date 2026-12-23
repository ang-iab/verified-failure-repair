# R3-recipe replay-only control (RO42)

Registered: 2026-11-03 05:22 UTC (November 2, 21:22 PST), before training or
evaluation. Owner approval: November 2. This is a new control, not reuse of the
historical replay-only checkpoint.

Test whether R3/VFR's development gains and two-image decline can arise from
replay alone. Clone the exact R3/U2 resolved configuration (SHA-256
`879dddc3cee577cac95a550fab07d588ba585204ef78e424cd7621bddc5caae4`), remove
repair presentations, and keep **eight replay rows per update**, the same
first 12,000 replay-v2 rows, deterministic sampler seed 10042 and exact order,
1,500 updates, LR 5e-5, cosine schedule and 45 warmup updates. Do not use the
old replay-only default of 16 rows per update or double the replay exposure.

Use the existing replay-only objective: the mean of the eight per-row
answer-token means, repair weight zero and replay weight one. This explicitly
normalizes over the remaining source; it is not a half-scaled objective.
Replay remains uniformly weighted; there is no decision-token upweighting and
no turn-end supervision. Seed 42; Qwen3-VL-8B pinned revision
`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, Transformers 4.57.6, bf16;
LoRA rank 32 / alpha 64 / dropout .05 on language projections only, frozen
base/vision/connector. All other R3 optimizer settings unchanged. Use the final
update without tuning. One GPU with the existing micro-batch and accumulation;
save a replay-order manifest and assert all 12,000 examples are seen once.

Evaluate exactly as the accompanying
[random-pairs registration](RANDOM_PAIRS_REGISTRATION.md): per-type/overall VAL
REAL and ZEROED; the five development benchmarks with registered native
scorers, full and saved clean views; VisMin relation IMAGE with D6, locked Muse,
canaries and unchanged bootstrap. Gold, TEST and robustness use session 2's
committed reviewer-response registration, with its gates. No held-out jobs
unless Tier B finishes early. Report source/adapter/output hashes and all parse,
cap-hit and AMBER length/loop diagnostics. Preserve existing data/results.

BASE robust stays first. New controls, session 2 evaluations and remaining
Tier A precede Tier B; interleave capability and LR/batch work. Four GPUs total,
existing disk/headroom policies, launch blocking on. Target evaluations by
November 10 without changing any gate or stopping other authorized work.
