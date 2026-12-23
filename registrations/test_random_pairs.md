# Same-generator random-pairs control (RP42)

Registered: 2026-11-03 05:22 UTC (November 2, 21:22 PST), before committee
requests, control training, or control evaluation. Owner approval: November 2.

The comparison tests failure selection while retaining the generator, final
committee and R3/VFR training recipe. This is a verified random control, not an
unverified arm. Existing results and registrations are unchanged.

## Population and selection

Use the union of the two original pre-mining generated releases, as recorded
in the original mining input manifests and the archived population-union audit:
`outputs/week4/train_round1_candidates_v1.jsonl` (69,000 pairs; SHA-256
`f6cc6e171cac19ed208655c8fd617e133268b625292da4abe76fc96d391420d5`) and
`data/generated/train_round2_uncapped_sources_v1/train_round2_candidates_500k_per_type_v1.jsonl`
(2,500,000 pairs; SHA-256
`8fb413d2b6e915b30bb66910f5dbd88a1d3be5b4f3c81b0d483528130bdd636b`).
The archived union has no duplicate pair IDs. Verify that assertion; never
prefer a duplicate based on model behavior. Including round 1 preserves the
generator's additional negation operators. Do not reweight operators, answers,
images, or sources within a type.

Require membership in a frozen TRAIN image identity group. Exclude any group
matching frozen VAL/TEST identities, gold images and all gold reserves, the
reserved second-backbone probe, or registered benchmark identities. Use the
existing transitive canonical-ID/path/SHA-256/exact-pHash grouping and frozen
identity registries. Open no TEST or gold questions, labels, or predictions
for preparation. Hash all source and identity inputs. Identity-only gold
reservation files are explicitly allowed; the reserved probe is projected to
image identities only. Preserve every exclusion reason and eligible count.

Uniform seeded order within each type is ascending
`SHA256("20261102" + NUL + type + NUL + pair_id)`, breaking ties by pair ID.
Freeze every eligible candidate, its order, source offset and source hashes
before reading model answers or sending committee requests. No base answer,
failure flag, committee history, visual re-check, or target length enters this
ordering. Use all five original types. No additional minimality filter.

Use the final `committee_gate_v4` configuration, prompt v3 and unchanged
Claude Sonnet 5, Seed 2.1 Pro, Gemini 3.6 Flash provider adapters. Freeze actual
resolved model IDs and prompt/config hashes before requests. Judge each question
independently, without labels, model answers, other votes or failure status.
Require all six operationally complete calls; keep a pair iff both 2-of-3
question majorities match its stored labels. The historical runner's decision
name `keep_valid_failure` means *verified pair* here; it does not assert a base
failure. An isolated admission adapter replaces only the mined-failure input
guard, never the prompts, normalization, voting, or provider settings.

Process batches of at most 50 candidates per unfinished type, reduced near
quota to avoid overrun. Preserve seeded prefix order. Retry incomplete calls
from validated success caches; never treat operational failure as rejection or
skip unresolved earlier candidates. Stop at the first 3,000 kept pairs per
type, 15,000 total. Record attempted/completed/kept/rejected/incomplete counts,
keep rates and API-call usage. The owner's 90,000–120,000 calls is a planning
estimate, not permission to change criteria if the keep rate is lower.

Independently join original mining predictions only after candidate order is
frozen. Record both answers, margins and pair-failure status for every judged
pair and report failure fractions for judged, kept and training populations.
Missing historical predictions remain missing, never a sampling criterion;
obtain them with the unchanged mining scorer if needed. No base prediction
is exposed to a judge.

## Frozen training design

From the 3,000 verified pairs per type select 2,400 by independent seed
20261103 using the same hash-order rule. The remaining 600 per type are retained
as unused control-pool provenance, not used for training or model selection.
Thus the verified pool matches VFR's 15,000 pairs and the training budget
matches its 12,000 pairs. Sort selected pairs by pair ID before the unchanged
type-balanced sampler. Render corrective targets from stored facts with the
unchanged frozen v4 resolver, templates and corrective_v1 wrapper. Any
unrenderable kept pair is a reported track gate, not silently dropped/replaced.

Clone R3/U2's resolved configuration (SHA-256
`879dddc3cee577cac95a550fab07d588ba585204ef78e424cd7621bddc5caae4`).
Only repair source/provenance and output locations change. Seed 42; bf16
Qwen3-VL-8B at revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`,
Transformers 4.57.6; LoRA rank 32, alpha 64, dropout .05, language projections
only; LR 5e-5, AdamW, cosine schedule, 3% warmup, 1,500 updates.
Eight repair pairs plus eight replay rows per update; exact R3 first-12,000
replay source and sampler seed 10042/order. Loss is .5 mean pair loss plus .5
mean replay loss. Renormalized decision weight 2 applies only to repair;
turn-end unsupervised. Use the final update, no tuning or checkpoint selection.
One GPU; exact existing micro-batch/accumulation and resource policies.

## Evaluation and scheduling

Frozen VAL sighted and ZEROED, overall and all five types, with the registered
terse_v2 binary first-token scorer. Five development benchmarks: MMBench-Dev-En
v1.1 circular, NaturalBench, HallusionBench, RePOPE, and AMBER, preserving native
prompts, pins, scorers, decoding and saved frozen-TRAIN-decontaminated views.
All control training images are drawn from frozen TRAIN groups; verify the
saved exclusion views cover them. Report all registered metrics and parse/cap
diagnostics. No development result tunes these arms.

VisMin relation IMAGE: 1,244 requests/622 groups, native prompts, 512-token cap,
same full/common_clean/R3_clean/UV42_clean views and metrics as replication.
D6 exact literals first, locked Muse for all other outputs, seeded 200-literal
checkpoint canary, fresh reproduction on reload. Use adopted batch-four
serving with recorded singleton OOM fallback and launch blocking enabled.
Reuse the paired cluster-bootstrap protocol (2,000 replicates, seed 20261014).

Gold, final TEST and robustness probes follow session 2's committed
`reports/reviewer_response/v1/REGISTRATION.md`, including its existing
track-specific presentation gate. Supply final adapter hashes/config/completion
receipts; do not create alternative evaluation protocols. No held-out benchmark
jobs for this arm unless Tier B finishes early. BASE robust remains first;
these controls, reviewer evaluations and remaining Tier A precede Tier B.
Keep the shared four-GPU limit and all disk/headroom/gate rules. API work starts
immediately without a GPU. Target both controls' evaluations by November 10;
resource waits or scientific gates are disclosed, never criteria changes.
