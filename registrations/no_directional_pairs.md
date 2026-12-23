post hoc, not registered; one seed

# NR42: VFR without relation repair questions

Recorded: 2026-11-16 16:47 PST (2026-11-17 00:47 UTC). This specification is
committed before training or any NR42 evaluation. The owner requested this
diagnostic after viewing the original What'sUp on/under results. It is neither
a new confirmatory registration nor a change to any existing result.

## Data rule and immutable sources

Start from R3/U2 seed 42's frozen TRAIN repair pairs. Remove (a) every
`spatial_relation` pair, and then (b) any remaining pair where either question
contains a case-insensitive whole phrase `to the left of`, `to the right of`,
`above`, or `below`. Word boundaries exclude substrings; whitespace is allowed
between phrase words, as in Part B. Retained JSONL rows retain their original
bytes and file order. Do not filter targets, edit the renderer, or filter replay.
No evaluation label, model answer, or new verification selects a training row.

| Type | Original pairs | Removed by (a) | Removed by (b), after (a) | Retained |
|---|---:|---:|---:|---:|
| attribute_swap | 2400 | 0 | 0 | 2400 |
| counting_comparison | 2400 | 0 | 0 | 2400 |
| negation_discourse | 2400 | 0 | 1021 | 1379 |
| object_existence | 2400 | 0 | 0 | 2400 |
| spatial_relation | 2400 | 2400 | 0 | 0 |
| Total | 12000 | 2400 | 1021 | 8579 |

All 17,158 retained corrective targets pass the unchanged target selector.
The remaining repair questions contain zero matches for all six Part B
phrases: under, underneath, beneath, below, above, on top of. The same 12,000
replay rows remain byte-identical, including their original phrase occurrences.
The full census by source, type/category, and answer is `phrase_census.json`.

| Input/output, relative to repository | SHA-256 |
|---|---|
| `data/frozen/v1/train.jsonl` | `f3b9ce39439bafdfead7410ba1099fc6e320ac74b753d4a8bd43a7305ba5fb9a` |
| `outputs/answer_style_experiment/data/replay_prefix_12000.jsonl` | `e8a9cb85dff1e5cc945bed7c63cb42e0e4268c79d983caa40a3c0f444ae93385` |
| `outputs/decision_upweight/resolved_configs/U2.json` | `879dddc3cee577cac95a550fab07d588ba585204ef78e424cd7621bddc5caae4` |
| `outputs/workshop_gsr_v1/nov16_nr42/repair_train_pairs.jsonl` | `17d8d47e53621883481567e905f664d189db2625b5d3f56c9e28abe400932826` |
| `outputs/workshop_gsr_v1/nov16_nr42/data_manifest.json` | `09bba800b7d8cb24a058deadf7eae31a256f4c6b563b52b323e6a37c3fe86348` |

The manifest binds the exact configuration diff, removal ledger, complete
1,500-update repair/replay draw order, per-pair exposure counts, census, and
unchanged trainer, sampler, collator and loss code. Frozen VAL is read only for
the authorized evaluation. Do not open frozen TEST or gold files.

## Recipe and exposure

Reuse the R3 seed-42 trainer and loss without modification: Qwen3-VL-8B-Instruct
revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, Transformers 4.57.6,
bf16, SDPA, language-projection LoRA rank 32 / alpha 64 / dropout 0.05;
base/vision/connector frozen; LR 5e-5; AdamW settings and clipping unchanged;
45 warm-up updates followed by the existing cosine schedule; seed 42;
corrective targets and corrective_v1 wrapper; repair-only decision weight 2.0
renormalized within each row; replay uniform; turn-end unsupervised.

Run exactly 1,500 updates, each with eight repair pairs and eight replay rows,
using the original microbatches of two pairs and two replay rows with gradient
accumulation. Loss remains 0.5 × mean repair-pair loss + 0.5 × mean replay-row
loss. There is no LR, batch, target, epoch-budget, or performance-based tuning.
Save at updates 750 and 1500, following the original R3 convention.

The unchanged type-balanced sampler cycles the four nonempty categories in
the original category order. Removing the empty spatial type from the new
configuration's allowed-type list is required to use that sampler. Each of the
four types receives 3,000 presentations. In each 2,400-pair category, 1,800 pairs
are seen once and 600 twice. Among the 1,379 negation pairs, 1,137 are seen twice
and 242 three times. Overall, each retained repair pair is seen on average
12000/8579 = 1.3987644247581303 times; R3 saw each original pair once. Report
this changed exposure and category mix as part of the diagnostic. Replay's
seed-10042 shuffled order is unchanged and each replay row is seen once.

The new config changes only repair path, nonempty allowed categories, declared
training paths, output root, the explicitly authorized local model-cache path,
and permitted physical GPUs. The model revision and file contents are unchanged.
Runtime state and adapters use the usual checkpoint-001500/adapter layout under
`outputs/workshop_gsr_v1/nov16_nr42/training/NR42/seed_42/`.

## Fixed reading rule

The main outcome is the number of Yes answers to the false **on** question on
the 103 **under** photos. Compare NR42 with the saved BASE result 12/103 and
R3 seed-42 result 81/103. These anchors are verified from the saved per-question
predictions used in the Part A report, rather than accepted from the prompt.
Report NR42-minus-BASE and NR42-minus-R3 differences in percentage points with
the same paired object-pair bootstrap: 2,000 draws, seed 20261109, shared
clusters and the existing percentile implementation. Resample all 205 registered
object-pair clusters; 103 contribute to the on/under subsets. No criterion
selects an NR42 checkpoint; use the final update 1500 whatever it shows.

Report all outcomes, regardless of direction, as post hoc and one seed. A
reduction in this false-on response does not establish that relation questions
alone caused the original behavior: training composition and per-pair exposure
also change, while replay remains intact.

## Evaluations, no generation or extractor

Use the registered singleton first-answer-token scorer: Yes token 9454 and No
token 2753, compare their log-probabilities; exact ties are unresolved and wrong.
Save both scores for every question. Use seed 42 and the original processor
defaults. No API, Muse, TEST, gold, held-out benchmark, or generation evaluation
is part of NR42.

1. What'sUp original yes/no, all 820 retained photos, 1,640 questions. Reuse the
   exact retained-image manifest, questions and P0/terse_v2 evaluation wrapper
   from the registered test (registration `e7ab70fa`). Report binary_pair pooled,
   by subset A/B and relation, the registered image-side opposite-pair and
   four-photo-set metrics, and unresolved counts. For the 103 on and 103 under
   photos report the four Yes counts, all four joint correctness outcomes and
   Yes-minus-No score summaries, as in Part A. Include paired BASE contrasts
   for these rates and the primary false-on contrast against R3.
2. Frozen VAL, 1,500 pairs / 3,000 questions, both sighted and ZEROED. Use the
   exact terse_v2 evaluation wrapper and pixel-space RGB black images of each
   source image's dimensions through the normal processor. Report pair/cell
   accuracy overall and by type and sighted-minus-blind pair gaps. No training
   or selection uses these evaluations.
3. Part C1 for NR42: the same 206 on/under photos and the exact prebuilt C1
   tasks, replacing only on→above and under→below. Labels are carried over
   from the original What'sUp relation labels, not re-annotated. Report the
   four Yes counts, joint outcomes, binary_pair by original relation, score
   summaries and paired BASE contrasts using the saved BASE C1 output.
4. Part C2 for NR42: the same original on/under questions as Part A, with
   same-size RGB black images. Report Yes counts for all 206 on questions and
   all 206 under questions and both first-token scores for every question.

The full frozen VAL task and image hashes and both Part C task hashes are bound
in a new evaluation-input manifest before any NR42 model evaluation. Every model
reload uses the locked base revision and verifies the final adapter hash.
If a completed prediction cache changes physical device, reproduce 50 saved
labels before appending; a disagreement halts this diagnostic track.

## Admission, file boundary, reporting

Use one GPU per job, excluding GPUs 5 and 7 unconditionally. Never stop, pause
or slow the running Muse/MMBench or other campaign jobs. With only one eligible
device, Part C runs first; NR42 may run concurrently only when a second eligible
device is available. The owner's GPU-number blank is not a new named-device
grant: apply the standing any-eligible-spare policy pending clarification.
Poll every 120 seconds, recheck immediately before each load, and retain the
six-GPU campaign ceiling, utilization threshold ≤30%, existing shared GPU locks,
and measured headroom: 21,814 MiB for internal evaluation and 29,439 MiB for
R3-like training. Disk must have 25 GiB plus expected output (budget 10 GiB for
training and 1 GiB for evaluation). No GPU lock is held while waiting.

Only the exact owner-authorized model folder
`[REDACTED path]` may be read outside
the repository. It remains read-only; resolve the pinned snapshot explicitly,
disable network use and route runtime caches to this study's output directory.
Do not inspect other folders under /data2. Use df for filesystem free space
and measure directories only inside the project.

Write new files only in the two nov16_nr42 study directories. Preserve all
existing scientific files and recipes. The final `REPORT.md` begins with
“post hoc, not registered; one seed”, includes timestamps, counts beside every
rate, round-trip full-precision values, exact paths and SHA-256 manifests for
inputs/outputs. Its own hash is recorded in a sidecar. The workshop cutoff is
November 17, 23:59 PST; missing results remain explicitly pending rather than
being inferred from partial runs.
