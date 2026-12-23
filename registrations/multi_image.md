# Multi-image replay ablation MI42 — preregistration

Registered 2026-10-12, before candidate selection, BASE target inference, or
training. Owner authorized one attempt. This is an ablation, not a new
operating point. Frozen failure TEST is not read. Existing data, adapters,
templates, recipes, annotations, extractor and benchmark outputs are preserved.

## Fixed intervention

Train from BASE, seed 42, under R3/U2's recipe: 12,000 verified repair pairs,
corrective_v1, repair-only renormalized decision weight 2, no EOS supervision,
bf16, language-only LoRA rank 32/alpha 64/dropout .05, LR 5e-5, one epoch,
3% warmup, 1,500 updates. Replace 1,500 detailed_description rows, selected by
seeded hash independently of outputs, with 750 two-image groups / 1,500 rows.
Do not alter other replay categories or repair rows. Multi-image physical
microbatches are one; effective replay/repair loss weights stay unchanged.

Three plain choice prompts are frozen in
`configs/replay/multi_image_ablation_v1.json`. Assign by seeded group hash,
identically for both captions within a group. No describe request and no
explanation-content rejection rule. Do not copy VisMin's exact prompt.

Use distinct, unedited COCO train2017 photographs and stored human captions.
Moderate distractors share object-category context, not synthetic relation
edits, layouts, flips, or reversed captions. Candidate seed 20261012; image
ordering is seeded independently. Build 1,500 candidate groups (3,000 requests)
in fixed order; retain the first 750 passing groups, not the most verbose or
best-performing targets. No tuning or second candidate construction variant.

Both images must pass canonical-ID, normalized-path, SHA-256 and pHash
exclusion against existing benchmark registries/manifests, frozen failure
identity metadata, and replay validation. Also avoid reusing retained replay
images or images across new groups. Source images excluded during construction
are counted; a retained-candidate contamination intersection stops the run.
Missing manifest coverage must be reported, never silently declared safe.

## Targets and acceptance

Pinned BASE Qwen3-VL-8B-Instruct revision
`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, Transformers 4.57.6, bf16,
greedy, batch one, max_new_tokens 512, no stop strings. Preserve full natural
responses unedited. Literal whole-response First/Second extraction is allowed;
all other outputs use the unchanged locked Muse v2 VisMin choice prompt,
text only, with no gold label supplied. Record its use for this new training
source explicitly; it is not an evaluation-score substitution.

A group passes only if both responses select their source-caption image and
neither response has NONE, PARSE_FAIL, or a target cap hit. This is the
discriminability filter; no separate human ambiguity gate. Correct choices
do not certify every descriptive claim. Report per-request and per-group
rejection reasons and the fraction of accepted targets that are bare choices
versus prose. Comparative prose is reported separately from other prose;
automated surface screens must not be called semantic validation.

Evaluate acceptance on the complete fixed candidate population. Stop if it
is below 50%, or fewer than 750 groups pass. Do not relax rules or silently
replace source construction. Retain rejected raw outputs and decisions.

## Non-gating quality audit (policy fixed before selection)

Select 30 accepted groups by SHA-256 ordering using audit seed 20261013,
independently of answer length, image content, or apparent target quality.
Review both captions, images, and natural targets. Record choice consistency,
unsupported/incorrect visual descriptions, ambiguity, missing comparative
content, and uncertainty separately. Preserve every row-level judgment with
the exact reviewed target hash; label model-assisted judgments as such.
This audit is descriptive, not a filter: no accepted rows are removed or
rewritten in response. Correct choice is not a target factuality guarantee.

## Fixed success decision

Compare against R3 on unchanged native protocols and locked extractors.
Headline capability comparisons use common-clean; full/own-arm views remain
secondary. General-suite decision uses the existing full-benchmark R3
reference, with the same saved decontaminated scores reported alongside.
No new overlap may change the registered denominators.

SUCCESS requires VisMin relation native paired IMAGE accuracy at least
R3 + 10.0 percentage points (displayed threshold 57.11%). Report caption
sensitivity and correctness conditional on different choices. This is not
the describe-prompt diagnostic.

All non-regression requirements must also pass:

- VisMin attribute and object group accuracy: each at least R3 - 2.0 pp.
- RePOPE macro F1: at least R3 - 1.0 pp; macro Yes-rate within +/-2.0 pp.
- MMBench circular accuracy: at least R3 - 1.0 pp.
- Frozen VAL internal pair accuracy: at least R3 - 1.33 pp.
- Frozen VAL sighted-minus-ZEROED pair gap: at least R3 - 2.0 pp.

Counting, NegVQA, NaturalBench, HallusionBench and AMBER are report-only.
Apply these point-estimate rules mechanically, using unrounded recorded R3
values. Report paired uncertainty for every external comparison using 2,000
seeded bootstrap replicates, resampling the benchmark's independent
image/evaluation groups jointly for both models (not dependent cells alone).
Use paired bootstrap metric recomputation for F1/Yes-rate and the official
group/circular definitions. The internal 1.33-pp range is not an external
significance threshold. One training seed; no second variant or tuning.

## Execution and safety

At most four allocated GPUs concurrently, selected from current availability;
never preempt or crowd another user's job. Re-check before every stage,
pin CUDA_VISIBLE_DEVICES, log assignments, tee logs, resume by bound IDs and
hashes. Training uses exactly one GPU. Preserve locked Muse precision,
layer placement/memory caps and prompts. Physical GPU remapping requires
the identity check and a separate deployment record, not editing the lock.

Before sharded or multi-instance work, compare a fixed 50-item overlap:
target raw generated token IDs, or Muse labels, must match exactly. Log GPU
models. On any mismatch use a single-instance fallback; if none is working,
stop. A single-instance run must not claim a cross-instance check passed.

Collator/schema tests precede data construction and training. Any failing
collator test is a stop condition. Training cannot start until complete
acceptance/decontamination checks and the non-gating target audit report exist.
All original R3 and BASE benchmark scores are reused. No frozen TEST read.
