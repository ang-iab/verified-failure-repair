# Gold spatial wording: preregistration

Recorded 2026-11-09 01:00 PST (2026-11-09 09:00 UTC), before constructing
the new questions or computing any result of this study. Owner decision:
November 9. Previously reported original-gold results are known. Target venue
is the GSR-VLM workshop at AAAI-27, long paper, November 19 AoE deadline;
there is no CVPR submission. No model/configuration selection follows.

## Data and construction

Use the 150 `spatial_relation` pairs in `data/gold/v1/pairs.jsonl`
(SHA-256 `300ab86cf73a906aa1e8bcd69bd6756e25d7ff661ef20eabd854ec466e2b5093`).
Original human `answers` remain authoritative, including disagreements with
stored labels. Frozen inputs, annotations, templates and existing outputs
are read-only. No API calls, image editing, mining, training or relabeling.

Construct O (unchanged original), P and C. Parse each original question by
reconstructing it byte-exactly from its materialized entity/article slots,
the cell's asked relation and the known original question frame. Validate
both cells without consulting their answer to choose a transformation. If
either cell cannot be reconstructed, exclude that pair from both P and C,
list its ID, original text and reason, and use the common valid population
for all O/P/C contrasts. No hand-edited questions or silent fallback.

P uses the exact two spatial templates from the registered rephrased VAL
configuration `configs/reviewer_response/rephrased_val_count17_v1.json`:

1. `Does this image show {entity1} {relation} {entity2}?`
2. `Can {entity1} {relation} {entity2} be seen in this image?`

Select index `int(sha256("20261109|gold_spatial_P|" + pair_id),16) % 2`.
Both cells of a pair use that index. Entity phrases retain their original
articles/quantifiers and lexemes; relations remain in the image frame.

C uses the original literal frame `In the image, is there {entity1}
{relation} {entity2}?`, swapping the complete entity phrases and mapping
`left_of <-> right_of`, `above <-> below`. No identity mapping, image flip,
or new relation. Applying the converse twice must reproduce O exactly.
All input hashes, parser source, template IDs, assignments, transformations,
parse exclusions and output hashes are recorded in the preparation manifest.

## Owner review and freeze gate

Before **any model**, including the frozen question-only classifier, sees
P/C, prepare:

- a text-only sheet of all 600 proposed questions (less any parse-excluded
  cells), with original and proposed text side by side; the owner records
  only problems and explicitly marks the review complete;
- a blind image sheet for 50 valid converse pairs, selected by ascending
  SHA-256 rank of `20261109|converse_review|pair_id`, then pair ID. Both
  questions are answered independently with Yes / No / Can't tell; no
  labels, originals, prior answers, pair IDs or model outputs are displayed.
  Presentation order is deterministic and separates the two cells.

Report blind carried-label agreement at question and pair level, including
Can't tell as disagreement, with exact denominators and paired image-cluster
95% intervals. Do not invent a numeric agreement gate. Missing annotations
or unresolved text-review problems block the freeze. Meaning/grammar fixes
must change the versioned generator and regenerate a new sheet, with a log;
never patch individual question strings. Conflicting semantic judgments are
reported to the owner rather than silently changing gold labels or filtering
by a model result. After completed review, freeze new derived files with
SHA-256 bindings and commit a registration amendment before model evaluation.

## Models, scoring and strata

BASE; VFR/R3 seeds 42–46 (U2 is seed 42); MI42–46; UV42–44;
VBN42–44; VBC42–44; RO42; R0; RP42. Bind exact published adapters/configs
and aliases before execution. No substitute checkpoint. P0/terse_v2 and the
existing binary first-token scorer: Yes 9454, No 2753; ties at absolute
margin <=1e-8 incorrect; pinned Qwen revision
`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, Transformers 4.57.6, bf16,
batch one, inference seed 42 and existing preprocessing. Sighted for all
arms; ZEROED for BASE and VFR seeds 42–46. Black images retain source H/W
and pass through the same processor. Reuse bound O predictions; missing
cells alone may be inferred. No TEST evaluation in this study.

After the review/freeze gate, apply the saved TRAIN-only classifiers from
`question_only_gold_test_v1` to P and C without refitting or changing learned
state. Record input/model hashes and both predictions per pair. Recompute
cue-consistent (both classifier answers match human labels) and
cue-conflicting (complement) separately for O/P/C. Report memberships and
their overlap: different versions' cue subsets need not be the same pairs.
No question tuning based on these diagnostic scores.

Report pair accuracy and n for O/P/C overall, left/right versus above/below,
and each version's cue strata. Report the share of source pairs correct in
**all three** versions, and secondary answer-vector consistency across all
versions. A tie/missing prediction is not a successful consistent answer;
identical wrong answer vectors may be consistent but are not successes.
Show individual seeds and equally weighted family means; no partial-family
mean silently substitutes for the requested complete family.

## Uncertainty and registered findings

Reuse the registered global gold image-union clusters and exactly 2,000
draws with `numpy.default_rng(20261026)`. Draw across the full 747-pair gold
population, preserve both cells, versions, conditions, checkpoints and seeds
together, then apply masks inside draws. Report percentile 95% intervals
and undefined-denominator draws. No independent stratum/seed resampling.

Primary paired contrasts: VFR five-seed mean minus BASE within each version;
within every arm (and family mean), P minus O and C minus O. Accuracy units
are percentages; changes are percentage points. Report the matched common
population and per-axis contrasts, with unadjusted multiple-comparison caveat.

- The spatial gain **survives a version** if the VFR-minus-BASE interval in
  that version lies strictly above zero.
- Evidence that VFR performance is **tied to the original templates** occurs
  if VFR's P-minus-O or C-minus-O interval lies strictly below zero.
- These findings can coexist; a significant drop does not imply all gain
  disappears. Intervals crossing zero are inconclusive, not equivalence.
  Answer consistency alone cannot establish grounding or correctness.

New files only under `outputs/reviewer_response/gold_spatial_wording_v1/`
and the matching report directory. Owner review is the next gate, not model
inference. GPU work, when allowed, uses the coordinated queue and existing
placement/resource rules. No API calls or new Muse work.
