# Reviewer-response amendment: false counts 1–7

Recorded 2026-11-07 17:40:51 PST (2026-11-08 01:40:51 UTC), before generating
any rephrased probe item or computing its question-only results.
Owner decision: November 7, approve false counts 1–7, excluding the true
count, and disclose remaining unequal numeral-frequency priors.

This adds to reviewer-response registration `cea334a2`, section 4b, and
the frozen-classifier-first registration `24d5bc5d`. It does not rewrite
either registration or any historical report.

## Scope and fixed construction

Use all 1,500 frozen VAL pairs, preserving their order, images, pair IDs,
types, operators and committee-verified answers. TRAIN is read solely to
check that every rephrased question is absent from training questions.
Do not use TEST/gold questions or results to construct or choose phrasing.

Counting uses exactly:
`Is the number of {plural_noun} in the image exactly {n}?`
with digits and the existing explicit plural map. The true count is unchanged.
The false count is sampled uniformly from the sorted set 1–7 excluding that
pair's true count. Fix seed 20261102. A per-pair PRNG seed is the integer
SHA-256 of UTF-8 `20261102|false_count|{pair_id}`; use Python Random.choice.
The selected false value is bound in the probe metadata, separately from
the frozen record's original asked count. No target or original label is
regenerated, and no invalid item is silently dropped.

The observed true-count frequencies remain 1:236, 2:33, 3:7, 4:10, 5:8,
6:1, 7:5. Restricting false counts removes the negative-only 8/9 range
cue; it **does not** equalize numeral frequencies or prove cue elimination.

Keep the four non-counting types' two surfaces byte-identical to the
November 3 presentation in `reports/reviewer_response/v1/REFORMULATION_TEMPLATES.md`.
The contemporaneous `STATUS.md` section “Rephrased questions: shown,
inference not launched” states that one owner decision remained: count range.
This amendment resolves that decision without choosing new surface wording.
Exact strings, input hashes, seed and implementation rules are in
`configs/reviewer_response/rephrased_val_count17_v1.json`.

Within each non-counting type, sort pair IDs by the SHA-256 of
`20261102|surface|{pair_id}` (pair ID breaks a tie), assign alternating
surface 0/1, and use the same surface for both cells. This gives 150/150
pairs per type and never conditions the surface on the answer.

Render only from materialized asked slots, question-side articles,
operator and question-polarity metadata. Negation wraps an existential
proposition: “there is/are ... in the image”; the negated cell uses the
determiner “no”, not a guessed polarity from question text. Preserve absent
asked entities/attributes/relations, rather than replacing them with the
true source fact. For overlap use a grammatical relative verb clause
(“that overlaps” / plural “that overlap”). These instantiate the already
presented `{proposition}`, not an additional surface family.

Require exact population preservation, stored-answer consistency, explicit
count-range/inequality checks, per-slot/polarity validation and zero exact
TRAIN-question matches, for both available surfaces, before classifier scoring.
Missing/ambiguous slots or failed semantic checks stop this track; no repair,
resampling, substitution or classifier-driven question tuning.

## Classifier-first measurement; no VLM launch

Before any arm (including BASE), use only the five saved TRAIN-fitted models
bound by fit-manifest SHA-256
`db8c329e3b8dad3a037698826c2599b1f4989f1298f3a8abba99ee4c60ac05b1`.
Run existing `scripts/reviewer_response/rephrased_qo_gate.py`:
transform/predict only, no fit, vocabulary/IDF/encoder update or threshold
change. The registered counting parser reads the written number and treats
“the number” as singular, so Yes-iff-singular is constant Yes.

Report cell/pair accuracy by type and pooled; counting singular-rule accuracy;
label, surface, operator and numeral marginals; and the existing paired
image-cluster bootstrap (2,000 draws, seed 20261102). Compare with the saved
original-VAL classifier predictions without rerunning/fitting a classifier.
This is a descriptive diagnostic: no numerical cue-removal pass threshold
exists, and residual predictability must be reported rather than tuned away.

Write new immutable artifacts under
`outputs/reviewer_response/rephrased_val_count17_v1/` and reports under
the matching new report directory; the existing gate writes its new
input-hash-specific receipt. Preserve every existing file. This step makes
no API calls, runs no VLM arm or training, changes no scheduler, and reads
frozen TEST/gold only if the unchanged classifier integrity checker hashes
those already-bound inputs. Neither frozen file is modified.

After reporting the classifier check, any later arm evaluation must use the
unchanged registered P0 REAL/ZEROED protocol and coordinated scheduler.
No robustness result can change the recipe or a registered decision.
