# Frozen question-only strata: gold, TEST, and rephrased VAL ordering

Registered 2026-11-03T18:40:40Z, November 3, 10:40 PST, before opening any
additional arm results in this turn. Owner authorization: add these fixed
analyses to every arm's gold and TEST evaluation. Earlier reported arm scores
and the question-only gold/TEST analysis are already known. The background
campaign reporter may have published additional completed arms; this is not
a claim that all existing results were unseen. The definitions below are fixed
before this analysis reads any such additional results.

## Fixed classifier and populations

Use the five saved TRAIN-only fits in
`outputs/reviewer_response/question_only_gold_test_v1/models/`, without fitting,
updating vocabulary/IDF, calibration or threshold selection. Binding manifests:

- `fit_manifest.json`: `db8c329e3b8dad3a037698826c2599b1f4989f1298f3a8abba99ee4c60ac05b1`.
- `manifest.json`: `ed996c5fa9568a4c56816b22ba3fd45100bd1e7f2b7029daac34847ef8e3773b`.
- `gold_predictions.jsonl`: `7fc82f12752dafddf4b3198dcf38e1e5fc96b11091dc970dfc77aa3cc7705a10`.
- `test_predictions.jsonl`: `63f1b23c71715c9a71930dfa11811b2f79954842bf33cabf34d4c86a84898ddc`.

Gold uses all 747 frozen pairs and the owner's human `answers`; TEST uses all
1,500 frozen pairs and generator `stored_answers`. No adjudication, relabeling,
drop, question edit or frozen-file change. Existing input/model hashes must
match. Pair IDs/questions/labels must join exactly; duplicate/missing cells fail.

Define **QO-correct** if both cells of a pair are correct under its frozen
type-specific classifier; **QO-incorrect** is the disjoint complement (one or
both cells incorrect). Do not split pairs by individual-cell correctness.
Membership depends only on frozen classifier predictions and the applicable
labels, never on any VLM output. The memberships are identical across arms,
prompts and image conditions and saved with source hashes before scoring arms.

## Per-arm outcomes and uncertainty

Include BASE, every available VFR/R3 seed, UV, VBC, VBN, VFR+MI, VBC-share,
all Table 2 variants, and the two newly registered controls when their bound
predictions exist. Preserve existing evaluation rosters/protocols: this CPU
analysis does not launch additional inference. Explicitly mark a missing
checkpoint/condition as unavailable, not zero, and add it automatically when
its registered outputs become available.

For each part, overall and per type, report:

- pair accuracy: both cells correct / all pairs in the part;
- regressions: BASE-correct and arm-wrong / BASE-correct pairs in the part;
- fixes: BASE-wrong and arm-correct / BASE-wrong pairs in the part;
- exact numerators and denominators, not just percentages.

P0 sighted is primary. Preserve gold's P1 sighted as secondary, comparing with
BASE under the same prompt; also report existing P0 ZEROED pair accuracy and
sighted-minus-ZEROED gap within each part. Zero denominators are undefined,
not zero. Do not infer missing blind results from sighted results.

Use the same paired image-union cluster bootstrap: 2,000 draws, gold seed
20261026 and TEST seed 20261014. Sample the entire split's image clusters with
replacement, keeping all pairs, cells, models and conditions together; apply
the fixed type/part mask within each draw. Do not independently resample strata
or split images that cross parts/types. Recompute conditional denominators in
every draw. Report percentile 95% intervals and undefined-draw counts, with
paired deltas versus VFR/R3 seed 42 as additive context. No result drives a
decision or further fitting.

## Question-only negation operator decomposition

Reuse the saved classifier predictions for gold, VAL and TEST. VAL predictions
come from the frozen fit's reproduction artifact and are checked against its
bound VAL input. No fitting or new classifier selection. Gold uses human
labels; VAL/TEST use stored labels. Report pair accuracy and denominators for
all six operators and the aggregate, with operator proportions and answer
patterns. Operator is only a reporting key, never a classifier input. Report
the observed role of operator mix without claiming a VLM uses the same rule.

## Rephrased/counterbalanced VAL: classifier-first requirement

That input is not yet frozen in this campaign; the counting-range decision and
template/semantic checks remain required. Once the registered rephrased pairs
exist, evaluate these frozen classifiers and the fixed singular rule **before
any VLM arm, including BASE**, and bind a completion receipt to the exact input
and classifier hashes. GPU admission must require this receipt. No refitting.

The counting feature parser needs a transparent input-format adapter for the
already proposed question `Is the number of {plural noun} in the image exactly
{n}?`: extract the written number from `exactly {n}`; grammatical number is
singular because the subject is `the number`. Therefore the frozen
Yes-iff-singular rule predicts Yes for every new counting question. The plural
object noun is not reinterpreted as the grammatical subject. Retain the
original parser for unchanged legacy frames. The saved coefficients,
vocabulary, IDF, categorical encoder and prediction thresholds are unchanged.
Test this adapter before use; never consult fact slots to obtain features.

Report per-type and pooled classifier accuracy and the counting-rule accuracy,
including label and feature distributions. This is an empirical cue check,
not a promise that rephrasing eliminates predictability. No quantitative
pass/fail threshold has been authorized: do not invent one or tune questions
against these scores. Residual predictability is reported explicitly. The
ordering receipt certifies completed measurement, not that all cues are gone.

## Outputs

New, versioned outputs under
`outputs/reviewer_response/question_only_strata_v1/`; reports under
`reports/reviewer_response/question_only_strata_v1/`. Save fixed memberships,
input/source/model hashes, coverage/pending entries, per-arm/per-type tables,
operator decomposition and the rephrased-input gate. Existing predictions,
classifiers, frozen files and reports stay untouched. All work in this
extension is CPU-only; no recipe or configuration decision follows.
