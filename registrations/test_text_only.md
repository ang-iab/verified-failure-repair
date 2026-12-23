# TRAIN-fitted question-only evaluation on frozen gold and TEST

Registered 2026-11-03T07:15:32Z, before fitting or scoring in this extension.
Owner authorization: apply the five classifiers and counting rule from
`reports/reviewer_response/ANALYSES_20261103.md` section 1b after the freezes.
That report's SHA-256 is
`7e910d017c5e82bfc9ce399fb078513bfce1a668e034d7cc3dfdfa5b407be109`.
Earlier TRAIN/VAL results and VLM gold/TEST results are already known. This is
a fixed descriptive transfer analysis, not model/configuration selection.

No saved question-only model or prediction artifacts were found in the repo's
scripts/output inventory; benchmark scorer caches are not classifier fits.
Deterministically refit one independent classifier per failure type using
only `data/frozen/v1/train.jsonl`, in file order, q1 then q2. The input is the
unwrapped question string only. Failure type selects the corresponding fitted
model; it is not a feature. No image, identity, pair/cell position, metadata,
stored fact or corrective target is supplied as a predictor.

Exact section-1b settings, with remaining library defaults:

- scikit-learn 1.7.2, NumPy 2.2.6, SciPy 1.15.3; single-thread CPU execution.
- `TfidfVectorizer(ngram_range=(1,2), min_df=2, lowercase=True, sublinear_tf=False)`.
- Counting additionally concatenates a `DictVectorizer` fitted on string-valued
  `asked_number` and `grammar` features parsed solely from question text.
  `Is there exactly ...` is singular; `Are there exactly ...` is plural.
  Read the written integer/number word following `exactly`, without slot access.
  Unsupported frames fail rather than falling back to metadata.
- `LogisticRegression(C=1.0, solver='liblinear', penalty='l2', max_iter=2000,
  random_state=20261103)`, default intercept and no class weights.
- Preserve sklearn's ordinary `predict` decision, including its ordinary
  class-order tie behavior. The VLM first-token tie rule is not this classifier.
- Counting rule is fixed: Yes iff singular, otherwise No. Do not refit/reselect
  a rule. It is only defined for counting, not the other four types.

Fit the TF-IDF vocabulary/IDF, categorical encoder and classifier on TRAIN only.
Refit twice and require identical serialized fits and TRAIN/VAL predictions.
Before touching held-out scoring, reproduce all five feature dimensions and
TRAIN/VAL correct-cell/correct-pair counts in section 1b exactly. This is a
reproduction gate, not tuning; stop on disagreement instead of changing the
settings to match held-out data. Save the five fitted models, hashes, fully
resolved estimator settings, iterations and the reproduction receipt.

## Frozen inputs and labels

| Input | SHA-256 |
|---|---|
| `data/frozen/v1/train.jsonl` | `f3b9ce39439bafdfead7410ba1099fc6e320ac74b753d4a8bd43a7305ba5fb9a` |
| `data/frozen/v1/val.jsonl` (reproduction check only) | `d88b0c19bd54b9cbdb477c4ed2462d068d5cddbf2c326b750b175645eecec021` |
| `data/frozen/v1/test.jsonl` | `da5449dd495c1771278029fc2509587336045de8a85379ac966125b169182564` |
| `data/gold/v1/pairs.jsonl` | `300ab86cf73a906aa1e8bcd69bd6756e25d7ff661ef20eabd854ec466e2b5093` |
| `data/frozen/v1/manifest.json` | `0282c12c4e86d33f002494cbd2cdcc33ce0e74fd9e1ad956b35039bc9da27687` |
| `data/gold/v1/manifest.json` | `4be60421646a2fe6eb03be63ed44476d40a978ee7e07c7e2700e840bfc6f36fe` |

Verify the existing freeze receipts and hashes, and recheck all inputs after
execution. Nothing in either frozen directory is changed. Evaluate all 747
gold pairs against `answers` (owner blind labels) and independently against
`stored_answers` (generator provenance); these are two scorings of the same
predictions. No adjudication or label substitution. Require the latter to
agree with `source_answers` and the frozen agreement flag.

Evaluate all 1,500 TEST pairs against generator `stored_answers`, checking
they match canonical `answers`. TEST has no independent human-label field;
report human-label scoring there as unavailable, never infer it from committee
verification or substitute the gold set's annotations.

## Reporting

Save per-cell questions, predictions, logistic decision scores/probabilities,
counting-rule predictions where applicable, both available label sources and
correctness, bound to split/model/TRAIN hashes. Report correct counts and
denominators for cell and pair accuracy per type and pooled overall. Pair
accuracy requires both cells correct; pooled overall is not an unweighted
average of unequal gold type sizes. The counting rule's population is counting
only; there is no invented all-type rule score.

Provide the campaign's additive image-union cluster bootstrap intervals:
2,000 draws, gold seed 20261026, TEST seed 20261014; keep cells, pairs and
both label views together. Do not select anything from these intervals.
Save the source/model/output hashes and a short Markdown report under new
`outputs/reviewer_response/question_only_gold_test_v1/` and
`reports/reviewer_response/question_only_gold_test_v1/` paths. No GPU work,
VLM inference, network calls, or change to the ongoing coordinated queue.
