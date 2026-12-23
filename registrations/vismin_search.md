# Per-arm VisMin learning-rate check

Recorded: 2026-10-21 16:12 PDT, before any held-out VisMin validation scores or
new learning-rate training. Authorized by the owner's October 21 addendum.

The existing 5e-5 same-recipe campaign remains unchanged. Add seed-42 runs at
2e-5 and 1e-4 separately for VB-controlled (decision weight 2.0) and VB-native
(uniform weighting). All training data, replay, sampling seeds, LoRA settings,
loss composition, update/epoch budgets, wrappers and supervised-token rules
are identical to the corresponding 5e-5 run. No share-matched LR variants.
The four new runs have lower queue priority than the current campaign and
never interrupt running work. Each training run uses one GPU.

## Validation population and metric

Sample 500 clean-pool edits per release category, 2,000 edits total, excluding
both arms' training edits, source families, and SHA-256/exact-pHash matches on
either member. Inherit every original release decontamination exclusion;
no visual/minimality/label filters are added. Parser results stay annotations.
Use the same held-out edits for both arms. Controlled has 2,000 two-row units,
balanced 250 source / 250 edited per category; native has 4,000 two-row units
(IMAGE plus TEXT per edit). Release image-order and answer-template
randomization remain intact. Seeds: selection 20261021, direction 20261022,
native builder 20261023. Preserve CC BY-SA 4.0 provenance.

The validation guard uses **unit accuracy: both rows correct**, macro-averaged
over the four equally sized release categories. Report row accuracy and native
IMAGE/TEXT strata as diagnostics. It is an in-distribution selection set,
distinct from the proposed final HELD-OUT benchmark set.

Evaluate binary decisions without a judge or free-generation extraction.
For each row form the two answer continuations under its own released/controlled
answer template. Native's foil uses the opposite position and, for TEXT,
the other caption. Teacher-force only the token prefix shared by both answers;
compare next-token log probabilities at the first divergent token. No
answer-specific suffix enters the model. Controlled reduces exactly to its
first Yes/No token. Native's common prefix may contain the description already
present in the IMAGE question. Ties are incorrect. This conditional choice
metric measures discrimination, not unconstrained response formatting.
Freeze and census all prefixes/choice token IDs under the pinned processor
before any checkpoint validation. No target truncation or EOS supervision.

## Development objective and eligibility

The five general benchmarks are DEVELOPMENT data, disclosed as having informed
previous design decisions. LR selection uses four only: MMBench circular
Overall, NaturalBench G_Acc, HallusionBench qAcc and RePOPE macro F1.
AMBER never enters this LR selection.

For a common population, select on the **saved frozen-TRAIN-decontaminated
view**, with the unchanged saved exclusions for every checkpoint. Report full
views alongside. All values below are percentage points relative to that arm's
own seed-42 5e-5 result, never relative to another arm or R3.

Objective = arithmetic mean of the four headline deltas. A candidate is eligible
only if validation unit accuracy drops by at most 1.33 pp, RePOPE macro Yes-rate
changes by at most 2.0 pp in either direction, and each headline drops by at
most 1.0 pp. Boundaries are inclusive; calculations use unrounded values.
The 5e-5 reference is eligible with objective zero. Choose the highest eligible
objective; exact ties prefer 5e-5, then 2e-5, then 1e-4. Do not infer missing
results or select early. Existing baseline predictions are reused unchanged.

For each arm, if the selected LR differs from 5e-5 and its objective is strictly
greater than the arithmetic mean of the R3 three-seed max-minus-min spreads
for these same four headline metrics and saved-clean view, report and wait.
Part B2 must be complete before this comparison. No tuned seed-43/44 run or
additional tuned suite is automatically authorized. Otherwise report the
sensitivity result and retain the same-recipe comparison alongside it.

Frozen TEST, gold data and all proposed final held-out benchmarks are excluded
from training, selection and any interim evaluation. No criterion may change
after results. Paired item bootstrap intervals retain the existing protocol;
they do not replace training-seed spread or determine LR eligibility.
