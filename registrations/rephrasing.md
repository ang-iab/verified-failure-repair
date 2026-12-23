# Reviewer-response evaluation campaign

Registered: 2026-11-03T04:36:05Z (November 2, 20:36 PST).
Owner authorization: November 2 reviewer-response instructions. This registration
precedes every new inference/API request in this campaign. Existing completed
gold, TEST and prompt-robustness results are already known and are disclosed as
reused evidence, not prospectively unseen results.

The recipe remains R3/VFR, HP decision KEEP_REFERENCE. No TEST, gold or
robustness result may change a recipe, checkpoint, configuration, threshold or
additional-training decision. No training is performed by this campaign.
Existing registrations, raw predictions, scores, labels and annotations remain
unchanged. New artifacts use `outputs/reviewer_response/v1/` and
`reports/reviewer_response/v1/`.

## Shared prediction protocol and resources

Use the unchanged Qwen/Qwen3-VL-8B-Instruct model/tokenizer revision
`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, Transformers 4.57.6, bf16, SDPA,
batch one, inference seed 42, eval/no-gradient mode, native pinned processor and
chat template. Reuse `_load_evaluation_model` and `BinaryAnswerScorer`; compare
Yes 9454 versus No 2753. Preserve absolute logprob tie tolerance <=1e-8:
no prediction and incorrect. Save both logprobs, signed margin, tie status,
question/image identities, hashes and physical GPU. No text generation, Muse,
new answer extraction, or changed model weights.

P0/terse_v2 remains primary:

```text
Answer the question based only on what is visible in the image. Answer Yes or No.
Question: {question}
```

P1/mining_v1 is secondary:

```text
Answer the question using only one word: Yes or No.
Question: {question}
```

P1 template SHA-256:
`46e566d2dfc74d47dd20507c1f1090b16ae33486d4463e5f3d9ed4203c75631a`.
ZEROED is black RGB at the exact original pixel dimensions through the normal
processor. Reuse completed predictions only after checking their population,
checkpoint, prompt, condition, scorer, labels and output hashes.

Every GPU stage must enter the shared coordinated scheduler, ahead of Tier B,
within its **four-GPU total** and existing placement, measured-headroom,
disk, retry, shared-lock and Muse rules. Preserve active workers. This campaign
does not run an independent GPU dispatcher. Resource OOM with an intact cache
is a wait; assertions, corrupt completed work or scientific invariant failures
halt only the affected track. Flush each prediction durably and resume by
bound pair/cell identity. Do not load Muse. Commit registrations before launch.

## 1. Gold: all arms

Keep `data/gold/v1/pairs.jsonl` and its manifest unchanged: the owner's blind
Yes/No answers are gold, with no adjudication or fallback to stored labels.
Reuse the 22 completed checkpoint evaluations. Extend to U4, U6, U8, R1, R2,
R4 and R5. Retain BASE; all five VFR/R3 seeds 42--46; UV42/43; VBC42/43/44;
VBN42/43/44; all five MI42 seeds 42--46; S2/S4; and VBC-share42. Add the
prospectively authorized random-pairs and replay-only controls only after their
final adapter paths, hashes, training seed and completion receipts are supplied
by session 1. Never substitute a historical replay-only checkpoint.

Preserve the registered conditions: primary P0 REAL/ZEROED, secondary P1 REAL;
full frozen population primary, stored-label `agrees` subset sensitivity.
Report per type/overall cell and pair accuracy; regression among BASE-correct
cells/pairs and fixes among BASE-wrong cells/pairs, including numerator and
denominator counts; blind accuracy and sighted-minus-blind gaps. No pair is
dropped because of any model result.

**New uncertainty amendment:** image-level paired cluster bootstrap,
2,000 replicates, seed 20261026 (gold's registered seed). Union canonical image
identity, normalized path, SHA-256 and perceptual hash; preserve every pair,
both cells, all conditions and models within each sampled image cluster.
Sample clusters globally with replacement; compute per-type statistics within
the same draws so images spanning types are not split. Recompute conditional
regression/fix denominators in each draw. Report percentile 95% intervals for
absolute metrics and deltas versus VFR/R3 seed 42. Zero-denominator draws are
reported, not imputed. Existing pair-bootstrap reports remain intact; this
requested image-cluster analysis is separately labeled. Training-seed means
and ranges do not replace image-level intervals.

## 2. Frozen failure TEST extension

The registered 15-checkpoint evaluation has already completed. Preserve its
predictions, results, tie rule and original paired-pair bootstrap. Extend to
the nine Table 2 checkpoints S2, S4, U4, U6, U8, R1, R2, R4 and R5, plus the
two new controls when available. Use all 1,500 TEST pairs, P0 REAL/ZEROED only;
no P1 TEST condition. Report cell/pair repair accuracy, blind accuracy and gap,
overall/per type. Preserve original paired intervals (2,000 replicates, seed
20261014) and additionally provide the image-cluster sensitivity defined above,
using TEST seed 20261014. Never select on either analysis.

## 3. Controlled mining-prompt VAL rescoring

The original ten-checkpoint prompt study is complete and is reused, not rerun.
Cover BASE and the final families: VFR/R3 seeds 42--46; UV42/43; VBC42/43/44;
VBN42/43/44; MI42 seeds 42--46. Add both new controls when available. For
missing checkpoints run P1 REAL and ZEROED under the identical scorer. Reuse
their bound P0 VAL results for comparisons. Report ties and margins. BASE P1
already has zero passing pairs, so the conditional original-miner rerun is not
triggered. No alternate prompt becomes primary.

## 4a. Shuffled-image VAL probe

Roster: BASE; VFR/R3 seeds 42/43/44; UV42; S2/S4; U4/U6/U8; R1/R4;
VBC42/VBN42; MI42; then the two new controls. All 1,500 original VAL pairs,
original labels/questions, P0. Freeze one donor-pair permutation, seed
20261102, before any probe inference; all checkpoints use it. Derange within
failure type and require donor/recipient to have distinct unioned image
identities, not just distinct pair IDs. Both cells share the donor image.
Use each donor's unmodified real image through the normal processor: its native
dimensions may differ from the recipient's; record both dimensions/visual token
counts and disclose this limitation. Do not silently resize or alter pixels.
Publish the complete hashed donor mapping and reuse it across arms.

Report shuffled cell/pair accuracy against the original stored labels alongside
sighted and black-image scores, overall/per type. Shuffling does not create new
verified gold labels: accidental agreement with the recipient fact is possible.
Image-cluster uncertainty keeps connected recipient/donor image components
together; report cluster sizes and any loss of effective sample size. This is
a diagnostic, not an image-free ceiling or a selection criterion.

## 4b. Counterbalanced/rephrased VAL probe — presentation gate

Same roster, P0 REAL/ZEROED, original verified labels. Counting uses exactly
`Is the number of {plural_noun} in the image exactly {n}?`, digits, the existing
explicit plural map, and a seeded false number unequal to the true count.
Owner requested false numbers 1--9. Inspection before inference found VAL true
counts only 1--7, so 8/9 would be negative-only cues. This conflict is disclosed
for owner resolution; **do not launch this probe until resolved**. No claim of
eliminating all numeral-frequency priors is permitted.

Two new meaning-preserving question surfaces for each other type will be shown
to the owner in `REFORMULATION_TEMPLATES.md` before inference. Use operator/
stored-slot/polarity metadata, never guessed visual facts or negation string
matching. Assign one surface per pair, seeded and balanced within type, never
by answer; both cells use it. Verify none of the rendered questions occurs in
the repair TRAIN questions. Record assignment and semantic checks. Rephrasing
changes question strings only; it does not regenerate explanations or labels.
Bind the final template text/hash and counting decision in an amendment before
inference. Report both surfaces' marginals and per-type REAL/ZEROED scores.

## 5. Committee reliability

Use the current final three judges, exact configured prompts and 2-of-3
question-level majority, both questions independently. All judge outputs must
be operationally complete before the pair-level keep rule. Pin actual resolved
model IDs and prompt/config hashes; never expose stored labels, target-model
outputs, failure status, other votes or human labels to a judge. Use the existing
committee runner/provider adapters and safe secrets loader. New cache/raw/state
paths only; no secret values in logs or manifests. No model substitution on
provider failure; incomplete operational calls remain separate from rejection.

### 5a. Historical human-audit replay

Inventory every earlier non-gold pair-validity/target audit with recorded human
annotations, deduplicate exact image-question pairs and preserve all annotation
provenance. Exclude gold annotations and unrelated choice-extractor validation
sheets. Re-run the final committee on all eligible audited pairs, including
target-quality-only audits, but **do not silently convert explanation quality
to binary label validity**. Compute keep precision/recall on cohorts with
explicit human validity labels or both human question answers. Report missing,
ambiguous, conflicting, quality-only and aggregate-only annotations separately.
An explicit ambiguous/Can't-tell answer is human non-keep, not a guessed label.

Show the matched historical 100-pair comparison next to its recorded earlier
precision 32/40 = 80.0% and recall 32/45 = 71.1%; also report each compatible
cohort and the deduplicated union. Use 2,000 pair-cluster draws, seed 20261102,
shared between old/new committee on matched items. No claim of independent
human ground truth or unbiased population prevalence from selected audits.

### 5b. Fresh blind committee audit

Target 150 never-human-labeled pairs, 30/type, stratified 15 final-committee-kept
and 15 rejected/type; TRAIN image identities only. Freeze selection using seed
20261102. Pin population/stratum sizes and inclusion probabilities; report
sampling shortfalls rather than substituting gold/VAL/TEST images. Refresh
current-committee votes for selected fresh items if the archived judge/model/
prompt identity does not match, before defining the final decision strata.
Add 30 previously owner-labeled pairs, also TRAIN-image only, selected by seed,
using the same answer rubric. If fewer comparable old TRAIN pairs exist,
report the shortfall; do not invent test-retest labels.

Mix the 180 pairs in one blinded presentation sequence. Show the image and
question(s), collect Yes/No/Can't tell and optional notes; hide stored labels,
votes, model outputs, selection stratum, repeat status, running agreement and
all progress counts. Preserve a back/edit control without revealing answers
from previous presentations. New append-only annotation file; existing human
labels remain read-only. Use a free port other than 8511/8513.

After every requested verdict is recorded, compute fresh-pair keep precision/
recall (pair-cluster intervals, raw stratified sample and design-weighted
population estimates separately), per type and overall. Test-retest uses only
the 30 repeated historical pairs and the same explicit question-answer rubric,
with denominators and Can't-tell handling disclosed. No gold labels enter
this analysis. Human completion time remains an external dependency.

## Reporting and gates

Record registration commit, every source/checkpoint/output hash, reuse versus
new-inference counts, measured throughput, scheduling waits and expected finish
windows. Publish partial results with pending rows, never imputed zeroes.
Question-template/counting approval gates only probe 4b; missing new controls
wait without blocking existing checkpoints. Human completion gates the fresh
audit's reliability report only. Keep completed earlier artifacts unchanged.
