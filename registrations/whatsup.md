# GSR-VLM workshop evidence registration, v1

Recorded: 2026-11-09 01:10 PST (2026-11-09 09:10 UTC); the Git commit records
the registration's effective time before any new result.

Owner decision: the paper targets the AAAI-27 GSR-VLM workshop long-paper
deadline, November 19 AoE; there is no CVPR submission. This registration adds
work without cancelling existing work. It supersedes the former six-GPU
ceiling with four concurrent GPUs, including Muse. Existing admission,
measured headroom, 120-second polling, disk guard, placement, reproduction,
canary and track-scoped failure rules remain in force. No training is added.
The earlier snapshot and historical registrations remain unchanged.

The machine-readable protocol is `configs/campaign/workshop_gsr_v1.json`.
Input digests are in `outputs/workshop_gsr_v1/registration_inputs.json`.
New artifacts go only under `outputs/workshop_gsr_v1/` and
`reports/workshop_gsr_v1/`; old scores, data, recipes and prompts are immutable.
Registrations must be committed before new task 2, 3, 4 or 6 results.

## Task 1: saved-output spatial breakdowns

Every table and machine-readable result is labelled **post hoc breakdown of a
registered benchmark**. Use frozen held-out plans/exclusions and saved labels;
do not re-extract. Robust seed-42 results are included wherever complete, with
an explicit missing-population inventory; R3 seeds 43/44 official results are
a separate seed-spread reference. CV-Bench splits use released category labels
(Relation, Count, Depth, Distance). Relation axes use the answer options:
left/right versus above/below; unexpected options are reported separately.
BLINK retains all fourteen released categories. Report n and arm-minus-BASE
paired percentile intervals, and RP42-minus-U2 when available. Reuse the
registered shared image/evaluation clusters, 2,000 draws, seed 20261014.
Subset accuracies are question-weighted, not the weighted overall CV score.

VisMin IMAGE uses the unchanged 622 relation groups and saved labels for BASE,
R3 seeds 42–46, MI42 seeds 42–46, UV42, RO42 and RP42. Reuse the original
diagnostic's ordered caption-keyword buckets: left/right, then above/below;
collapse remaining buckets to other. Report paired accuracy, valid-opposite
caption sensitivity, and paired/sensitivity conditional accuracy. Report gross
BASE-correct/R3-42-wrong losses, reverse fixes, net change and population shares.
The historical 169 refers to net loss, not gross losses; verify this from rows.

## Task 2: control held-out completion

Reuse the already registered RP42/RO42 held-out queue and all completed outputs,
with no duplicated inference. Complete CV-Bench 2D/3D and BLINK robust scoring
using the frozen Tier A protocol, literal-first routing and 200-literal canary
(or all literals if fewer). NONE remains wrong. Use the same registered paired
bootstrap against BASE and U2. Existing MME/MMVP work remains queued. R0 is
optional, lowest priority. Any partial-result publication uses new paths and
does not alter the registered official or robust scorers.

## Task 3: What'sUp controlled images — prospective protocol

Source: [REDACTED person] et al., EMNLP 2023, `[REDACTED person]/whatsup_vlms`, commit
`7c1f2550eace32e7b8c77de5a792347c402960d1`. Use only Controlled_Images_A
(412 images, 103 object-pair groups) and Controlled_Images_B (408 images,
102 groups). Each released group has four photos. Download only the two
controlled archives and annotation files through the IDs in the pinned loader.
COCO_QA and VG_QA are excluded. Preserve captions, spelling and option order.
The repository has an MIT software license; no separate photograph license
has been located. Preserve the license and provenance; do not imply broader
image rights. Freeze image hashes and exclusions before any inference.

Decontamination: source identity, file SHA-256 and the existing exact perceptual
hash, with no new distance threshold, against all frozen training, replay v1/v2
train/validation, unverified training, RP42 training, MI replay, both images of
selected VisMin edit families, VisMin LR validation, frozen VAL, frozen TEST
identity/hash registry, and gold image-exclusion metadata. No TEST/gold question
or answer files are opened. Conservatively exclude the entire four-image
object-pair group if any member matches. Also report any cross-subset duplicate
group membership and cluster all photos of one object pair jointly. Missing
reference hashes or undecodable retained images block inference. The final
data manifest records all source hashes, group counts, exclusions and limits
(no fuzzy-match guarantee for heavily edited derivatives or unknown pretraining).

Format A is the pinned held-out ImageMCQDataset prompt style, with the question
`Which caption best describes the image?`, four labelled options and the exact
suffix `Please select the correct answer from the options above. \n`.
Rotate the original four-caption list cyclically right by 0, 1, 2, 3 positions;
the correct caption (released at index zero) therefore appears once in each
position. The image precedes the text as in the held-out harness. Greedy,
seed 42, bf16, pinned Qwen revision/Transformers and processor, cap 4,096;
no stop strings or training wrapper. Exact whole-response A/B/C/D after edge
whitespace stripping is direct; all other responses use the locked Muse
extractor and the registered batch-four/singleton-OOM fallback. Preserve
launch blocking, reproduction and per-checkpoint 200-literal canaries. NONE is
incorrect. A resolution rate below 95% is reported, not grounds to change rules.

Format B has two questions per image: `In the image, is there <caption>?`.
Keep the caption's initial article, lowercasing only its initial A/An; preserve
other wording. True caption is Yes; replace only the relation with its opposite
for No: `to the left of`/`to the right of`, `on`/`under`, `in front of`/`behind`.
Use P0 exactly: `Answer the question based only on what is visible in the image.
Answer Yes or No.\nQuestion: {question}` (the first two sentences share a space).
Score first-token Yes=9454 versus No=2753; exact equality is wrong. No generation
or Muse is involved in B. Both questions must be correct for an image pair hit.

Report A mean correctness across four rotations, images correct in all four,
and B question-pair accuracy. Also report opposite-relation image-pair accuracy
and object-pair four-image set accuracy; for A compute each within rotation,
then average. Report pooled, A/B subset, each relation and left/right combined,
with explicit denominators. Per-relation image-pair/set statistics are the
containing axis pair/full set, so symmetric partners have the same value.
Report unresolved and cap rates; ties count as unresolved for B.

Checkpoints, in order: BASE, R3, R3b, R3c, R3s45, R3s46, RP42, UV42, RO42,
VBC42, VBN42, then UV43, UV44, R0, VBN43, VBN44, VBC43, VBC44, MI42.
Do not use these results for selection. No prompts or extraction rules may
change after any result. A no-metric smoke on at most ten images is allowed.

Bootstrap: all photos/rotations/questions of one object pair form one cluster;
resample shared clusters jointly, 2,000 draws, seed 20261109, percentile 95% CI.
Primary contrasts are the R3 five-seed mean minus BASE for A pooled accuracy
and B pair accuracy, each also left/right only. Secondary: other arms minus
BASE (arithmetic seed means where available; report missing seeds), RP42 minus
U2, and per relation. Compute seed means inside each bootstrap draw; these
intervals measure item uncertainty, not seed uncertainty. CI wholly above zero
is transfer; including zero is no change; wholly below zero is regression.
Report every result, regardless of direction.

## Task 4: describe-first replication

Use the exact 1,244 tasks/622 groups from the registered R3 reasoning probe,
changing only checkpoint to BASE. Append the exact existing suffix:
`Describe what each image shows, then state which image matches.`
Reuse its native image order, processor, greedy seed-42 decoding, 512 cap,
locked extraction and scoring. As in that reasoning probe, all responses go
through Muse; no new literal parser. Report paired accuracy, caption
sensitivity, conditional accuracy and median generated tokens including EOS
beside the saved BASE native, R3 native and R3 describe-first results. Lower
priority: identical runs for R3b, R3c, R3s45 and R3s46. These are diagnostic
prompt interventions, not native benchmark replacements.

## Task 5: VBN42 MMBench

Read the existing pinned official MMBench-Dev-EN v1.1 circular score and saved
parse audit. Report full and frozen-training-decontaminated views explicitly;
do not substitute robust or whitespace-diagnostic scores.

## Task 6: final committee on the historical 100-pair human audit

The historical audit has 45 model errors, 37 wrong labels and 18 ambiguous
pairs. Before any new comparison, all 100 IDs were found in the completed
final-committee replay registered by session 2 (registration `cea334a2`,
`outputs/reviewer_response/v1/committee/historical/results.jsonl`). Reuse those
responses under the existing cache/resume rule, after validating all six cells,
exact prompt/model/gate identities and raw-response provenance. This is a
retrospective analysis of existing judgments, not a claim of prospective
independent validation or a fresh API experiment. No duplicate calls are made.
If a binding is incomplete or incompatible, report and do not substitute.

Final judges: Claude Sonnet 5 (`claude-sonnet-5`), Seed 2.1 Pro
(`[REDACTED endpoint ID]`), Gemini 3.6 Flash (`gemini-3.6-flash`). Preserve
`committee_gate_v4`, `committee_gate_v3_prompt_v3`, question-level two-of-three,
both majorities matching stored labels for keep, all three judges required,
blind independent questions, temperature/limits/provider settings and registered
one-retry rule. Maximum authorized logical scope is 600 cells plus registered
retries, not a general committee restart. Secrets are never printed or copied.

Report all 100 outcomes (kept, label disagreement, ambiguous), the 3x3 confusion
matrix against human labels, precision/recall for keeping model errors, and
wrong-label rejection fraction. Place the earlier Gemini-3.5 committee's
reported 80% precision/71% recall alongside with provenance and rounding
identified. Report successful cells, retries, recorded usage, available billed
cost and zero incremental API cost; do not invent dollar costs absent billing
metadata. Trace whether the audit informed the final design. Prior Stage-A GO
or calibration use makes this calibration evidence rather than independent
validation, even if the provider change had an operational motivation.

## Queue and reporting

Preserve running jobs and the existing controller's rephrased-probe jobs. CPU
tasks 1, 5, 6 and data preparation run immediately after registration. Reuse
control-held-out queue entries. New target priority is What'sUp BASE/R3 then
the checkpoint order above; BASE describe-first follows core spatial controls;
extra describe-first seeds and optional R0 held-out remain low priority.
All new Muse targets require an explicit registered dispatcher; install only
at a safe boundary with no discarded work and all reload gates intact. Until
then keep inputs queued, never mark extraction complete from raw predictions.
Every result binds all inputs and new artifacts by SHA-256. Publish dated
status, including incomplete items and conditional ETAs, without overwriting
prior scientific artifacts.
