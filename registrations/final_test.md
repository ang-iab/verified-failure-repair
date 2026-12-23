# Final frozen-failure TEST evaluation

Registered: **2026-11-02T08:37:58Z / November 2, 00:37:58 PST**, before
any final-campaign TEST prediction or adapter score. Owner authorization:
November 2 final TEST task, after the HP adoption outcome KEEP_REFERENCE.

## Registration search and scope

No registration for this final frozen-v1 adapter TEST comparison was found.
The August 15 [blind diagnostic](../../blind_diagnostic/PREREGISTRATION.md)
registered BASE on frozen VAL/TEST, including REAL/ZEROED/NOISY, not final
adapters. Older Week-7/8 sealed-test manifests refer to the different
1,050-pair three-type population, not frozen v1's 1,500 pairs. The gold
registration concerns a different human-labeled population. None supplies
an adapter registration for this task. Their artifacts remain intact.

Earlier frozen TEST access for release validation, exclusion construction and
the BASE diagnostic is disclosed, not erased. This owner decision now permits
the specified final checkpoints to read and score frozen TEST. It does not
authorize TEST access by tuning, training, mining, or other experiment tracks.

Use every row of `data/frozen/v1/test.jsonl`: **1,500 pairs, 3,000 cells,
300 pairs per failure type**. Expected SHA-256:
`da5449dd495c1771278029fc2509587336045de8a85379ac966125b169182564`.
Keep stored questions, images and canonical answers unchanged. No exclusions,
subsampling, new templates, alternate labels, or post-score filtering.
This remains a failure-conditioned repair evaluation, not unconditioned gold
accuracy or an off-template test.

## Locked checkpoints

Exactly fifteen checkpoints: BASE; R3 seeds 42, 43, 44 (source IDs U2, R3b,
R3c); UV42 and UV43; VB-controlled seeds 42, 43, 44 (VBC42/43/44);
VB-native seeds 42, 43, 44 (VBN42/43/44); MI42 seeds 42, 43, 44
(MI42/MI42b/MI42c). R3 is hash-identical to U2, not another model.
Use their completed final adapters from the existing gold checkpoint roster;
pin weight/config/resolved-config hashes in a separate TEST launch manifest.
Do not add S2/S4, share-sensitivity, HP candidates, or seeds 45/46.

BASE is evaluated first under the identical final execution path so all
conditions share the same bindings and preprocessing checks. The historical
BASE TEST diagnostic remains provenance and is not overwritten.

## Same decision protocol as internal VAL

- Qwen/Qwen3-VL-8B-Instruct; model and tokenizer revision
  `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`; Transformers **4.57.6**;
  bf16, SDPA, one visible GPU, batch-one forwards, inference seed **42**.
- Reuse `scripts.lora.run_eos_supervision_experiment._load_evaluation_model`
  and `src.failure_mining/binary_answer_scorer.BinaryAnswerScorer` unchanged.
  No gradient computation, generation, custom answer extraction or Muse.
- Exact `terse_v2` prompt, with the original question inserted verbatim:

  ```text
  Answer the question based only on what is visible in the image. Answer Yes or No.
  Question: {question}
  ```

- Installed pinned processor/chat template; normal RGB conversion and dynamic
  resolution. Compare first-position log probabilities of Yes **9454** and
  No **2753**. Preserve VAL's tie tolerance: absolute Yes-minus-No logprob
  difference **<= 1e-8** is a tie, with no predicted answer, scored incorrect.
  This includes exact ties. Count ties separately by checkpoint/condition.
- Conditions: **REAL** and **ZEROED** only. ZEROED is an all-black RGB image
  with the exact original pixel dimensions, passed through the same processor.
  Assert equal visual-token counts, grids, tensor shapes and input token IDs;
  processed image tensors must differ. Assert adapter inputs equal BASE inputs
  for the same condition. Fail on nonfinite inputs/logits or token-ID drift.
- Save both decision logprobs, their signed margin, prediction and correctness,
  pair/cell identity, source/protocol hashes and actual physical GPU. Flush and
  fsync every completed cell. Resume only compatible, validated outputs.

There is no P1 prompt condition, NOISY condition, or generation axis in this
registration. Those belong to other separately registered studies.

## Reporting and fixed uncertainty protocol

Report sighted pair accuracy (both cells correct), ZEROED pair accuracy, and
sighted-minus-ZEROED pair gap, overall and separately for all five failure
types. Also retain cell accuracy, tie counts and margins as diagnostics.
Show each training seed separately; give complete three-seed family means
and ranges and UV's two-seed mean/range, without imputing missing checkpoints.

Use a paired **pair-cluster bootstrap**, **2,000 replicates**, seed
**20261014**. Resample pairs with replacement within each failure type for
overall estimates and within the relevant type for per-type estimates. Both
cells, both image conditions and all checkpoints move together. Report
percentile 95% intervals for pair accuracy and gap, and checkpoint-minus-R3
seed-42 deltas. A gap is recomputed inside each draw. This matches the existing
paired resampling method; the owner's TEST bootstrap seed is 20261014, not
the separate gold registration's 20261026. Item intervals do not measure
training-seed uncertainty. No score, gap, interval or tie count triggers model
selection, recipe adoption, additional seeds, or a changed evaluation policy.

## Gold/Muse priority, resources and recovery

Do not launch before the core gold block (BASE through MI42 seeds 42--44)
has completed. Do not displace remaining gold jobs either: the TEST dispatcher
yields while the gold queue has pending work, an active worker, or a priority
reservation. TEST uses only this session's existing single GPU slot and shared
GPU locks. Allowed physical GPUs: **1, 2, 3, 4, 5, 7, 9**; never 0, 6 or 8.
Respect the parallel session's Muse reservation and running work. Recheck
headroom immediately before each model load; poll every five minutes without
preemption. No second model or Muse instance is launched by this task.

Use the established 24-GiB minimum free-memory admission for batch-one binary
evaluation, subject to the shared locks and Muse priority. Intact-cache OOM is
a resource wait, not loss of progress. Corrupt completed output, CUDA assertion,
or scientific invariant failure halts this track. A resumed stage may migrate
only after twenty saved cells reproduce input/decision-token identities; on
mismatch retain the original placement and wait. Preserve incident receipts.

The registration must be committed before any new TEST inference/scoring. Pin
the registration commit and implementation/input hashes in the launch manifest.
No frozen data, adapters, templates, replay, recipes, README.md or
RESEARCH_PLAN.md are modified. Results and launch records go to
`reports/frozen_test/v1/`; new outputs to `outputs/frozen_test/v1/`.

The recipe is final: **KEEP_REFERENCE**. TEST results are final reporting only.
