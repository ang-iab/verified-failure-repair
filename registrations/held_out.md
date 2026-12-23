# Held-out benchmark registration

Recorded: 2026-10-27T04:26:04.369079+00:00

The owner selected these benchmarks and exclusions before BASE smoke inference. After reviewing the official smoke, the owner replaced the competence gate with pipeline checks and required a human-validated robust extraction tier. The October 26 amendment authorizes the named final checkpoints after this registration commits, including an official-only fallback if human/Muse validation fails. No held-out result may select or tune anything.

Registration mode: **OFFICIAL_AND_ROBUST**. Human/Muse agreement: **59/60**, required 57/60.
Pinned VLMEvalKit: `aec2f4e90d0b6a8c75384c8b55c1a0a81dd76fdd`. Base: `Qwen/Qwen3-VL-8B-Instruct` at `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`.
Native prompts, bf16, greedy, seed 42, max_new_tokens 4096, no training wrapper. Frozen exclusions are shared across checkpoints.

| Benchmark | Clean rows | BASE smoke rows | Registered official metric/scorer |
|---|---:|---:|---|
| MME | 2310 | 1472 | official Perception sum; official Cognition sum; Original MME calculation.py parser and metrics; pinned VLMEvalKit native inference. Harness Yes/No parser is a separately labeled diagnostic because it is not identical to the author parser. |
| CV-Bench-2D | 1260 | 400 | (official 2D + official 3D)/2; 2D=(COCO accuracy+ADE20K accuracy)/2; Pinned CVBench.evaluate(model=exact_matching), with official C.3 aggregation; report 2D/3D and task/source strata. |
| CV-Bench-3D | 1200 | 200 | (official 2D + official 3D)/2; 2D=(COCO accuracy+ADE20K accuracy)/2; Pinned CVBench.evaluate(model=exact_matching), with official C.3 aggregation; report 2D/3D and task/source strata. |
| MMVP | 300 | 200 | paired both-correct Overall; Pinned report_acc_MMVP; keep adjacent pairs intact and use built-in exact_matching. Report Average as secondary. |
| BLINK | 1772 | 1350 | official macro mean of 14 task accuracies; Pinned exact_matching label extraction; author eval_prediction macro aggregation. Generic harness Overall is micro and is secondary, never relabeled as the official macro. |

OFFICIAL preserves the registered scorer, with unresolved answers incorrect. MME uses author Acc + Acc+; CV-Bench gives equal weight to 2D/3D and COCO/ADE20K within 2D; MMVP uses pair accuracy; BLINK uses author macro with harness micro secondary.

ROBUST uses exact trimmed whole-response option literals (Yes/No for MME), otherwise locked Muse; NONE is incorrect. It is the cross-model comparison tier. Every reload requires fresh 50/50 reproduction on admitted 0/6 or 1/6, with one instance. Every checkpoint has a seeded 200-literal canary, or all literals if fewer. Any disagreement halts. The extraction gate requires zero PARSE_FAIL across every response. Mapping uses fully resolved independent units only: exclude a whole unit if any response is NONE, then apply one-sided lower-tail exact binomial p < 0.01 only to strata with at least 30 resolved units. Smaller or empty resolved strata are reported without a mapping gate. NONE remains incorrect in every score; score populations and denominators never shrink.

The blinded sheet used seed 20261023: 28 BLINK, eight each MME/CV-Bench-2D/CV-Bench-3D/MMVP, with 30 officially unresolved responses. Human labels and extraction settings were not changed.

The owner approved the resolved-unit mapping denominator after reviewing BASE BLINK IQ_Test: 14/100 correct with 59 NONE triggered the previous gate, but the resolved 14/41 responses had no below-chance signal. All 59 NONE outputs reconstructed to the 4,096-token cap. A mapping gate detects label or option-mapping bugs; truncation before a committed answer is not a mapping error. This post-smoke amendment is disclosed, and the original failed gate, outputs and metric values are preserved.
Report NONE and target generation-cap-hit rates per stratum and checkpoint alongside both tiers. Prefer actual generated token IDs; distinguish historical decoded-text reconstruction and its inability to recover discarded EOS tokens. Diagnostic strata retain the original category/option-count or paired-task definition. These diagnostics never exclude responses from scores or tune checkpoints.

Final Tier A: BASE, R3, UV42, MI42, VBC42, VBN42, S2, S4. Final Tier B: R3b, R3c, VBC43, VBC44, VBN43, VBN44, MI42b, MI42c, UV43.
Report paired image/evaluation-component bootstrap 95% intervals against R3 (2,000 replicates, seed 20261014), and means/ranges only for complete three-seed families. These intervals describe item uncertainty, not training-seed uncertainty.

The former above-chance competence gate was superseded after BASE review; archived predictions and official scores remain intact. The frozen smoke populations retain seed 20261021. Residual limitations include unknown pretraining overlap, perceptual-hash misses, incomplete lineage and thin held-out hallucination coverage. No extra hallucination benchmark was added. Frozen failure TEST content was not opened.

[Release versions, licensing and exclusions](PROPOSAL.md). [Scoring amendment](AMENDMENT_20261023.md). [Resolved-unit gate amendment](AMENDMENT_20261026_RESOLVED_GATE.md). [October 26 authorization](../first_arxiv_20261026/OWNER_AMENDMENT.md).

```json
{
  "protocol_sha256": "7648501cdc4cb43f586f3f235fa6d46a712b7e7982eb0f9891338854a6308ab6",
  "inputs": {
    "outputs/heldout_benchmarks/proposal_v2/row_audit.jsonl": "df41c13a865b78321f5a6af9af1331b86e83e4a482cdd81cd8738a4199b7b0cf",
    "reports/heldout_benchmarks/PROPOSAL.md": "53c88a488264c4f0976980b1b2fb057e62dc3c52f35ad5b7f2e6a4327c72fb3e",
    "outputs/heldout_benchmarks/proposal_v1/data/MME.tsv": "3b6c914445710ce582ffb51ef8c6c410783ea52e8c517b0a33dbdc26c64ed680",
    "outputs/heldout_benchmarks/approved_v1/exclusions/MME.json": "de9a131ee1e1f01d171d109e78a3664c34603da5f366801a38d59b76e03d9975",
    "outputs/heldout_benchmarks/approved_v1/sampling/MME.json": "dd35f306b11cd81b28986737ad0d42f34c2caf254c2ef0670cc2f0482312ca07",
    "outputs/heldout_benchmarks/proposal_v1/data/CV-Bench-2D.tsv": "4b1d4fdfef96e01ef85c743ff25ded6de0d8909c4b3c8f177d19d071e1a5e865",
    "outputs/heldout_benchmarks/approved_v1/exclusions/CV-Bench-2D.json": "7ed3b038286082701587cf7459dd22900ebecadd418fac2ce7c17461a51bade6",
    "outputs/heldout_benchmarks/approved_v1/sampling/CV-Bench-2D.json": "17a71ac94776789575eda653ca9e9f9f776dcbae2eaa034ddd38a88585a68f3f",
    "outputs/heldout_benchmarks/proposal_v1/data/CV-Bench-3D.tsv": "11c7debda31275b382017e6cf287b995efe809b4246dbaabd6e4ac5496cead17",
    "outputs/heldout_benchmarks/approved_v1/exclusions/CV-Bench-3D.json": "b75b1056322dd0512be1b6e4496f1e070e05b895d525338d4eb20b39d477d07e",
    "outputs/heldout_benchmarks/approved_v1/sampling/CV-Bench-3D.json": "8d4ade97ff929478940521aa0b7091acf0e95ffd2b6c9f4787d480b6da424b0c",
    "outputs/heldout_benchmarks/proposal_v1/data/MMVP.tsv": "225204bbb168fc963c59dca4fdd916d63ebe22471ab803a84aa96fdd7e57162c",
    "outputs/heldout_benchmarks/approved_v1/exclusions/MMVP.json": "97ea8261e3765375ec272efb7fb353cd9dec4ad0f95d23aa4bcc87517ac3987e",
    "outputs/heldout_benchmarks/approved_v1/sampling/MMVP.json": "b4f7784aa9fcdd3193ef71224c86262548305170677a4b1c9770973bd6077a0d",
    "outputs/heldout_benchmarks/proposal_v1/data/BLINK.tsv": "fa2190bcb4e80d25af9ff778caae60ee02ae37b9d0f40bdbc3483cfdf328107c",
    "outputs/heldout_benchmarks/approved_v1/exclusions/BLINK.json": "d3f95fb7c1eeb2a6f07b23079a7be4913dbb92e5a4f82ad33ffdcd8db3e6628f",
    "outputs/heldout_benchmarks/approved_v1/sampling/BLINK.json": "6421c430f68388fde4428fb9275518a6bce2d7a89043cc94f4a45e63591da50a",
    "outputs/heldout_benchmarks/proposal_v1/primary_sources/MME/tools__eval_tool.zip": "b8125e2a7c3418e5761c12b3cfe4f1624b3c53ba44009e75b7d3f797d3d8acee",
    "outputs/heldout_benchmarks/approved_v1/scorers/MME_calculation.py": "66f154c0d3568cdd0c95b7d3e6b5a4b10cd393c71463328352c8c417c20a0607",
    "outputs/heldout_benchmarks/proposal_v1/primary_sources/BLINK/eval__evaluate.py": "3d73b4534bd6a0c6ec133de6f318bf0019582f79327290ea6d34f9f347ad4f82",
    "third_party/VLMEvalKit/vlmeval/dataset/image_base.py": "e7b199f3daf2b07f374b147f87d7b57395efbd0d960b644fd79353d54f9b9724",
    "third_party/VLMEvalKit/vlmeval/dataset/image_mcq.py": "7d8bdf897d3d4f87d9d95e51f4dba60648576a0c072a9834f3938bfb17419a2e",
    "third_party/VLMEvalKit/vlmeval/dataset/image_yorn.py": "ee2eed4f2e155f5ae1ce1422d2d8f7b80a8180dfffff272755b586315dabead1",
    "third_party/VLMEvalKit/vlmeval/dataset/utils/multiple_choice.py": "39188c274e60899ceeff9f4180cbf0f9c798dd8954da0f9dccc85da0951d54c6",
    "src/external_benchmarks/vlmeval_qwen3.py": "1f42ff080b4a04de027e0d2256721f0a2f75f4fa33144d59fb815cf579a08c3f",
    "outputs/upweight_external_eval/final_metrics.json": "f88efde78c47591ee21e626d1623d311cd48a9f29b3bb29363260bc7328d2885"
  },
  "robust_inputs": {
    "configs/external_benchmarks/muse_extractor_v2.json": "ab2e20481eb126d80bc7072f194d24b07adaa8ac7d85d2edd0a82401bb7eb2eb",
    "configs/external_benchmarks/muse_prompts_v2/negvqa.txt": "6220f7d4feab9f60a727db8984cd3ae0521ecead623d5b3b223f567948e3dffa",
    "configs/external_benchmarks/muse_prompts_v2/vismin.txt": "6220f7d4feab9f60a727db8984cd3ae0521ecead623d5b3b223f567948e3dffa",
    "outputs/heldout_benchmarks/approved_v1/protocol.json": "7648501cdc4cb43f586f3f235fa6d46a712b7e7982eb0f9891338854a6308ab6",
    "outputs/heldout_benchmarks/approved_v1/sampling/BLINK.json": "6421c430f68388fde4428fb9275518a6bce2d7a89043cc94f4a45e63591da50a",
    "outputs/heldout_benchmarks/approved_v1/sampling/CV-Bench-2D.json": "17a71ac94776789575eda653ca9e9f9f776dcbae2eaa034ddd38a88585a68f3f",
    "outputs/heldout_benchmarks/approved_v1/sampling/CV-Bench-3D.json": "8d4ade97ff929478940521aa0b7091acf0e95ffd2b6c9f4787d480b6da424b0c",
    "outputs/heldout_benchmarks/approved_v1/sampling/MME.json": "dd35f306b11cd81b28986737ad0d42f34c2caf254c2ef0670cc2f0482312ca07",
    "outputs/heldout_benchmarks/approved_v1/sampling/MMVP.json": "b4f7784aa9fcdd3193ef71224c86262548305170677a4b1c9770973bd6077a0d",
    "outputs/heldout_benchmarks/approved_v1/smoke/BLINK/BASE.xlsx": "230dd495cd9e124ae8ca794f7a85637742b8e192faf3e2473d88509a3458a9c5",
    "outputs/heldout_benchmarks/approved_v1/smoke/BLINK/inference_complete.json": "9ce9fc26411820699d1174ecaf0ba1960f9fae2a3142bd7fb0b24f8b45bbb96e",
    "outputs/heldout_benchmarks/approved_v1/smoke/BLINK/predictions.jsonl": "9a7b60035e57f1f30a517469116d7336606fae8ceea6f97d7d7ea9a8631b7af8",
    "outputs/heldout_benchmarks/approved_v1/smoke/BLINK/scores.json": "cc3a630a6101ff89bc5a2cc271fda3b2eee1489b63e6d6727ec04d188f8d2c20",
    "outputs/heldout_benchmarks/approved_v1/smoke/CV-Bench-2D/BASE.xlsx": "d7e8e04d634ec7b68a0587cc6cf203e90c86c92e9bd34a48cc8894c0744052f4",
    "outputs/heldout_benchmarks/approved_v1/smoke/CV-Bench-2D/inference_complete.json": "b6d545f8a8c3604447e67b7abe335f3b5cf32b52274b771ff89a3e304957c6a9",
    "outputs/heldout_benchmarks/approved_v1/smoke/CV-Bench-2D/predictions.jsonl": "9901d1c6e8e6389e0cc4311a9870421500fb1ab656f554fdee29ab28e7fc464a",
    "outputs/heldout_benchmarks/approved_v1/smoke/CV-Bench-2D/scores.json": "3e0a902eb52c2c6091d336195224e7cd22b494825fd72c5bd9a543e265bbf3cb",
    "outputs/heldout_benchmarks/approved_v1/smoke/CV-Bench-3D/BASE.xlsx": "3b93b79cccd11f8bc8849d1e33c229ee2156664334281d58153011e8b0b490e3",
    "outputs/heldout_benchmarks/approved_v1/smoke/CV-Bench-3D/inference_complete.json": "ca14f82b0601b6c3560a5e1c508370f017899c201782924a0f8e413646fa8e20",
    "outputs/heldout_benchmarks/approved_v1/smoke/CV-Bench-3D/predictions.jsonl": "b1426eb03a0e9668c2f3a263bddc68825762db31af0402e6d255924d886d832b",
    "outputs/heldout_benchmarks/approved_v1/smoke/CV-Bench-3D/scores.json": "0931076cfe437d1d18457f33ace8143e873e29bf6e367277e41a9527a5269136",
    "outputs/heldout_benchmarks/approved_v1/smoke/MME/inference_complete.json": "52192af4d7d0359fc30a825f6df85af514ae035c178ea77ed7459e8de97d8ca9",
    "outputs/heldout_benchmarks/approved_v1/smoke/MME/predictions.jsonl": "3ba2a743a62dd0040f0c218c954a08f3df3c67bc3578152044eeabf462dc9f0b",
    "outputs/heldout_benchmarks/approved_v1/smoke/MME/scores.json": "86b82517d85236a2e8da40e812c6848752c06cbd0a5820032f33fcec11bba469",
    "outputs/heldout_benchmarks/approved_v1/smoke/MMVP/BASE.xlsx": "3033b759ae79e84577cb3cf62aa52d13751ef601f8ece188becc39c7b0ea76cb",
    "outputs/heldout_benchmarks/approved_v1/smoke/MMVP/inference_complete.json": "1a6846072f029dc717e6c120a7538b3faecda0f012da3b218c0b21862a2af77f",
    "outputs/heldout_benchmarks/approved_v1/smoke/MMVP/predictions.jsonl": "5a0d27e1615075897b2a8acf8e7e6136b6d13ed070422be469aed05de3426f93",
    "outputs/heldout_benchmarks/approved_v1/smoke/MMVP/scores.json": "db1be656cd606ca85efc554ce0a6b2b7e5b2686b51e2377fe4d5279dc38b5a48",
    "outputs/heldout_benchmarks/proposal_v1/data/MME.tsv": "3b6c914445710ce582ffb51ef8c6c410783ea52e8c517b0a33dbdc26c64ed680",
    "scripts/replication/heldout_robust_v2.py": "0aaed622e0d71eb440a0c768ff854b22079622e4b6bb546afc4446c56676ce5c"
  },
  "binding_sha256": "6fbab622226c4fa6b0b8343ff25b6daae0b12582b00ff71ca123097f28ba67b4",
  "validation": {
    "binding_sha256": "6fbab622226c4fa6b0b8343ff25b6daae0b12582b00ff71ca123097f28ba67b4",
    "disagreements": [
      {
        "human": "A",
        "muse": "NONE",
        "parse_error": null,
        "review_id": "review_07"
      }
    ],
    "exact_agreement": 59,
    "extractions_sha256": "f0f3b45cafc6faa6fdf2dbb80910b4da49ee77c66a4764b332ffab51c4cf70d9",
    "human_sha256": "37d98eef7c9deb3ffdef43befe29e56c1ca88ee484b96197c6bd453f727d80f9",
    "n": 60,
    "passed": true,
    "required": 57,
    "time": "2026-10-26T09:18:48.828750+00:00"
  },
  "smokes": {
    "mode": "OFFICIAL_AND_ROBUST",
    "passed": true,
    "benchmarks": {
      "MME": {
        "path": "outputs/heldout_benchmarks/smoke_gate_v3/MME/scores.json",
        "sha256": "6853e43199662c03ec173a7b7bf91f693c9aac4f37d2d8750396d27036e32398"
      },
      "CV-Bench-2D": {
        "path": "outputs/heldout_benchmarks/smoke_gate_v3/CV-Bench-2D/scores.json",
        "sha256": "6cbe576d74493048fdf6169f9ce461d0dd3b712737505d9ccabdc4b88cecdcf7"
      },
      "CV-Bench-3D": {
        "path": "outputs/heldout_benchmarks/smoke_gate_v3/CV-Bench-3D/scores.json",
        "sha256": "88fcaa18b53817d531d767d724923871addd5cdd7613eeeec509428820f12379"
      },
      "MMVP": {
        "path": "outputs/heldout_benchmarks/smoke_gate_v3/MMVP/scores.json",
        "sha256": "4bf03e4eb86939b7adbb6aad42d5db1b39e2daa0f3a16b2efce15ed30e3f5225"
      },
      "BLINK": {
        "path": "outputs/heldout_benchmarks/smoke_gate_v3/BLINK/scores.json",
        "sha256": "77731b996ee136a0bf599bd1755c42de8e21feee5c7fbae1c8e5dda085b72921"
      }
    },
    "validation_sha256": "77cfd4e03d29346871f98af73c2f173c6a1d671227b862c2864f0dba21e5a32d"
  }
}
```
