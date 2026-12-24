# When Repair Accuracy Misleads

**Ang Qi and Yue Wang**

- When Repair Accuracy Misleads: Training a VLM on Its Own Failures. [arXiv:2611.32982](https://arxiv.org/abs/2611.32982)
- When Repair Accuracy Misleads: Spatial Gains and Hidden Costs in a VLM. GSR-VLM workshop at AAAI-27

Verified failure-driven repair (VFR) trains a vision-language model on pairs of questions it previously failed. Three LLM judges check the answers. The experiments measure repair on held-out failures, transfer to independently labeled questions and retention on other tasks.

This repository contains the evaluation records, predictions, table code, training pairs and experiment code. We distribute no images or base-model weights. The [trained LoRA adapters](https://huggingface.co/ang-iab/verified-failure-repair-adapters) are on Hugging Face under CC BY-NC-SA 4.0.

## Rebuild the tables

With Python 3.10 or newer, run this from the repository root. No installation, images, GPU, network or credentials are required.

```sh
python tables/reproduce.py
```

Each line compares a computed value with its reference. The command checks 1,596 entries across 16 arXiv and 19 workshop tables and writes CSVs to `results/`. Use `--table A1` or `--table W2` to select one. See the [table guide](tables/README.md) for coverage, data fields, upstream text recovery and optional paired intervals.

| Level | Available here | External requirements |
|---|---|---|
| L1 | All numbered tables from saved outcomes | Standard library only |
| L2 | Scoring, benchmark generation and answer extraction | Original images, models and [our adapters](https://huggingface.co/ang-iab/verified-failure-repair-adapters) or your own |
| L3 | Training pairs, replay and VisMin reconstruction, resolved recipes and trainer | Upstream data and one GPU per run |
| L4, approximate | Facts, pair generation, mining, committee, targets and splits | COCO, GQA, a base model and three paid judges for new votes |

The [registration index](registrations/index.csv) links the dated protocols and amendments. [The arm map](tables/arm_map.csv) relates historical identifiers to the names used here.

## Run the experiments

Run commands from the repository root. The reference VFR run took about 4.13 hours on one 48 GB RTX 6000 Ada. Expose one 48 GB GPU for Qwen training or scoring. Muse extraction used two 48 GB GPUs. Allow substantial CPU RAM for scene graphs and the fact index. For a full rebuild, budget several hundred GB of disk as an estimate. The VisMin training shards alone use 39 GB, the fact streams about 16 GB, and the two model snapshots roughly 77 GB together. Peak disk use was not recorded.

The two environments pin Python, PyTorch with CUDA 12.4 and direct dependencies. Training and scoring use Transformers 4.57.6 and the VLMEvalKit revision in [train-score.yml](train-score.yml). Muse needs Transformers 5.19.0 in [muse.yml](muse.yml). They do not share a Python process.

```sh
conda env create -f train-score.yml
conda env create -f muse.yml
conda activate vfr
python -m unittest discover -s tests -v
export CUDA_VISIBLE_DEVICES=0
```

The CPU tests use small local fixtures for pair generation, target rendering, loss and voting. The first model call fetches the pinned Qwen3-VL-8B-Instruct revision. Use `--model DIRECTORY` for a local snapshot. The extractor accepts `--muse DIRECTORY`. Choose unused output paths for each run.

### 01 · Get and check sources

Obtain [COCO train2017](https://cocodataset.org/#download) and [GQA images](https://cs.stanford.edu/people/dorarad/gqa/download.html) under their original terms. Put the JPEGs directly in `data/COCOtrain2017/` and `data/GQA_train_images_balanced/`, respectively. Preserve numeric filenames and original image bytes. The verifier checks referenced IDs against SHA-256 values. It covers released train, evaluation and replay images. VisMin and What'sUp conversions check their own hashes.

```sh
python scripts/01_sources.py core
python scripts/01_sources.py replay
python scripts/01_sources.py replay-images
python scripts/01_sources.py verify
```

`core` fetches COCO annotations and GQA scene graphs. `replay` gets the source text and `replay-images` restores ChartQA and ScienceQA images. Files in [sources.csv](tables/sources.csv) are pinned by digest. Source files live in `sources/` and generated files in `work/`. Keep these directories local.

**To train from the released pairs, go straight to step 08 after step 01.** No committee calls are needed. Steps 02–07 construct a new sample.

### 02–07 · Construct repair pairs

```sh
python scripts/02_build_facts.py
python scripts/03_generate_pairs.py
python scripts/04_mine_failures.py
python scripts/05_committee.py
```

Step 03 starts with 69,000 first-round candidates and excludes their IDs from the second round. The second round requests 500,000 candidates per type. For a small generation check use `--limit 60` at step 02 and `--quota 10` at step 03. Mining compares complete Yes and No log probabilities. Ties remain unresolved.

Step 05 defaults to an offline replay of saved votes and writes `work/decisions.jsonl`. This checks the voting rule only. To judge newly mined failures, export the four variables named in [.env.example](.env.example) in your shell. **The next command sends images and questions to three providers and incurs charges.** It saves categorical votes locally and writes `work/verified.jsonl` for step 06.

```sh
python scripts/05_committee.py --live --votes work/votes.jsonl
```

After an interruption, keep `work/votes.jsonl` and its `.pending` file together. Use the same input, seed, quota and paths. Resume replays recorded decisions to restore each quota, skips completed calls and rebuilds the verified file. It can still incur charges for outstanding calls.

```sh
python scripts/05_committee.py --live --votes work/votes.jsonl --resume
```

Timeouts, connection failures, HTTP 429 and server errors get up to five attempts with exponential backoff. If all five fail, the run stops and can be resumed. A malformed answer gets one retry. Refusals, persistently invalid answers and calls interrupted before their outcome was saved leave an empty vote and route the pair to human review. This avoids resending a possibly billed request. Once judging finishes, run

```sh
python scripts/06_render_targets.py
python scripts/07_build_splits.py
```

The renderer resolves slots and writes both terse and corrective targets. Splitting requires 3,000 verified pairs per type. It groups by image and writes TRAIN, VAL, TEST and rephrased VAL in `work/splits/`. Use `--repair work/splits/train.jsonl` at step 09 to train on a rebuilt split. The release scoring command uses the **original** evaluation populations. Keep those images out of any new training sample. Run `python scripts/07_build_splits.py --check-controls` separately to verify selection and order for Unverified, random pairs and no directional pairs from the frozen pools.

### 08 · Rebuild replay and baseline data

```sh
python scripts/08_build_replay.py --pool replay
```

The compressed JSONL files in `data/train/` give pair IDs, image references, labels, questions, types and targets. Files with `.ids.` contain reconstruction records. The replay builder checks instructions and reference answers by hash, keeps a small screened subset of short base answers and regenerates missing base answers. It prints how many answers differ. The regular pool has 12,000 rows from LLaVA-Instruct, VQAv2, COCO, Dolly, ChartQA and ScienceQA.

Use `--pool multi-image` for VFR+MI, `--pool ranked` for all four replay prefixes and `--pool turn-end-replay` for the turn-end comparison. To restore both VisMin conversions and independent validation sets, run

```sh
python scripts/01_sources.py vismin
python scripts/08_build_replay.py --pool vismin
python scripts/08_build_replay.py --pool vismin-validation
```

The VisMin builder checks the Arrow shards, selected images and two upstream Python files by digest before using the original export class and formatter. Review [NOTICE](NOTICE) and upstream terms before running it.

### 09–10 · Train and score

One command trains VFR seed 42 and scores VAL. The trainer writes the adapter under its output directory.

```sh
python scripts/09_train.py --config configs/vfr/seed-42.json --output work/vfr && python scripts/10_score.py --dataset VAL --adapter work/vfr/adapter --output work/val.jsonl
```

Omit `--adapter` for Base. Other choices for `--dataset` are `TEST`, `gold`, `rephrased`, `P` (gold paraphrase), `C` (gold converse), `WhatsUp` (binary), `vismin-native` and `vismin-controlled` (validation). The default condition uses the real image. Use `--condition zeroed`, `noisy` or `text` for the corresponding controls. What'sUp includes `restated` and `black` for the on/under diagnostic. Send each run to a different JSONL file.

For the one-GPU smoke test, download our seed-42 adapter, then run

```sh
hf download ang-iab/verified-failure-repair-adapters --include "vfr/seed-42/*" --local-dir work/adapters
python scripts/10_score.py --dataset VAL --pairs 50 --adapter work/adapters/vfr/seed-42 --output work/val50.jsonl
python scripts/09_train.py --config configs/vfr/seed-42.json --steps 5 --output work/smoke
```

### Five-update check

We ran VFR seed 42 twice with the original trainer and twice with this release, in one environment on the same RTX 6000 Ada. All four runs kept the 1,500-update schedule. The learning rate is 0 at update 1. Matching losses at updates 1 and 2 therefore check only data order, initialization and the forward pass. The loss at update 3 is the first that can reflect a weight change.

The first two losses matched the archived log in all four runs. Both trainers showed run-to-run variation on the GPU. The table gives mean absolute differences over updates 3–5. The last row averages all four comparisons between trainers.

| Runs compared | Loss | Gradient norm |
|---|---:|---:|
| Original vs. original | 0.005177 | 0.071467 |
| Public vs. public | 0.021794 | 0.022217 |
| Original vs. public | 0.013475 | 0.083225 |

### 11–12 · Benchmarks and describe-first test

```sh
python scripts/01_sources.py benchmarks
python scripts/11_benchmarks.py generate --benchmark heldout --adapter work/vfr/adapter --output work/heldout.jsonl
python scripts/12_describe_first.py generate --adapter work/vfr/adapter --output work/describe.jsonl
CUDA_VISIBLE_DEVICES=0,1 conda run -n vfr-muse python scripts/11_benchmarks.py extract --benchmark heldout --input work/heldout.jsonl --output work/heldout-labels.jsonl
CUDA_VISIBLE_DEVICES=0,1 conda run -n vfr-muse python scripts/12_describe_first.py extract --input work/describe.jsonl --output work/describe-labels.jsonl
```

Use `--only MME` on the download command for a single source. The held-out run combines MME, both CV-Bench splits, MMVP and BLINK before sampling 200 literal answers per checkpoint. Each dataset can also run alone with a new sample. Repeat step 11 separately for VisMin, NegVQA and WhatsUp (four choice rotations). The code uses retained IDs, checks literal answers with a Muse sample and routes nonliteral responses to Muse. Step 12 applies the describe-first prompt to VisMin relation image choices and runs Muse on every response.

MMBench, NaturalBench, HallusionBench and RePOPE use native scoring during generation. For AMBER, write the generated answer array to a JSON file and run the [official evaluator](https://github.com/junyangwang0410/AMBER/tree/534babf6bbfcce2e735c26289dedfb21cef3c939) with its language assets. Supply separate image downloads for these paths where needed.

| Source | Local location under `sources/` |
|---|---|
| What'sUp controlled sets A and B | `WhatsUp/` with the paths under the upstream `data/` directory |
| RePOPE | `RePOPE/val2014/` with COCO validation JPEGs |
| HallusionBench | `HallusionBench/` following the annotation filenames |
| AMBER | `AMBER/image/` |

### Arm and recipe configurations

For regular runs use `configs/<folder>/seed-<seed>.json` as the step 09 config. The schedules, LoRA settings, prompt, loss weights and data paths are resolved in each file.

| Paper arm or comparison | Folder under `configs/` | Seeds |
|---|---|---|
| VFR, VFR+MI | `vfr`, `vfr-plus-mi` | 42–46 |
| Unverified | `unverified` | 42–44 |
| VisMin-native, VisMin-controlled | `vismin-native`, `vismin-controlled` | 42–44 |
| Replay only, no replay | `replay-only`, `no-replay` | 42 |
| Random pairs, no directional pairs | `random-pairs`, `no-directional-pairs` | 42 |
| Turn-end supervision | `turn-end-supervision-on`, `turn-end-supervision-off` | 42, 43 |
| Terse and corrective, weight 1 | `terse-w1`, `corrective-w1` | 42 |
| Corrective, weights 2 and 4 | `vfr`, `corrective-w4` | 42–46 and 42–43 |
| Corrective, weights 6 and 8 | `corrective-w6`, `corrective-w8` | 42 |
| Replay count | `3k-replay`, `6k-replay`, `24k-replay`, `48k-replay` | 42 |
| VisMin-controlled share sensitivity | `vismin-controlled-share-sensitivity` | 42 |
| Learning rate and batch size | `search/vfr`, `search/vismin-native`, `search/vismin-controlled` | 42 |

For each search use `batch-8-lr-1e-4.json` or another file in that folder. Each folder contains eight points across batches 8, 16 and 32. Run `python scripts/11_benchmarks.py select` to apply the development objectives, tolerances and cap exclusions to [the saved scores](configs/search/development.json). VFR and VisMin-controlled use the official MMBench seed range for adoption. VisMin-native uses the robust range under [its amendment](registrations/vismin_robust.md). Keep TEST out of selection.

## Reproduction limits

* [Hugging Face](https://huggingface.co/ang-iab/verified-failure-repair-adapters) has the 38 adapters for the arms and ablations, not the 24 search runs. Each one reproduced the saved answers and log probabilities on the first 50 VAL pairs.
* Hosted judge revisions were unrecorded. Their decisions and regenerated replay answers can change. The first-round generation command was not found. That round starts from the saved pairs. Control selection, replay, benchmark exclusions and VisMin conversions start from frozen IDs. Moving template files can change provenance fields and serialized hashes.
* One author labeled the gold set. Human audits and rewritten questions are released observations. The original figure plotting source was not found.
* The table command always reads the archived predictions. New experiment outputs stay separate. End-to-end retraining, fresh live voting and a full two-GPU extraction run have not been validated in these environments.

## Licenses and citation

Code is [Apache-2.0](LICENSE). The authors' questions, labels and predictions are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please credit the authors and identify changes. Third-party materials retain their own terms. See [the source list and licenses](tables/README.md#licenses-and-sources) and [NOTICE](NOTICE). The [What'sUp](https://github.com/amitakamath/whatsup_vlms) controlled tasks are from Kamath et al. (EMNLP 2023). VisMin [training](https://huggingface.co/datasets/mair-lab/vismin) and [benchmark](https://huggingface.co/datasets/mair-lab/vismin-bench) data are fetched separately.

```bibtex
@misc{qi2026repair,
  title={When Repair Accuracy Misleads: Training a VLM on Its Own Failures},
  author={Qi, Ang and Wang, Yue},
  year={2026},
  eprint={2611.32982},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2611.32982}
}
```
