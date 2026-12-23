# CPU table checks

Run these commands from the repository root. Filenames in the data guide below are relative to this folder.

## Run on a CPU

Use Python 3.10 or newer. The table command uses only the standard library. It runs offline, with no model, images, keys or GPU. From the checkout, run

```sh
python tables/reproduce.py
```

For an isolated environment on Linux or macOS, the complete setup and run are

```sh
python3 -m venv --without-pip .venv
. .venv/bin/activate
python tables/reproduce.py
```

Use `python tables/reproduce.py --table A1` for just arXiv Table 1 or `python tables/reproduce.py --table W2` for workshop Table 2. Use `--out DIRECTORY` to change the output directory. Repeated runs replace the selected output files.

Each line prints the table, row, metric, computed value, paper value and PASS or FAIL. The CSV files under `results/` also contain the unrounded values and reference IDs. A failed comparison returns a nonzero exit status. The command checks input hashes before scoring. It skips the mining file for a single table that does not use it.

## Coverage

| Result | arXiv | Workshop | Available level |
|---|---|---|---|
| Overall, gold, recipe ablations, two-image results | A1–A4 | W1, W19, W11, W3 | L1 |
| Spatial relations, development benchmarks, held-out subsets | — | W2, W15, W16 | L1 |
| Example minimal pairs | A5 | W4 | L1 |
| Mining, committee, calibration, targets, replay, training | A6–A11 | W5–W10 | L1 |
| Rephrasing, gold dispositions, VAL by type | A12–A14 | W12–W14 | L1 |
| What'sUp binary and on/under diagnostics | A15–A16 | W17–W18 | L1 |

The 35 numbered tables give 1,596 comparisons, counting shared tables in both papers. A5 and W4 each check the first TRAIN pair of every type, for ten questions and ten labels per paper. All expected values are in `reference.csv`.

A slash pair counts as one entry and both values must match. Each end of a marked range has its own ID. Display uses half-up rounding after computation at the printed precision. Dashes, descriptive labels, figures and prose are outside the comparison.

## Reading the files

The CSVs use UTF-8, headers and gzip where the filename ends in `.gz`. `checksums.csv` records row counts, bytes and SHA-256. `arm_map.csv` links paper names and seeds to historical run names. An empty seed means Base or Text only. An arm mean averages seed scores. Benchmark columns in the overall tables use seed 42 for trained models.

* `data/items.csv.gz` joins to `predictions.csv.gz` on dataset, pair and cell. Datasets are VAL, TEST, gold, rephrased VAL, gold paraphrase (P) and gold converse (C). The original spatial questions are in gold. Each item gives the question, label, failure type, operator, source, image ID and SHA-256, group and bootstrap cluster. Cluster numbers are local to each population and shared with its rewrites.
* Predictions add arm, seed, condition, the Yes and No log probabilities when available, answer and correctness. A pair requires both answers correct. The gap is real minus zeroed in percentage points. Gold conflict means the text-only classifier missed the pair. Regression uses pairs Base got right as its denominator. One author labeled the gold set. The 100 audit decisions have no annotator identifiers.
* TEST includes the early diagnostic under separate conditions. The final full runs have 1,500 pairs each. The additional VFR seeds 45 and 46 have only 300 spatial TEST pairs each. Keep TEST separate from recipe selection.
* `whatsup.csv.gz` and `whatsup_predictions.csv.gz` join on image, condition and cell. The image key is the subset and source index. A group supplies the subject and object IDs. The command fills the binary question frames from these IDs and writes `whatsup_questions.csv`. The four choice rotations use the project question and answer positions. Original option captions stay upstream. Restated above/below uses the original labels. Black-image rates pool by the word asked.
* `heldout.csv.gz`, `development.csv.gz` and `capability.csv.gz` provide item outcomes, units or clusters, and scoring metadata. The held-out rows already apply exclusions and the robust answer extraction. MME sums category accuracy and paired accuracy. CV-Bench 2D averages sources. MMVP requires both answers. BLINK uses the category mean. Workshop subsets use item accuracy. MMBench records circular-group hits. NaturalBench and HallusionBench require complete groups. RePOPE uses confusion outcomes by subset. VisMin uses the two image choices per relation group, with unresolved choices blank. NegVQA uses the 912 common-clean negated items.
* `mining.csv.gz` records the two Base predictions per pair. Missing answers indicate ties, included in the denominator only. `votes.csv.gz` and `audit.csv` contain generated labels and per-question judge votes from Claude Sonnet 5, Gemini 3.6 Flash and Seed 2.1 Pro. Empty votes mean unavailable. Fifteen incomplete pairs go to review. No provider replies are included.
* `selection.csv.gz` contains presented gold candidates and dispositions. `targets.csv.gz` contains template IDs and token counts. `examples.csv` gives five TRAIN examples. `replay.csv.gz` gives source IDs and categories. `training.csv` records parameter counts and elapsed seconds for the reference run.

## Optional intervals

Table entries are point estimates. For selected paired contrasts in wording, VisMin, What'sUp and held-out subsets, use `python tables/intervals.py` in an environment with NumPy (tested with 2.4.4). It writes `results/intervals.csv`. Each comparison keeps 2,000 paired draws and reports 95% percentile bounds. Global multinomial draws use seeds 20261102 for rephrased VAL and 20261026 for gold. Sorted cluster index draws use 20261109 for What'sUp and 20261014 for the other benchmarks. The two questions, versions and compared checkpoints stay together. These selected intervals are separate from the table checks.

## Licenses and sources

Code is licensed under [Apache-2.0](../LICENSE). The authors' questions, labels and predictions are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite the paper and identify changes when reusing them. Third-party materials retain their own terms. The study uses COCO and GQA image IDs. This folder contains no images, upstream benchmark questions, original caption options or replay instructions.

`sources.csv` gives official source files, including VLMEvalKit distributions, and recorded SHA-256 values. Dataset cards list Apache-2.0 for MME, CV-Bench and BLINK, MIT for MMVP and CC BY 4.0 for VisMin. Check the respective terms for the underlying images. Separate text redistribution rights were unclear for other sources. Upstream materials include MMBench, NaturalBench, HallusionBench, RePOPE, NegVQA, What'sUp, COCO captions, VQAv2, LLaVA-Instruct, Dolly, ChartQA and ScienceQA.

For optional text recovery, run `python tables/fetch_sources.py --help` for names, then for example `python tables/fetch_sources.py WhatsUp ../upstream-whatsup`. Choose an unused directory outside the checkout. This separate command requires internet access and agreement with upstream terms. Some upstream distributions contain embedded images and can be large. The script downloads them temporarily, verifies hashes and exports text columns. VisMin and NegVQA require PyArrow. L1 never runs this command.

All 26 files from 18 sources in `sources.csv` were downloaded, verified against the original SHA-256 values and exported on December 22, 2026. No listed file was skipped. The six OpenCompass links and the COCO link failed TLS verification at their original hostnames. The downloader now uses the OpenCompass storage origin and the COCO bucket on Amazon S3 over HTTPS. The previous links remain in `original_url`. For ZIP downloads the hash applies to the selected member. The Arrow and Parquet checks used PyArrow 27.0.0.

The What’sUp controlled-image annotations and evaluation design are from [Kamath et al. (EMNLP 2023)](https://github.com/amitakamath/whatsup_vlms). The project’s conversion uses their controlled subsets A and B. See [NOTICE](../NOTICE) for attribution and license terms.
