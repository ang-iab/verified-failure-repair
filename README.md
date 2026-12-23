# When Repair Accuracy Misleads: Training a VLM on Its Own Failures

**Ang Qi and Yue Wang** · [arXiv:2611.32982](https://arxiv.org/abs/2611.32982) · GSR-VLM workshop at AAAI-27

This package reproduces tables from [arXiv:2611.32982](https://arxiv.org/abs/2611.32982) and the shorter GSR-VLM workshop paper at AAAI-27. The study trains a vision-language model on verified pairs of questions it previously failed. It measures repair on those kinds of failures, performance on a separately labeled gold set and retention on other tasks.

This release includes evaluation data, per-item predictions and the code that rebuilds the tables. The training data, adapters and code for mining, committee verification and training are still to come. The construction tables use saved outcomes, counts and a few examples.

## Run on a CPU

Use Python 3.10 or newer. The table command uses only the standard library. It runs offline, with no model, images, keys or GPU. From the checkout, run

```sh
python reproduce.py
```

For an isolated environment on Linux or macOS, the complete setup and run are

```sh
python3 -m venv --without-pip .venv
. .venv/bin/activate
python reproduce.py
```

Use `python reproduce.py --table A1` for just arXiv Table 1 or `python reproduce.py --table W2` for workshop Table 2. Use `--out DIRECTORY` to change the output directory. Repeated runs replace the selected output files.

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

The 35 numbered tables give 1,596 comparisons, counting shared tables in both papers. The number manifests provide 1,536 marked values and 20 target strings. For A5 and W4, the authors checked the final typeset rows against the first TRAIN pair of each type. The command compares ten questions and ten labels per paper with those typeset rows. All expected values are in `reference.csv`.

A slash pair counts as one entry and both values must match. Each end of a marked range has its own ID. Display uses half-up rounding after computation at the printed precision. Dashes, descriptive labels, figures and prose are outside the comparison.

The complete checkout includes all table inputs. To run the full command, use the complete checkout.

L2 (evaluating adapters) and L3 (training adapters) are unavailable here. They need model weights, images and GPU software, including a separately validated single-GPU extraction path for evaluation. L4 (rebuilding the pairs) is deferred and approximate. The hosted judges' revisions were unrecorded.

## Reading the files

The CSVs use UTF-8, headers and gzip where the filename ends in `.gz`. `checksums.csv` records row counts, bytes and SHA-256. `arm_map.csv` links paper names and seeds to historical run names. The original registrations retain their terminology. An empty seed means Base or Text only. An arm mean averages seed scores. Benchmark columns in the overall tables use seed 42 for trained models.

* `data/items.csv.gz` joins to `predictions.csv.gz` on dataset, pair and cell. Datasets are VAL, TEST, gold, rephrased VAL, gold paraphrase (P) and gold converse (C). The original spatial questions are in gold. Each item gives the question, label, failure type, operator, source, image ID and SHA-256, group and bootstrap cluster. Cluster numbers are local to each population and shared with its rewrites.
* Predictions add arm, seed, condition, the Yes and No log probabilities when available, answer and correctness. A pair requires both answers correct. The gap is real minus zeroed in percentage points. Gold conflict means the text-only classifier missed the pair. Regression uses pairs Base got right as its denominator. One author labeled the gold set. The 100 audit decisions have no annotator identifiers.
* TEST includes the early diagnostic under separate conditions. The final full runs have 1,500 pairs each. The additional VFR seeds 45 and 46 have only 300 spatial TEST pairs each. TEST is available for inspection and is outside recipe selection.
* `whatsup.csv.gz` and `whatsup_predictions.csv.gz` join on image, condition and cell. The image key is the subset and source index. A group supplies the subject and object IDs. The command fills the binary question frames from these IDs and writes `whatsup_questions.csv`. The four choice rotations use the project question and answer positions. Original option captions stay upstream. Restated above/below uses the original labels. Black-image rates pool by the word asked.
* `heldout.csv.gz`, `development.csv.gz` and `capability.csv.gz` provide item outcomes, units or clusters, and scoring metadata. The held-out rows already apply exclusions and the robust answer extraction. MME sums category accuracy and paired accuracy. CV-Bench 2D averages sources. MMVP requires both answers. BLINK uses the category mean. Workshop subsets use item accuracy. MMBench records circular-group hits. NaturalBench and HallusionBench require complete groups. RePOPE uses confusion outcomes by subset. VisMin uses the two image choices per relation group, with unresolved choices blank. NegVQA uses the 912 common-clean negated items.
* `mining.csv.gz` records the two Base predictions per pair. Missing answers indicate ties, included in the denominator only. `votes.csv.gz` and `audit.csv` contain generated labels and per-question judge votes from Claude Sonnet 5, Gemini 3.6 Flash and Seed 2.1 Pro. Empty votes mean unavailable. Fifteen incomplete pairs go to review. No provider replies are included.
* `selection.csv.gz` contains presented gold candidates and dispositions. `targets.csv.gz` contains template IDs and token counts. `examples.csv` gives five TRAIN examples. `replay.csv.gz` gives source IDs and categories. `training.csv` records parameter counts and elapsed seconds for the reference run.

## Optional intervals

Table entries are point estimates. For selected paired contrasts in wording, VisMin, What'sUp and held-out subsets, use `python intervals.py` in an environment with NumPy (tested with 2.4.4). It writes `results/intervals.csv`. Each comparison keeps 2,000 paired draws and reports 95% percentile bounds. Global multinomial draws use seeds 20261102 for rephrased VAL and 20261026 for gold. Sorted cluster index draws use 20261109 for What'sUp and 20261014 for the other benchmarks. The two questions, versions and compared checkpoints stay together. These selected intervals are separate from the table checks.

## Registration history

[The registration index](registrations/index.csv) covers all twelve timing claims, including later amendments, the recipe decision and the timestamp correction. The first commit and its UTC time identify the earliest file. The version columns identify the exact text released. Original and released hashes differ only for marked redactions. Historical documents retain their original terminology, links and paths.

`before_results` refers to the results governed by each entry. A mixed entry followed some relevant results and preceded others. The timing column explains when a dated pre-run record bound a rule before its Git commit. The archive preserves historical paths, arm aliases and procedural references. Its commit IDs belong to the original research history. The public history starts separately. The hash index documents redactions, including one deployment endpoint identifier.

* The held-out rules preceded adapter evaluation. Base smoke checks came earlier. Rephrased VAL included a count-range amendment. The spatial rewrite design, freeze and two criteria preceded the corresponding stages. Both What'sUp formats and relation breakdowns were specified before scoring.
* Pre-run records support the multi-image seed-42 protocol, the staged recipe decisions and the extractor gate of 57 out of 60. The no-directional-pairs control was a later diagnostic specified before its own training.

## Licenses and sources

Code is licensed under [Apache-2.0](LICENSE). The authors' questions, labels and predictions are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite the paper and identify changes when reusing them. Third-party materials retain their own terms. The study uses COCO and GQA image IDs. No images, benchmark question text, original caption options or replay instructions are shipped.

`sources.csv` gives official source files, including VLMEvalKit distributions, and recorded SHA-256 values. Dataset cards list Apache-2.0 for MME, CV-Bench and BLINK, MIT for MMVP and CC BY 4.0 for VisMin. Check the respective terms for the underlying images. Separate text redistribution rights were unclear for other sources. Upstream materials include MMBench, NaturalBench, HallusionBench, RePOPE, NegVQA, What'sUp, COCO captions, VQAv2, LLaVA-Instruct, Dolly, ChartQA and ScienceQA.

For optional text recovery, run `python fetch_sources.py --help` for names, then for example `python fetch_sources.py WhatsUp ../upstream-whatsup`. Choose an unused directory outside the checkout. This separate command requires internet access and agreement with upstream terms. Some upstream distributions contain embedded images and can be large. The script downloads them temporarily, verifies hashes and exports text columns. VisMin and NegVQA require PyArrow. L1 never runs this command.

All 26 files from 18 sources in `sources.csv` were downloaded, verified against the original SHA-256 values and exported on December 22, 2026. No listed file was skipped. The six OpenCompass links and the COCO link failed TLS verification at their original hostnames. The downloader now uses the OpenCompass storage origin and the COCO bucket on Amazon S3 over HTTPS. The previous links remain in `original_url`. For ZIP downloads the hash applies to the selected member. The Arrow and Parquet checks used PyArrow 27.0.0.

The What’sUp controlled-image annotations and evaluation design are from [Kamath et al. (EMNLP 2023)](https://github.com/amitakamath/whatsup_vlms). The project’s conversion uses their controlled subsets A and B. See [NOTICE](NOTICE) for attribution and license terms.

## Citation

Ang Qi and Yue Wang. [arXiv:2611.32982](https://arxiv.org/abs/2611.32982), 2026. Shorter version accepted at the GSR-VLM workshop at AAAI-27.
