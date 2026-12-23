# EOS-Supervision Experiment Preregistration

Registered: `2026-08-25T19:14:03-07:00`  
Repository commit at registration: `971d1cf`  
Status at registration: no EOS-ablation training or generation run started.

## Question

Should the production repair recipe supervise the assistant turn-end token
`<|im_end|>` (token ID `151645`) uniformly on repair and replay targets?
This experiment measures that choice without changing the production default,
which remains `supervise_turn_end: false`.

## Fixed protocol

- Base model: `Qwen/Qwen3-VL-8B-Instruct`, revision
  `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, bf16, Transformers 4.57.6.
- Conditions: A/no-EOS (`false`) and B/EOS (`true`), seeds 42 and 43.
- The resolved training configurations for a given seed must be byte-equivalent
  after removing `prompt.supervise_turn_end`; any other difference aborts.
- The existing answer-style assertion remains active for ordinary runs. These
  jobs require the explicit, loudly logged `--eos-ablation` bypass, which may
  bypass only the selected-policy-vs-registered-policy comparison. It may not
  permit terse and corrective answer-style arms to disagree with one another.
- Repair data: 2,000 pairs from `data/frozen/v1/train.jsonl`, exactly 400 per
  failure type, selected with seed `20260825`. Pair-level target assignment is
  exactly 50% `terse_v2`/terse and 50% `corrective_v1`/corrective within every
  failure type, assigned with seed `20260826`.
- Replay: frozen self-replay train data, with 50% repair / 50% replay objective
  weights and 8 repair pairs plus 8 replay examples per optimizer update.
- Duration: 250 optimizer updates, exactly one effective pass over 2,000 repair
  pairs and 2,000 replay-example presentations.
- LoRA: rank 32, alpha 64, dropout 0.05, language projections only; vision
  encoder, visual connector, base language weights, and LM head frozen.
- Optimization: AdamW, LR `5e-5`, weight decay 0, cosine schedule, 3% warmup,
  max grad norm 1.0, one epoch, no early stopping.
- VAL generation subset: 500 pairs, exactly 100 per failure type, seed
  `20260827`. Both `terse_v2` and `corrective_v1` are evaluated for every cell.
- Full typed guardrail: all 1,500 frozen VAL pairs. The test split is forbidden.
- Smoke subset: 20 train pairs, four per type and two per target style within
  type, seed `20260828`; 20 replay-example presentations per condition.
- Sampled-decoding seed: `20260829`, derived independently per
  model/seed/pair/cell/wrapper while preserving the same sampling seed across
  the two EOS conditions.
- Every read input records and verifies its SHA-256. Runs are resumable from
  checkpoints and durable per-example JSONL outputs.

## Generation protocol

For every model condition, run two passes with `max_new_tokens=128`:

1. primary: greedy, `do_sample=false`;
2. secondary: `do_sample=true`, temperature 0.7, top-p 0.9.

There are no stop strings, custom stopping criteria, newline stopping, regex
truncation, or output post-truncation. Model-emitted EOS is the only early-stop
mechanism. Store the raw continuation token IDs and raw decoded text including
special tokens before computing metrics. Record whether each output emitted EOS
or reached the 128-token cap.

## Registered metrics

Primary corrective-wrapper metrics are EOS emission rate, overrun beyond the
first sentence, and unverified-content rates in the first-sentence and overrun
regions under both strict frozen-renderer and lenient content-word screens.
Report aggregate and per-failure-type values per seed and mean plus sample
standard deviation across seeds. Preserve 30 flagged rows per condition for
human review.

Guardrails are: full-VAL terse binary-logprob cell and pair accuracy, per-type
accuracy, decision-token gold margin, synonym-mapped corrective slot accuracy,
polarity-aware answer/justification agreement, terse mode compliance,
corrective generation-length distribution, and full-VAL ZEROED-image cell and
pair accuracy. Base-model reference generation uses the identical evaluation
protocol.

The first sentence ends at the first `.`, `?`, or `!` followed by whitespace,
EOS, or the end of generation. Trailing whitespace is not overrun. Strict
unverified screening requires the generated corrective body to pass the frozen
renderer's structural fact checker. The lenient screen ignores function words
and frozen frame vocabulary, then flags remaining nouns, adjectives, or
numerals not traceable to the pair's materialized rendered slot values.

## Mechanical decision rule

Use greedy decoding only for the decision. Let `OVERRUN` and `UNVERIFIED` be
condition A's mean across seeds, where `UNVERIFIED` is the lenient screen on the
overrun region. Let `ACC_DELTA` be EOS mean full-VAL typed pair accuracy minus
no-EOS mean full-VAL typed pair accuracy.

1. Veto first: if `ACC_DELTA <= -1.0` percentage points and the loss exceeds
   the across-seed standard deviation, print **ESCALATE: EOS supervision
   degrades decision accuracy** and do not recommend enabling EOS. Record that
   decision-token upweighting could compensate for the 0.5x terse-token share.
2. Otherwise, if `OVERRUN >= 10%` or `UNVERIFIED >= 2%`, recommend
   **SUPERVISE EOS**.
3. Otherwise, if `OVERRUN < 5%` and `UNVERIFIED < 1%`, recommend
   **KEEP NO-EOS**.
4. Otherwise, recommend **SUPERVISE EOS** as cheap insurance.
5. Report sampled decoding beside greedy but never use it for the decision. If
   sampled overrun exceeds greedy overrun by more than 15 percentage points,
   flag **generation fragility** regardless of the recommendation.

Blind accuracy below chance is valid and must be reported unchanged. The
experiment does not alter frozen data, replay data, templates, frozen recipes,
or the production default.
