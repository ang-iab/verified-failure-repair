# RP42 training selection: renderability eligibility amendment

Recorded: 2026-11-05 01:33 UTC (November 4, 17:33 PST), before RP42 training.
Owner decision: November 4, 2026. This amendment supersedes only the original
registration's instruction to halt rather than replace an unrenderable selected
pair. The committee verification and its completed 15,000-pair pool are unchanged.

## Reason and rule

The original 12,000-pair selection failed rendering on one counting pair because
`handbag` is absent from the frozen plural map. The owner makes renderer failures
ineligible before selecting the training subset, matching the Unverified arm's
selection convention. This is a mechanical eligibility condition, not selection
on base-model answers or evaluation results.

Keep the independent training-subset seed **20261103**. Within each type, order
verified pairs by ascending `SHA256("20261103" + NUL + type + NUL + pair_id)`,
breaking ties by pair ID, and take the first 2,400 renderable pairs. Preserve
the final pair-ID sort used by the original type-balanced training sampler.
All selected pairs must pass the unchanged frozen resolver and renderer.

For counting, the originally selected unrenderable pair is rank **1,207**.
The next eligible pair is rank **2,401**:

| Role | Pair ID |
|---|---|
| Removed as unrenderable | `week2_counting_comparison_1d0b9d92f48888ff` |
| Replacement | `week2_counting_comparison_2fbb7c69b87e4154` |

The replacement is the already committee-verified one-versus-four-couches pair.
The set difference is exactly this one removal and one addition: **11,999
previously selected pair IDs are unchanged**. The other four type selections
are identical. The final training set remains **12,000 pairs, 2,400 per type**;
3,000 verified pool pairs remain unused, including the excluded pair. No API
requests or new committee judgments are needed or authorized by this amendment.

## Bound selection and successful rendering

| Artifact | SHA-256 |
|---|---|
| Original selection, preserved: `outputs/reviewer_controls/v1/data/training_selection.json` | `325167a7775fa085a7047096a4d59e90d89727ad0c5e95775202841f347ed4cf` |
| Amended selection: `outputs/reviewer_controls/v1/data/renderable_selection_v2/training_selection.json` | `dfdc12659a4eba860041e649b8bfd2fefc6661c74751446be5e09c2e2c71564a` |
| Amended selected IDs, pair-ID sorted, UTF-8 with one trailing newline per ID | `9bdc54fcf9f1c0600e3cb7db7c3e2775f2e81c8ea53e05f83097aa0f46ecfb9b` |
| Rendered training data: `outputs/reviewer_controls/v1/data/repair_train_pairs.jsonl` | `a16e8afd71e263badf1a9075b8a66934ae3f89035ae2d2b880d9038f5c355e88` |
| Original verified pool: `outputs/reviewer_controls/v1/committee/kept_15000.jsonl` | `bbac3405ccb05a4e6a979f31e7b24fc5ab2b4a94e8930c040170f22f669d8af8` |
| Unchanged replay prefix: `outputs/answer_style_experiment/data/replay_prefix_12000.jsonl` | `e8a9cb85dff1e5cc945bed7c63cb42e0e4268c79d983caa40a3c0f444ae93385` |

At **2026-11-05T01:32:46.108050+00:00**, full preparation passed:
**12,000/12,000 pairs and 24,000/24,000 cells; zero renderer errors**.
The original resolver, target templates, wrappers, count words/plurals, facts,
and renderer validations were reused. Protected inputs retain their hashes.
The original failed selection and its error record remain immutable.

Machine evidence and all input/output hashes:
`outputs/reviewer_controls/v1/data/renderable_selection_v2/validation.json`.
The separate `render_completion.json` binds the amended selection and final
data; `data/complete.json` will publish that evidence with this amendment's
commit and SHA-256 only after the amendment is committed.

Implementation: `scripts/reviewer_controls/renderable_selection_v2.py` uses an
isolated invocation of the original rendering function, replacing only its
selection and provenance destinations. It does not edit the original rendering
or training paths. Tests cover the exact one-pair replacement, all type quotas,
seed/input-order invariance, unexpected failures, selection drift, and the
pre-training amendment-commit requirement. **36 relevant tests passed**;
`scripts/validate_debug_data.py` also passed.

## Training and downstream execution

After committing this amendment, publish the successful data gate, archive the
original RP42 render-failure receipt and track-halt record, and authorize that
same render stage to resume through the normal coordinated queue. Preserve
every other owner pause and all existing job priorities, dependencies, GPU
admission rules, disk checks, and running workers. No scheduler restart is
required.

Use the registered R3-derived RP42 recipe without further changes: seed 42,
12,000 repair pairs plus the same 12,000 replay rows and replay order,
1,500 updates of eight pairs plus eight replay rows, corrective_v1, repair-only
renormalized decision weight 2, no turn-end supervision, LoRA rank 32/alpha 64/
dropout .05, LR 5e-5 and the original schedule. VAL and the registered session-2
gold/TEST/probe handoff follow their existing dependencies automatically. No
evaluation protocol, renderer, plural map, quota, replay row, or result changes.
