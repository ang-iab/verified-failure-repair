# Blind image-ablated diagnostic preregistration

Status: frozen before model inference

- Preregistered at: `2026-08-15T08:29:34-07:00`
- Primary datasets: frozen `test` and `val` splits only
- Model: base `Qwen/Qwen3-VL-8B-Instruct`, revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`
- Primary wrapper: `terse_v2`
- Primary score: first-position binary logprob comparison for token 9454 (`Yes`) versus token 2753 (`No`)
- Conditions: real image, same-size all-black image, and same-size deterministic uniform-random RGB image
- Headline quantity: sighted accuracy minus blind accuracy, reported separately against zeroed and noisy inputs

## Predictions

P1. Pair-level blind accuracy will be near chance for all types, because distinguishing q1 from q2 requires the image.

P2. Negation will show the highest cell-level blind accuracy, because the negation marker correlates with the answer at roughly 94% in this data.

P3. The other four types will show lower blind accuracy, because q1 and q2 differ by a value (color, count, relation) not determinable from text.

P4. ZEROED and NOISY may diverge; if they do, the lower blind accuracy is the more conservative estimate of the text-only ceiling.

Blind accuracy below 50% is a valid result and will be reported without clamping. The smoke test is an implementation check only; no prediction will be revised after inspecting smoke or full-run results.
