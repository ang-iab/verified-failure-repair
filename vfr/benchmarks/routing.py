from collections import Counter
import random

CANARY_SEED = 20261019


def literal_label(item):
    allowed = set(item["options"])
    response = item["response"].strip()
    return response if response in allowed else None


def extraction_plan(items, *, seed=CANARY_SEED, canary_size=200):
    ids = [r["request_id"] for r in items]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate extraction request IDs")
    labels = {r["request_id"]: literal_label(r) for r in items}
    literals = sorted(k for k, v in labels.items() if v is not None)
    canary = sorted(random.Random(seed).sample(literals, min(canary_size, len(literals))))
    return dict(
        seed=seed,
        requested_canary_size=canary_size,
        canary_ids=canary,
        literal_labels={k: labels[k] for k in literals},
        nonliteral_ids=[k for k in ids if labels[k] is None],
        literal_counts_by_task=dict(
            Counter(r["benchmark"] for r in items if labels[r["request_id"]] is not None)
        ),
    )


def run_checkpoint(items, run_muse, *, seed=CANARY_SEED):
    """run_muse(items) must return the locked, checked rows for exactly that set.

    On a canary disagreement the second invocation requests every item. The
    caller may reuse already-extracted rows through the unchanged Muse cache.
    """
    plan = extraction_plan(items, seed=seed)
    wanted = set(plan["nonliteral_ids"]) | set(plan["canary_ids"])
    extracted = run_muse([r for r in items if r["request_id"] in wanted]) if wanted else []

    def checked(rows, expected):
        by_id = {r["request_id"]: r for r in rows}
        if len(by_id) != len(rows) or set(by_id) != expected:
            raise RuntimeError("Muse routing returned missing, extra, or duplicate IDs")
        return by_id

    cache = checked(extracted, wanted)
    disagreements = [
        dict(
            request_id=k,
            literal=plan["literal_labels"][k],
            muse=cache[k]["label"],
            parse_error=cache[k].get("parse_error"),
        )
        for k in plan["canary_ids"]
        if cache[k]["label"] != plan["literal_labels"][k] or cache[k].get("parse_error")
    ]
    fallback = bool(disagreements)
    if fallback:
        cache = checked(run_muse(items), {r["request_id"] for r in items})
    labels = []
    for item in items:
        key = item["request_id"]
        if fallback or key not in plan["literal_labels"]:
            row = dict(
                cache[key],
                extraction_method="uniform_muse_canary_fallback" if fallback else "locked_muse_nonliteral",
            )
        else:
            row = dict(
                request_id=key,
                label=plan["literal_labels"][key],
                parse_error=None,
                extraction_method="exact_literal",
                muse_canary=key in plan["canary_ids"],
            )
        labels.append(row)
    return labels, dict(
        **plan,
        literal_count=len(plan["literal_labels"]),
        total=len(items),
        canary_checked=len(plan["canary_ids"]),
        canary_disagreements=disagreements,
        reverted_to_uniform_muse=fallback,
        muse_unique_requests=len(cache),
        policy="literal_first_with_checkpoint_canary_v1",
    )
