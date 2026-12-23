"""Reproduce control membership from the frozen eligibility and judge outcomes."""

import hashlib
import re

from .corrective_targets import FAILURE_TYPES
from .io import ROOT, records

REMOVE = ("to the left of", "to the right of", "above", "below")


def phrase(term):
    return re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, term.split())) + r"(?!\w)", re.I)


def removal(row):
    hits = {
        term: [cell for cell in ("q1", "q2") if phrase(term).search(row["questions"][cell])]
        for term in REMOVE
    }
    hits = {k: v for k, v in hits.items() if v}
    return (
        "a_spatial_relation"
        if row["failure_type"] == "spatial_relation"
        else "b_relation_phrase"
        if hits
        else None
    ), hits


def select_ids(statuses: list[dict], *, seed: int, per_type: int, types: tuple) -> list[str]:
    selected = []
    for kind in types:
        pool = [
            r["pair_id"] for r in statuses if r["failure_type"] == kind and r["eligible"] and r["renderable"]
        ]
        if len(pool) != len(set(pool)):
            raise ValueError("duplicate eligible pair ID")
        if len(pool) < per_type:
            raise ValueError(f"{kind}: only {len(pool)} eligible renderable pairs; need {per_type}")
        pool.sort(key=lambda pid: (hashlib.sha256(f"{seed}\0{pid}".encode()).hexdigest(), pid))
        selected.extend(pool[:per_type])
    return sorted(selected)


def rank(seed, typ, pair_id):
    return hashlib.sha256(f"{seed}\0{typ}\0{pair_id}".encode()).hexdigest()


def control_ids():
    folder = ROOT / "data/train"
    status = list(records(folder / "unverified-pool.ids.jsonl.gz"))
    yield "unverified", select_ids(status, seed=20260910, per_type=2400, types=FAILURE_TYPES)
    kept = list(records(folder / "random-pool.ids.jsonl.gz"))
    chosen = []
    # The amended draw skips one count noun absent from the frozen plural map.
    for typ in FAILURE_TYPES:
        ordered = sorted(
            (r for r in kept if r["failure_type"] == typ),
            key=lambda r: (rank(20261103, typ, r["pair_id"]), r["pair_id"]),
        )
        selected = [
            r["pair_id"] for r in ordered if r["pair_id"] != "week2_counting_comparison_1d0b9d92f48888ff"
        ]
        chosen.extend(selected[:2400])
    yield "random-pairs", sorted(chosen)
    yield (
        "no-directional-pairs",
        [r["pair_id"] for r in records(folder / "vfr.jsonl.gz") if not removal(r)[0]],
    )


def check_controls():
    for name, ids in control_ids():
        actual = [r["pair_id"] for r in records(ROOT / "data/train" / (name + ".jsonl.gz"))]
        if ids != actual:
            raise ValueError(f"Control selection or order changed for {name}")
        print(name, len(ids), "matched")
