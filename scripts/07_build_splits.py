"""Freeze the image-disjoint 80/10/10 assignment with the published seed."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from _common import ROOT
from vfr.io import records
from vfr.repair.serialization import write_jsonl
from vfr.corrective_targets import FAILURE_TYPES, sha256_file
from vfr.corrective_splits import (
    make_image_groups,
    assign_global_splits,
    materialize_assignments,
    assert_no_leakage,
    assert_all_marginal_strata_present,
)


def freeze(source, dest):
    rows = list(records(source))
    if Counter(r["failure_type"] for r in rows) != {k: 3000 for k in FAILURE_TYPES}:
        raise ValueError("Require exactly 3,000 verified pairs of each type")
    groups, mapping = make_image_groups(rows)
    assignments, _ = assign_global_splits(groups, seed=20260812, attempts=8)
    assigned = materialize_assignments(rows, mapping, assignments)
    assert_no_leakage(assigned)
    assert_all_marginal_strata_present(assigned)
    dest.mkdir(parents=True, exist_ok=False)
    for split in ("train", "val", "test"):
        path = dest / (split + ".jsonl")
        write_jsonl(path, [r for r in assigned if r["split"] == split])
        print(split, sha256_file(path))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("work/targets.jsonl"))
    p.add_argument("--output", type=Path, default=Path("work/splits"))
    p.add_argument(
        "--check-controls", action="store_true", help="Check the three released selection rules only"
    )
    args = p.parse_args()
    if args.check_controls:
        from vfr.controls import check_controls

        check_controls()
        raise SystemExit
    freeze(args.input, args.output)
    from vfr.rephrase import rephrase

    write_jsonl(
        args.output / "rephrased.jsonl", rephrase(args.output / "train.jsonl", args.output / "val.jsonl")
    )
