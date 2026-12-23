"""Restore replay or VisMin training records from pinned upstream sources."""

from argparse import ArgumentParser
from pathlib import Path
from _common import ROOT
from vfr.io import emit, model_args, settings
from vfr.replay.build import rebuild

if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    model_args(p)
    p.add_argument("--sources", type=Path, default=Path("sources"))
    p.add_argument(
        "--pool",
        choices=["replay", "ranked", "turn-end-replay", "multi-image", "vismin", "vismin-validation"],
        default="replay",
    )
    p.add_argument("--work", type=Path, default=ROOT / "work")
    a = p.parse_args()
    if a.pool.startswith("vismin"):
        from vfr.replay.vismin import convert

        convert(
            a.sources / "VisMin-train",
            a.work,
            settings(a)["prompt"]["corrective_template"],
            a.pool == "vismin-validation",
        )
    else:
        emit(a.work / (a.pool + ".jsonl.gz"), rebuild(a, settings(a)))
