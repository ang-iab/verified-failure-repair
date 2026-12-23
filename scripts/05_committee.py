"""Apply the three blind judge votes to each pair, or replay the released votes offline."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from _common import ROOT
from vfr.io import records, emit
from vfr.verification.committee import from_votes, deterministic_score
from vfr.verification.providers import votes


def replay():
    for row in records(ROOT / "tables/data/votes.csv.gz"):
        values = {k: [row[k + n] for n in "12"] for k in ("claude", "gemini", "seed")}
        labels = {"q1": row["label1"], "q2": row["label2"]}
        yield {"pair_id": row["pair"], "decision": from_votes(values, labels)["decision"]}


def verify(args):
    import json

    # Store offsets instead of keeping full multimodal records in RAM.
    # The first-round failures preceded the hash-ranked second-round pool.
    initial = {r["pair_id"] for r in records(ROOT / "data/train/round-one.jsonl.gz")}
    first, order = [], []
    with args.input.open("rb") as source:
        while True:
            offset = source.tell()
            line = source.readline()
            if not line:
                break
            r = json.loads(line)
            if r["pair_id"] in initial:
                first.append((r["failure_type"], 0, offset))
            else:
                order.append((r["failure_type"], deterministic_score(r["pair_id"], args.seed), offset))
        counts, tried = Counter(), Counter()
        with args.votes.open("x") as log:
            for kind, rank, offset in first + sorted(order):
                if rank:
                    tried[kind] += 1
                    if tried[kind] > 20000:
                        continue
                if counts[kind] >= args.quota:
                    continue
                source.seek(offset)
                r = json.loads(source.readline())
                values = votes(args.image_root / r["image_path"], r["questions"])
                print(json.dumps(dict(pair_id=r["pair_id"], votes=values)), file=log, flush=True)
                r["committee"] = from_votes(values, r["stored_answers"])
                if r["committee"]["decision"] == "keep_valid_failure":
                    counts[kind] += 1
                    yield r
        print(dict(counts))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true", help="Send images to three paid providers")
    p.add_argument("--input", type=Path, default=Path("work/failures.jsonl"))
    p.add_argument("--image-root", type=Path, default=Path("."))
    p.add_argument("--output", type=Path)
    p.add_argument("--votes", type=Path, default=Path("work/votes.jsonl"))
    p.add_argument("--seed", default="committee_quota_3000_per_type_v1")
    p.add_argument("--quota", type=int, default=3000)
    a = p.parse_args()
    if a.live:
        emit(a.output or "work/verified.jsonl", verify(a))
    else:
        emit(a.output or "work/decisions.jsonl", replay())
