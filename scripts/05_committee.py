"""Apply the three blind judge votes to each pair, or replay the released votes offline."""

import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from _common import ROOT
from vfr.io import records, emit
from vfr.verification.committee import from_votes, deterministic_score
from vfr.verification.journal import VoteLog
from vfr.verification.providers import ProviderError, votes


def replay():
    for row in records(ROOT / "tables/data/votes.csv.gz"):
        values = {k: [row[k + n] for n in "12"] for k in ("claude", "gemini", "seed")}
        labels = {"q1": row["label1"], "q2": row["label2"]}
        yield {"pair_id": row["pair"], "decision": from_votes(values, labels)["decision"]}


def verify(args, log):
    # Store offsets instead of keeping full multimodal records in RAM.
    # The first-round failures preceded the hash-ranked second-round pool.
    initial = {r["pair_id"] for r in records(ROOT / "data/train/round-one.jsonl.gz")}
    first, order = [], []
    with args.input.open("rb") as source:
        seen = set()
        while True:
            offset = source.tell()
            line = source.readline()
            if not line:
                break
            r = json.loads(line)
            key = r["pair_id"]
            if key in seen:
                raise ValueError("Duplicate input pair")
            seen.add(key)
            if key in initial:
                first.append((r["failure_type"], 0, offset))
            else:
                order.append((r["failure_type"], deterministic_score(key, args.seed), offset))
        del seen, initial

        # Replay the same traversal, including the per-type second-round limit.
        counts, tried = Counter(), Counter()
        for kind, rank, offset in first + sorted(order):
            if rank:
                tried[kind] += 1
                if tried[kind] > 20000:
                    continue
            if counts[kind] >= args.quota:
                continue
            source.seek(offset)
            r = json.loads(source.readline())
            key = r["pair_id"]
            if key in log.saved:
                values = log.saved.pop(key)
            else:
                partial = log.begin(key)
                values = votes(args.image_root / r["image_path"], r["questions"], partial, log.checkpoint)
                log.commit(values)
            r["committee"] = from_votes(values, r["stored_answers"])
            if r["committee"]["decision"] == "keep_valid_failure":
                counts[kind] += 1
                yield r
        if log.saved or log.current:
            raise ValueError("Vote log contains pairs outside the requested run")
        print(dict(counts))


def live(args):
    import fcntl
    from tempfile import TemporaryDirectory

    output = args.output or Path("work/verified.jsonl")
    pending = args.votes.with_name(args.votes.name + ".pending")
    paths = (output, args.input, args.votes, pending)
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Input, output and vote paths must be distinct")
    if not args.resume and (output.exists() or pending.exists()):
        raise FileExistsError("Existing run. Use --resume with the original votes file.")
    output.parent.mkdir(parents=True, exist_ok=True)
    args.votes.parent.mkdir(parents=True, exist_ok=True)
    with args.votes.open("r+b" if args.resume else "x+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log = VoteLog(stream, pending)
        # Rebuild from the durable votes. Publish only a complete verified file.
        with TemporaryDirectory(dir=output.parent) as work:
            rebuilt = Path(work) / output.name
            emit(rebuilt, verify(args, log))
            rebuilt.replace(output)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true", help="Send images to three paid providers")
    p.add_argument("--resume", action="store_true", help="Restore this live run from its vote log")
    p.add_argument("--input", type=Path, default=Path("work/failures.jsonl"))
    p.add_argument("--image-root", type=Path, default=Path("."))
    p.add_argument("--output", type=Path)
    p.add_argument("--votes", type=Path, default=Path("work/votes.jsonl"))
    p.add_argument("--seed", default="committee_quota_3000_per_type_v1")
    p.add_argument("--quota", type=int, default=3000)
    a = p.parse_args()
    if a.resume and not a.live:
        p.error("--resume requires --live")
    if a.live:
        try:
            live(a)
        except ProviderError as exc:
            p.exit(1, f"{exc}. Check access and retry with --resume.\n")
        except KeyboardInterrupt:
            p.exit(130, "Interrupted. Continue with --live --resume.\n")
    else:
        emit(a.output or "work/decisions.jsonl", replay())
