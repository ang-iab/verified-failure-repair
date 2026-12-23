"""UTF-8 records, with optional gzip compression."""

import csv
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def records(path):
    path = Path(path)
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf8") as src:
        if ".csv" in path.suffixes:
            yield from csv.DictReader(src)
        else:
            for line in src:
                if line.strip():
                    yield json.loads(line)


def emit(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with (gzip.open if path.suffix == ".gz" else open)(path, "xt", encoding="utf8") as dst:
        for row in rows:
            dst.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def model_args(parser):
    parser.add_argument("--config", type=Path, default=ROOT / "configs/vfr/seed-42.json")
    parser.add_argument("--image-root", type=Path, default=Path("."))
    parser.add_argument("--model", help="Local snapshot of the pinned base model")


def settings(args):
    cfg = json.loads(args.config.read_text())
    if args.model:
        cfg["model"].update(model_id=args.model, local_files_only=True, revision=None)
    else:
        cfg["model"]["local_files_only"] = False
    return cfg
