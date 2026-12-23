"""Download pinned upstream files, or verify local training and evaluation images."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from _common import ROOT
from vfr.io import records
from vfr.evaluation import image_file


def check(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def fetch(url, path, expected, member=None):
    if path.exists():
        check(path, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as scratch:
        temp = Path(scratch) / "download"
        with urlopen(url, timeout=180) as src, temp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if member:
            with ZipFile(temp) as archive, archive.open(member) as src:
                temp = Path(scratch) / "member"
                with temp.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        check(temp, expected)
        temp.rename(path)


def annotations(root):
    base = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
    for name, digest in {
        "captions_train2017.json": "4b62086319480e0739ef390d04084515defb9c213ff13605a036061e33314317",
        "instances_train2017.json": "610fce4944abdeb15354cc765333805529359d12d88f2f711393ca586901d01d",
    }.items():
        fetch(base, root / "data/COCO2017_annotations" / name, digest, "annotations/" + name)
    fetch(
        "https://downloads.cs.stanford.edu/nlp/data/gqa/sceneGraphs.zip",
        root / "data/GQA_sceneGraphs/train_sceneGraphs.json",
        "db9de9f9ec49336e85b02d4e3b8588ccc8f72365e6d60839344c294c093bc00b",
        "train_sceneGraphs.json",
    )


def verify(root, selection):
    files = set()
    if selection in ("eval", "all"):
        for r in records(ROOT / "tables/data/items.csv.gz"):
            files.add((image_file(r["source"], r["image"]), r["sha256"]))
    if selection in ("train", "all"):
        for path in (ROOT / "data/train").glob("*.jsonl.gz"):
            if ".ids." not in path.name:
                files.update((Path(r["image_path"]), r["image_sha256"]) for r in records(path))
    if selection in ("replay", "all"):
        for path in (ROOT / "data/train").glob("*.ids.jsonl.gz"):
            for r in records(path):
                if r.get("image_path"):
                    files.add((Path(r["image_path"]), r["image_sha256"]))
                if "image_paths" in r:
                    files.update(zip(map(Path, r["image_paths"]), r["image_hashes"]))
    for path, digest in sorted(files):
        check(root / path, digest)
    print(len(files), "images verified")


def replay_images(root, sources):
    # Only image IDs referenced by the training manifests are needed.
    chart = "https://raw.githubusercontent.com/vis-nlp/ChartQA/044eabfc306abfe9340c5741f0093aefc5973d06/ChartQA%20Dataset/train/png/"
    archive = sources / "ScienceQA/train.zip"
    fetch(
        "https://scienceqa.s3.us-west-1.amazonaws.com/images/train.zip",
        archive,
        "7ceb1b8c5be72cc144d53b2aaf53a3a08f4c33c3151356f607b07cc1d58d6386",
    )
    with ZipFile(archive) as files:
        for path in (ROOT / "data/train").glob("*.ids.jsonl.gz"):
            for r in records(path):
                if r.get("source_dataset") not in ("chartqa", "scienceqa"):
                    continue
                target = root / r["image_path"]
                if r["source_dataset"] == "chartqa":
                    fetch(chart + target.name, target, r["image_sha256"])
                else:
                    if not target.exists():
                        target.parent.mkdir(exist_ok=True, parents=True)
                        target.write_bytes(
                            files.read(f"train/{r['image_id']}/" + target.name.split("_", 1)[1])
                        )
                    check(target, r["image_sha256"])


def main(a):
    if a.group == "replay-images":
        return replay_images(a.root, a.sources)
    if a.group == "benchmarks" and a.only in (None, "AMBER"):
        base = "https://raw.githubusercontent.com/junyangwang0410/AMBER/534babf6bbfcce2e735c26289dedfb21cef3c939/data/"
        fetch(
            base + "query/query_all.json",
            a.sources / "AMBER/query_all.json",
            "127680ae61f7d4a92d2f7f07a8deaec07f0689b194d2c7c0f41ead7bd2c5bcf5",
        )
        fetch(
            base + "annotations.json",
            a.sources / "AMBER/annotations.json",
            "db22a436c4836fbb295e60b4e80d519573077579fb7032f01b193c1bd022b797",
        )

    if a.group == "verify":
        return verify(a.root, a.selection)
    if a.group == "core":
        return annotations(a.root)
    if a.group == "vismin":
        folder = a.sources / "VisMin-train"
        base = "https://huggingface.co/datasets/mair-lab/vismin/resolve/760c61fec7f75fb6d9fab0da82a40c34225ae7cf/data/train/"
        for name, sha in json.loads((ROOT / "configs/vismin-sources.json").read_text()).items():
            fetch(base + name, folder / name, sha)
        code = "https://raw.githubusercontent.com/rabiulcste/vismin/29ce2c013b936af26233bb9d7c42ea625e05b28e/"
        fetch(
            code + "commons/utils.py",
            folder / "utils.py",
            "96c9dba901e4d9e2ab3b5f14b02b26f1666fd15dd5e5834fb23b7c9c6068dc35",
        )
        return fetch(
            code + "data_maker/prepare_hn_data_mllm.py",
            folder / "prepare_hn_data_mllm.py",
            "1ad681db925ac8765f0427fdaf48a64a8db4970b21d71654e6f41d2a6dd52d46",
        )
    replay = {"ChartQA", "Dolly", "LLaVA", "ScienceQA", "VQAv2", "COCO"}
    for r in records(ROOT / "tables/sources.csv"):
        if (r["source"] in replay) != (a.group == "replay"):
            continue
        if a.only and r["source"] != a.only:
            continue
        # Unlike the optional text fetcher in tables/, retain original image columns locally.
        folder = "vlmeval" if r["file"].endswith(".tsv") else r["source"]
        fetch(r["url"], a.sources / folder / r["file"], r["sha256"], r["member"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("group", choices=["core", "replay-images", "replay", "vismin", "benchmarks", "verify"])
    p.add_argument("--only", help="Restrict a replay or benchmark download to one source name")
    p.add_argument("--sources", type=Path, default=Path("sources"))
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--selection", choices=["train", "eval", "replay", "all"], default="all")
    main(p.parse_args())
