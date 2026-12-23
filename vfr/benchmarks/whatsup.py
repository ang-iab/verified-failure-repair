"""Controlled subset of What’sUp with reversed relations and cyclic options."""

import json
import hashlib
from pathlib import Path
from vfr.io import ROOT, records

CONFIG = json.loads((ROOT / "prompts/benchmarks.json").read_text())

RELATIONS = ("to the left of", "to the right of", "in front of", "behind", "under", "on")
OPPOSITE = dict(zip(RELATIONS, ("to the right of", "to the left of", "behind", "in front of", "on", "under")))


def split_caption(caption):
    hits = [(r, caption.split(" " + r + " ")) for r in RELATIONS if " " + r + " " in caption]
    if len(hits) != 1 or len(hits[0][1]) != 2:
        raise ValueError("Ambiguous released relation: " + caption)
    relation, (subject, obj) = hits[0]
    if not subject.startswith(("A ", "An ", "a ", "an ")):
        raise ValueError("Caption does not begin with an article")
    return subject, relation, obj


def questions(caption):
    subject, relation, obj = split_caption(caption)
    true = caption[0].lower() + caption[1:]
    opposite = subject[0].lower() + subject[1:] + " " + OPPOSITE[relation] + " " + obj
    return {"q1": "In the image, is there " + true + "?", "q2": "In the image, is there " + opposite + "?"}


def mcq(captions, rotation):
    if len(captions) != 4 or rotation not in range(4):
        raise ValueError("Four options and cyclic rotations only")
    values = captions[-rotation:] + captions[:-rotation] if rotation else captions[:]
    options = dict(zip("ABCD", values))
    config = CONFIG
    text = "Question: " + config["whatsup_question"] + "\nOptions:\n"
    text += "".join(f"{k}. {v}\n" for k, v in options.items())
    text += config["whatsup_mcq_suffix"]
    return options, text, "ABCD"[rotation]


def images(folder):
    expected = {x["image"]: x["sha256"] for x in records(ROOT / "tables/data/whatsup.csv.gz")}
    files = {"A": "controlled_images_dataset.json", "B": "controlled_clevr_dataset.json"}
    for subset, name in files.items():
        for index, row in enumerate(json.loads((folder / name).read_text())):
            key = f"{subset}/{index:04d}"
            path = folder / Path(row["image_path"]).relative_to("data")
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected[key]:
                raise ValueError(f"Unexpected image {key}")
            yield key, path, row["caption_options"]


def binary(folder, condition):
    for key, path, captions in images(folder):
        pair = questions(captions[0])
        if condition in ("restated", "black"):
            if key[0] != "A" or split_caption(captions[0])[1] not in ("on", "under"):
                continue
            if condition == "restated":
                pair = {
                    k: v.replace(" on ", " above ").replace(" under ", " below ") for k, v in pair.items()
                }
        for cell, question in pair.items():
            yield dict(pair=key, cell=cell, question=question, label="Yes" if cell == "q1" else "No"), path
