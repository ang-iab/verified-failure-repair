"""Materialize the two conversions from the pinned public Arrow shards."""

import ast
import csv
from collections import defaultdict
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import re
import tempfile

from vfr.io import ROOT, records, emit


def image_path(row):
    return row["path"]


def clean(s):
    return " ".join(s.split()).rstrip(".").lower()


def controlled_unit(edit, source, wrapper):
    selected = source if edit["selected_member"] == "source" else edit
    true = clean(selected["caption"])
    captions = [clean(source["caption"]), clean(edit["caption"])]
    questions = {
        f"q{i + 1}": f'Does the image match this description: "{caption}"?'
        for i, caption in enumerate(captions)
    }
    answers = {
        "q1": "Yes" if edit["selected_member"] == "source" else "No",
        "q2": "No" if edit["selected_member"] == "source" else "Yes",
    }
    targets = {
        key: dict(
            terse=value,
            corrective=f'{value}, the image matches this description: "{true}".',
            wrappers=dict(corrective_v1=wrapper.format(question=questions[key])),
        )
        for key, value in answers.items()
    }
    return dict(
        schema_version="vismin_controlled_pair_v1",
        arm="VisMin-controlled",
        pair_id="VisMin-controlled/" + edit["row_key"],
        image_path=image_path(selected),
        image_sha256=selected["sha256"],
        questions=questions,
        answers=answers,
        training_targets=targets,
        failure_type="vismin/" + edit["category"],
        vismin_category=edit["category"],
        source_dataset="VisMin",
        source=dict(dataset="VisMin"),
        split="train",
    )


def official_builder(folder):
    # Use only the pinned export class and formatting function, without CLIP imports.
    nodes = []
    for name, sha, symbol in [
        ("utils.py", "96c9dba901e4d9e2ab3b5f14b02b26f1666fd15dd5e5834fb23b7c9c6068dc35", "format_caption"),
        (
            "prepare_hn_data_mllm.py",
            "1ad681db925ac8765f0427fdaf48a64a8db4970b21d71654e6f41d2a6dd52d46",
            "MllmTrainDataProcessor",
        ),
    ]:
        code = (folder / name).read_bytes()
        if hashlib.sha256(code).hexdigest() != sha:
            raise ValueError("VisMin builder hash mismatch")
        nodes.append(next(node for node in ast.parse(code).body if getattr(node, "name", None) == symbol))
    namespace = dict(
        random=random,
        re=re,
        csv=csv,
        json=json,
        os=os,
        defaultdict=defaultdict,
        logger=logging.getLogger("VisMin"),
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "VisMin", "exec"), namespace)
    builder = namespace["MllmTrainDataProcessor"]()
    builder.templates = {}
    for task, name in (("IMAGE", "get_image_task_mcq_answer"), ("TEXT", "get_text_task_mcq_answer")):
        fn = next(n for n in nodes[1].body if isinstance(n, ast.FunctionDef) and n.name == name)
        assignment = next(n for n in fn.body if isinstance(n, ast.Assign))
        builder.templates[task] = compile(ast.Expression(assignment.value), name, "eval")
    return builder


def native_units(selected, parents, folder, validation=False):
    training, mapping = [], {}
    for edit in selected:
        source = parents[edit["source_image_id"]]
        # One sample per edit preserves the exact caption binding even if a
        # source has multiple edits. Sampling order is recorded in the manifest.
        training.append(
            dict(
                image_id=source["image_id"],
                caption=source["caption"],
                image_path=image_path(source),
                negatives=[
                    dict(
                        edit_id=edit["image_id"],
                        edited_caption=edit["caption"],
                        edited_image_path=image_path(edit),
                    )
                ],
            )
        )
        for task in ("image", "text"):
            key = f"{source['image_id']}.{edit['image_id']}.{task}_task"
            if key in mapping:
                raise RuntimeError("Selected release builder IDs collide; do not silently discard samples")
            mapping[key] = (edit, source, task.upper())

    # Include optional captioning draws before filtering to the two choice tasks.
    builder = official_builder(folder)
    random.seed(20261023 if validation else 42)
    grouped = defaultdict(list)
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "rows.csv"
        builder.export_itm_data(training, str(path))
        with path.open() as source:
            for row in csv.DictReader(source):
                if row["edit_id"] in mapping:
                    grouped[row["edit_id"]].append(row)
    for key, (edit, source, task) in mapping.items():
        rows = grouped[key]
        if len(rows) != 2:
            raise ValueError("Expected two choice rows per training unit")
        uid = "VisMin-native/" + edit["row_key"] + "/" + task
        unit = dict(
            arm="VisMin-native",
            split="train",
            unit_id=uid,
            pair_id=uid,
            task=task,
            failure_type="vismin/" + edit["category"],
            vismin_category=edit["category"],
            rows=[
                dict(
                    image_paths=[v for v in (r["image_path_1"], r["image_path_2"]) if v],
                    instruction=r["question"],
                    target=r["answer"],
                )
                for r in rows
            ],
        )
        if validation:
            unit["split"] = "validation"
            formatter = builder.export_itm_data.__globals__["format_caption"]
            captions = [formatter(r["caption"]) for r in (source, edit)]
            for i, row in enumerate(unit["rows"]):
                row.update(choices(builder, task, captions, i, row["target"]))
        yield unit


def choices(builder, task, captions, i, target):
    # Recover the author's answer template and change only the choice binding.
    def alternatives(choice, index):
        text = captions[index]
        return eval(builder.templates[task], {}, dict(choice=choice, description=text, caption=text))

    keys = ("First", "Second") if task == "IMAGE" else ("A", "B")
    (gold,) = [k for k in keys if target in alternatives(k, i)]
    wrong = next(k for k in keys if k != gold)
    hits = [n for n, s in enumerate(alternatives(gold, i)) if s == target]
    foils = alternatives(wrong, 1 - i if task == "TEXT" else i)
    (foil,) = {foils[n] for n in hits}
    return dict(gold=gold, candidates={gold: target, wrong: foil})


def unpack(folder, dest, ids):
    import pyarrow as pa

    wanted = {
        r[k + "_row_key"]: r[("edited" if k == "edit" else k) + "_image_sha256"]
        for r in ids
        for k in ["source", "edit"]
    }
    result = {}
    dest.mkdir(parents=True, exist_ok=True)
    shards = json.loads((ROOT / "configs/vismin-sources.json").read_text())
    for i, name in enumerate(sorted(shards)):
        index = 0
        for batch in pa.ipc.open_stream(str(folder / name)):
            for row in batch.to_pylist():
                key = f"shard{i:03d}/row{index:05d}"
                index += 1
                if key not in wanted:
                    continue
                raw = row.pop("image")["bytes"]
                digest = hashlib.sha256(raw).hexdigest()
                if digest != wanted[key]:
                    raise ValueError(f"Unexpected image for {key}")
                path = dest / digest
                if not path.exists():
                    path.write_bytes(raw)
                result[key] = dict(row, row_key=key, sha256=digest, path=str(path.resolve()))
    return result


def convert(folder, work, wrapper, validation=False):
    suffix = "-validation" if validation else ""
    ids = list(records(ROOT / f"data/train/vismin{suffix}.ids.jsonl.gz"))
    rows = unpack(folder, work / "vismin-images", ids)
    edits, parents, native = [], {}, []
    for ref in ids:
        source = rows[ref["source_row_key"]]
        edit = dict(rows[ref["edit_row_key"]], selected_member=ref["selected_member"])
        parents[edit["source_image_id"]] = source
        edits.append(controlled_unit(edit, source, wrapper))
        if ref["native_order"] is not None:
            native.append((ref["native_order"], edit))
    if validation:
        for row in edits:
            row["split"] = "validation"
    emit(work / f"vismin-controlled{suffix}.jsonl.gz", edits)
    emit(
        work / f"vismin-native{suffix}.jsonl.gz",
        native_units([e for _, e in sorted(native)], parents, folder, validation),
    )
