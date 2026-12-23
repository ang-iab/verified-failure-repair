"""Restore ranked rows by source ID. Keep the ordering in the released manifests."""

import hashlib
import json
from . import source_loaders as sources
from vfr.io import ROOT, records


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def source_rows(paths, root):
    coco = root / "data/COCOtrain2017"
    for name in ["detail_23k", "conversation_58k", "complex_reasoning_77k"]:
        category = "detailed_description" if name == "detail_23k" else "general_open_ended_vqa"
        yield from sources.iter_llava_component(
            paths[name + ".json"],
            component=name,
            category=category,
            repo_root=root,
            coco_image_root=coco,
            max_context_turns=4,
        )
    for split in sources.load_vqav2(
        paths["v2_OpenEnded_mscoco_train2014_questions.json"],
        paths["v2_mscoco_train2014_annotations.json"],
        repo_root=root,
        coco_image_root=coco,
    ):
        yield from split
    yield from sources.iter_coco_captions(
        paths["captions_train2017.json"], repo_root=root, coco_image_root=coco, min_words=5, max_words=80
    )
    yield from sources.iter_chartqa(
        paths["train_human.json"],
        repo_root=root,
        image_root=root / "data/replay/images/chartqa",
        authored_type="human",
    )
    yield from sources.iter_scienceqa(
        paths["problems.json"], repo_root=root, extracted_train_root=root / "data/replay/images/scienceqa"
    )
    yield from sources.iter_dolly(paths["databricks-dolly-15k.jsonl"].parent)


def key(row):
    return row["source_dataset"], row["source_example_id"]


def restore(ids, paths, root):
    wanted = {key(r) for r in ids}
    selected = {}
    for r in source_rows(paths, root):
        if key(r) in wanted:
            selected[key(r), digest(r["instruction"])] = r
    variants = json.loads((ROOT / "prompts/multi-image.json").read_text())
    if any("caption_id" in r for r in ids):
        captions = json.loads(paths["captions_train2017.json"].read_text())["annotations"]
        lookup = {c["id"]: c["caption"] for c in captions}
    for row in ids:
        target = row.get("base_answer")
        if "caption_id" in row:
            prompt = variants[row["prompt_variant"]].format(caption=lookup[row["caption_id"]])
        else:
            source = selected.get((key(row), row["instruction_sha256"]))
            if source is None:
                raise ValueError(f"Missing or changed source instruction for {key(row)}")
            prompt = source["instruction"]
            if row["target_source"] == "dataset_reference":
                target = source["answer"]
        if digest(prompt) != row["instruction_sha256"] or (target and digest(target) != row["answer_sha256"]):
            raise ValueError(f"Upstream text changed for {key(row)}")
        yield dict(row, instruction=prompt, answer=target, replay_split="train")


def rebuild(args, cfg):
    from vfr.evaluation import load
    from vfr.training.pair_collator import Qwen3VLPairCollator
    from .generation import generate_replay_answers

    ids = list(records(ROOT / f"data/train/{args.pool}.ids.jsonl.gz"))
    paths = {x.name: x for x in args.sources.glob("*/*") if x.is_file()}
    paths.setdefault(
        "captions_train2017.json", args.image_root / "data/COCO2017_annotations/captions_train2017.json"
    )
    model = None
    changed = 0
    for row in restore(ids, paths, args.image_root):
        if row["answer"] is None:
            if model is None:
                model, processor = load(cfg)
                collator = Qwen3VLPairCollator(
                    processor,
                    repo_root=args.image_root,
                    repair_prompt_template=cfg["prompt"]["repair_template"],
                    max_sequence_tokens=cfg["runtime"]["max_text_tokens"],
                )
            if "image_paths" in row:
                from vfr.benchmarks.generate import respond

                paths_for_row = [args.image_root / p for p in row["image_paths"]]
                row["answer"] = respond(model, processor, paths_for_row, row["instruction"], 512)
            else:
                row["answer"] = generate_replay_answers(
                    model=model,
                    processor=processor,
                    collator=collator,
                    records=[row],
                    max_new_tokens=row["max_new_tokens"],
                )[0]
        if not row["answer"]:
            raise ValueError(f"Empty target for {row['replay_id']}")
        if digest(row["answer"]) != row["answer_sha256"]:
            changed += 1
        yield row
    print("Regenerated targets differing from the original", changed)
