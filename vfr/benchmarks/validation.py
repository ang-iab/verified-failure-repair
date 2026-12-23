"""First differing token in the two published choices for VisMin tuning."""

from PIL import Image
from vfr.io import records
from vfr.evaluation import load
from vfr.training.pair_collator import Qwen3VLPairCollator


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    raise ValueError("Choice continuations must diverge before either ends")


def requests(path):
    for unit in records(path):
        uid = unit["pair_id"]
        if unit["split"] != "validation":
            raise ValueError("Expected the independent VisMin validation population")
        if "rows" in unit:
            for row in unit["rows"]:
                yield uid, row
        else:
            for key in ("q1", "q2"):
                target = unit["training_targets"][key]["corrective"]
                gold = unit["answers"][key]
                wrong = "No" if gold == "Yes" else "Yes"
                foil = wrong + target[len(gold) :]
                yield (
                    uid,
                    dict(
                        image_paths=[unit["image_path"]],
                        instruction=unit["training_targets"][key]["wrappers"]["corrective_v1"],
                        gold=gold,
                        candidates={gold: target, wrong: foil},
                    ),
                )


def score_validation(cfg, adapter, path):
    import torch

    model, processor = load(cfg, adapter)
    collator = Qwen3VLPairCollator(processor, repo_root=path.parent, repair_prompt_template="{question}")
    with torch.inference_mode():
        for uid, row in requests(path):
            images = []
            for p in row["image_paths"]:
                with Image.open(p) as source:
                    images.append(source.convert("RGB"))
            prompt = collator.render_prompt(row["instruction"], has_image=True, image_count=len(images))
            choices = sorted(row["candidates"])
            encoded = [
                processor(text=[prompt + row["candidates"][k]], images=images, return_tensors="pt")
                for k in choices
            ]
            ids = [e.input_ids[0].tolist() for e in encoded]
            pos = first_difference(*ids)
            inputs = encoded[0]
            for key in ("input_ids", "attention_mask", "token_type_ids"):
                if key in inputs:
                    inputs[key] = inputs[key][:, :pos]
            logits = model(**inputs.to("cuda"), use_cache=False).logits[0, -1].float()
            scores = logits[[x[pos] for x in ids]].tolist()
            pred = choices[int(scores[1] > scores[0])] if scores[0] != scores[1] else "TIE"
            yield dict(unit=uid, prediction=pred, correct=pred == row["gold"], choice_logits=scores)
