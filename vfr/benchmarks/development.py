"""Batched deterministic inference using the audited Qwen3-VL PEFT loader."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from qwen_vl_utils import process_vision_info


def _messages(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    image_path = record.get("image_path")
    if image_path is not None:
        content.append({"type": "image", "image": f"file://{image_path}"})
    content.append({"type": "text", "text": str(record["prompt"])})
    return [{"role": "user", "content": content}]


def generate_batch(
    model: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    max_new_tokens: int,
) -> list[str]:
    """Generate an aligned batch; image-text and text-only rows may not mix."""
    if not records:
        return []
    has_images = [record.get("image_path") is not None for record in records]
    if any(has_images) and not all(has_images):
        raise ValueError("image-text and text-only records must use separate inference batches")

    rendered: list[str] = []
    images: list[Any] = []
    for record in records:
        messages = _messages(record)
        rendered.append(
            model.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )
        if all(has_images):
            sample_images, videos, _ = process_vision_info(
                messages,
                image_patch_size=16,
                return_video_kwargs=True,
                return_video_metadata=True,
            )
            if videos:
                raise ValueError("hallucination benchmark v1 does not contain video")
            if sample_images is None or len(sample_images) != 1:
                raise ValueError(f"expected exactly one image, found {sample_images}")
            images.extend(sample_images)

    encoded = model.processor(
        text=rendered,
        images=images if images else None,
        videos=None,
        padding=True,
        do_resize=False,
        return_tensors="pt",
    )
    encoded = encoded.to(model.model.device)
    if hasattr(model.model, "dtype"):
        encoded = encoded.to(model.model.dtype)
    kwargs = dict(model.generate_kwargs)
    kwargs["max_new_tokens"] = int(max_new_tokens)
    with torch.inference_mode():
        generated = model.model.generate(**encoded, **kwargs)
    prompt_width = int(encoded.input_ids.shape[1])
    continuations = generated[:, prompt_width:]
    outputs = model.processor.tokenizer.batch_decode(
        continuations,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    if len(outputs) != len(records):
        raise RuntimeError(f"prediction-to-sample misalignment: {len(outputs)} != {len(records)}")
    return [str(output) for output in outputs]


def binary_tasks(name, sources, wanted):
    import json

    folder = sources / name
    suffix = " Please answer yes or no."
    if name == "RePOPE":
        for subset in ("random", "popular", "adversarial"):
            for line in (folder / f"coco_repope_{subset}.json").read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                key = f"repope:{subset}:{r['question_id']}"
                if key in wanted:
                    wanted.remove(key)
                    yield dict(
                        sample_id=key,
                        prompt=r["text"] + suffix,
                        image_path=str((folder / "val2014" / r["image"]).resolve()),
                        answer=r["label"].capitalize(),
                    )
    else:
        for r in json.loads((folder / "HallusionBench.json").read_text()):
            fields = ("category", "subcategory", "visual_input", "set_id", "figure_id", "question_id")
            key = "hallusion:" + ":".join(str(r[k]) for k in fields)
            if key not in wanted:
                continue
            wanted.remove(key)
            path = str((folder / r["filename"]).resolve()) if int(r["visual_input"]) else None
            yield dict(
                sample_id=key,
                prompt=r["question"] + suffix,
                image_path=path,
                answer="Yes" if str(r["gt_answer"]) == "1" else "No",
            )
    if wanted:
        raise ValueError(f"Missing {len(wanted)} retained {name} items")


def amber_tasks(folder):
    import json

    queries = json.loads((folder / "query_all.json").read_text())
    annotations = json.loads((folder / "annotations.json").read_text())
    for q, ref in zip(queries, annotations, strict=True):
        assert int(q["id"]) == int(ref["id"])
        gen = ref["type"] == "generative"
        yield dict(
            id=int(q["id"]),
            image_path=str((folder / "image" / q["image"]).resolve()),
            prompt=q["query"] + ("" if gen else "\nPlease answer yes or no."),
            generative=gen,
        )
