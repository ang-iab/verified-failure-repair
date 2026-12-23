"""Greedy frozen-base replay answers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence, Mapping

from PIL import Image
from vfr.training.pair_collator import Qwen3VLPairCollator


def generate_replay_answers(
    *,
    model: Any,
    processor: Any,
    collator: Qwen3VLPairCollator,
    records: Sequence[Mapping[str, Any]],
    max_new_tokens: int,
    return_generated_token_counts: bool = False,
) -> list[str] | tuple[list[str], list[int]]:
    import torch

    has_images = [record.get("modality") == "image_text" for record in records]
    if any(has_images) and not all(has_images):
        raise ValueError("generation batch mixes image-text and text-only records")
    prompts = [
        collator.render_prompt(str(record["instruction"]), has_image=has_image)
        for record, has_image in zip(records, has_images)
    ]
    images = []
    if all(has_images):
        for record in records:
            path = Path(str(record["image_path"]))
            if not path.is_absolute():
                path = collator.repo_root / path
            source = Image.open(path)
            source.load()
            images.append(source.convert("RGB"))
            source.close()
    try:
        inputs = processor(
            text=prompts,
            images=images if images else None,
            padding=True,
            return_tensors="pt",
        )
    finally:
        for image in images:
            image.close()
    inputs = {
        key: value.to("cuda") if isinstance(value, torch.Tensor) else value for key, value in inputs.items()
    }
    prompt_length = int(inputs["input_ids"].shape[1])
    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            pad_token_id=processor.tokenizer.pad_token_id,
            eos_token_id=processor.tokenizer.eos_token_id,
        )
    continuations = generated_ids[:, prompt_length:]
    answers = [
        str(value).strip()
        for value in processor.tokenizer.batch_decode(
            continuations,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
    ]
    if not return_generated_token_counts:
        return answers
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        generated_token_counts = [int(continuations.shape[1])] * len(answers)
    else:
        generated_token_counts = [int(row.ne(int(pad_token_id)).sum().item()) for row in continuations]
    return answers, generated_token_counts
