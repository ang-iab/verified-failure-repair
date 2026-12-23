"""Qwen3-VL collators that keep repair pairs intact and supervise answers only."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image

from vfr.training.answer_masking import (
    build_answer_only_labels,
    tokenize_answer_continuation,
)


TARGET_STYLES = {"terse", "corrective"}
TURN_END_TOKEN = "<|im_end|>"
TURN_END_TOKEN_ID = 151645


def select_pair_training_target(pair: Mapping[str, Any], cell_id: str, target_style: str) -> tuple[str, str]:
    """Return canonical answer and supervised target for one repair cell.

    Legacy pairs have no ``training_targets`` field.  They remain valid only
    for the default terse style, where falling back to the canonical answer is
    byte-identical to the original pipeline.
    """

    if target_style not in TARGET_STYLES:
        raise ValueError(f"unsupported target_style {target_style!r}")
    canonical = str(pair["answers"][cell_id])
    if canonical not in {"Yes", "No"}:
        raise ValueError(f"{pair.get('pair_id')}/{cell_id}: non-canonical answer {canonical!r}")
    target_root = pair.get("training_targets")
    if target_root is None:
        if target_style != "terse":
            raise ValueError(f"{pair.get('pair_id')}/{cell_id}: corrective target is missing")
        target = canonical
    else:
        if not isinstance(target_root, Mapping):
            raise ValueError(f"{pair.get('pair_id')}: training_targets must be a mapping")
        cell_targets = target_root.get(cell_id)
        if not isinstance(cell_targets, Mapping):
            raise ValueError(f"{pair.get('pair_id')}/{cell_id}: training target cell is missing")
        target = str(cell_targets.get(target_style, ""))
    if not target or target[0].isspace() or target != target.lstrip():
        raise ValueError(f"{pair.get('pair_id')}/{cell_id}: target has leading whitespace")
    expected_prefix = canonical if target_style == "terse" else f"{canonical}, "
    if target_style == "terse" and target != canonical:
        raise ValueError(f"{pair.get('pair_id')}/{cell_id}: terse target must equal canonical answer")
    if target_style == "corrective" and not target.startswith(expected_prefix):
        raise ValueError(
            f"{pair.get('pair_id')}/{cell_id}: corrective target does not begin "
            "with its exact canonical answer and comma"
        )
    return canonical, target


@dataclass
class CollatedAnswerBatch:
    model_inputs: dict[str, Any]
    labels: Any
    answer_token_counts: Any
    record_ids: list[str]
    answers: list[str]
    failure_types: list[str | None]
    sources: list[str | None]
    pair_ids: list[str | None]
    cell_ids: list[str | None]
    categories: list[str | None]
    sample_kinds: list[str]

    def to(self, device: Any) -> "CollatedAnswerBatch":
        import torch

        moved = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in self.model_inputs.items()
        }
        return CollatedAnswerBatch(
            moved,
            self.labels.to(device),
            self.answer_token_counts.to(device),
            self.record_ids,
            self.answers,
            self.failure_types,
            self.sources,
            self.pair_ids,
            self.cell_ids,
            self.categories,
            self.sample_kinds,
        )


class Qwen3VLPairCollator:
    def __init__(
        self,
        processor: Any,
        *,
        repo_root: str | Path,
        repair_prompt_template: str,
        max_sequence_tokens: int | None = None,
        target_style: str = "terse",
        supervise_turn_end: bool = False,
        pair_assignment_field: str | None = None,
        repair_prompt_templates: Mapping[str, str] | None = None,
    ) -> None:
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.tokenizer.padding_side = "left"
        self.repo_root = Path(repo_root).resolve()
        self.repair_prompt_template = repair_prompt_template
        self.max_sequence_tokens = max_sequence_tokens
        if target_style not in TARGET_STYLES:
            raise ValueError(f"unsupported target_style {target_style!r}")
        self.target_style = target_style
        self.supervise_turn_end = bool(supervise_turn_end)
        self.pair_assignment_field = str(pair_assignment_field) if pair_assignment_field else None
        self.repair_prompt_templates = dict(repair_prompt_templates or {})

    def render_prompt(self, instruction: str, *, has_image: bool, image_count: int | None = None) -> str:
        content: list[dict[str, Any]] = []
        count = int(has_image) if image_count is None else image_count
        if count < 0 or bool(count) != has_image:
            raise ValueError("image count conflicts with image presence")
        content.extend({"type": "image"} for _ in range(count))
        content.append({"type": "text", "text": instruction})
        messages = [{"role": "user", "content": content}]
        return str(self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    def collate_pairs(self, pairs: Sequence[Mapping[str, Any]]) -> CollatedAnswerBatch:
        if not pairs:
            raise ValueError("cannot collate an empty pair batch")
        rows = []
        for pair in pairs:
            questions = pair.get("questions")
            answers = pair.get("answers")
            if not isinstance(questions, Mapping) or set(questions) != {"q1", "q2"}:
                raise ValueError(f"{pair.get('pair_id')}: pair must contain exactly q1/q2 questions")
            if not isinstance(answers, Mapping) or set(answers) != {"q1", "q2"}:
                raise ValueError(f"{pair.get('pair_id')}: pair must contain exactly q1/q2 answers")
            target_style = self.target_style
            wrapper_id = None
            if self.pair_assignment_field is not None:
                assignment = pair.get(self.pair_assignment_field)
                if not isinstance(assignment, Mapping):
                    raise ValueError(
                        f"{pair.get('pair_id')}: missing {self.pair_assignment_field} assignment"
                    )
                target_style = str(assignment.get("target_style"))
                wrapper_id = str(assignment.get("wrapper_id"))
                expected_wrapper = {
                    "terse": "terse_v2",
                    "corrective": "corrective_v1",
                }.get(target_style)
                if wrapper_id != expected_wrapper:
                    raise ValueError(
                        f"{pair.get('pair_id')}: invalid pair-level style/wrapper "
                        f"assignment {target_style!r}/{wrapper_id!r}"
                    )
            for cell_id in ("q1", "q2"):
                canonical, target = select_pair_training_target(pair, cell_id, target_style)
                if wrapper_id is None:
                    instruction = self.repair_prompt_template.format(question=str(questions[cell_id]))
                else:
                    cell_targets = pair.get("training_targets", {}).get(cell_id, {})
                    wrappers = cell_targets.get("wrappers")
                    if not isinstance(wrappers, Mapping) or wrapper_id not in wrappers:
                        raise ValueError(
                            f"{pair.get('pair_id')}/{cell_id}: frozen wrapper {wrapper_id!r} is missing"
                        )
                    instruction = str(wrappers[wrapper_id])
                    template = self.repair_prompt_templates.get(wrapper_id)
                    if template is None:
                        raise ValueError(f"pair-level wrapper {wrapper_id!r} has no configured template")
                    expected_instruction = template.format(question=str(questions[cell_id]))
                    if instruction != expected_instruction:
                        raise ValueError(
                            f"{pair.get('pair_id')}/{cell_id}: frozen/configured "
                            f"wrapper {wrapper_id!r} drifted"
                        )
                rows.append(
                    {
                        "record_id": f"{pair['pair_id']}:{cell_id}",
                        "instruction": instruction,
                        "answer": target,
                        "canonical_answer": canonical,
                        "image_path": pair["image_path"],
                        "failure_type": pair["failure_type"],
                        "source": pair.get("source", {}).get("dataset") or pair.get("source_dataset"),
                        "pair_id": pair["pair_id"],
                        "cell_id": cell_id,
                        "category": None,
                        "sample_kind": "repair",
                    }
                )
        return self._collate_rows(rows)

    def collate_replay(self, records: Sequence[Mapping[str, Any]]) -> CollatedAnswerBatch:
        if not records:
            raise ValueError("cannot collate an empty replay batch")
        rows = []
        for record in records:
            modality = str(record.get("modality"))
            if modality not in {"image_text", "text_only", "multi_image_text"}:
                raise ValueError(f"{record.get('replay_id')}: invalid modality {modality!r}")
            rows.append(
                {
                    "record_id": str(record["replay_id"]),
                    "instruction": str(record["instruction"]),
                    "answer": str(record["answer"]),
                    "image_path": (record.get("image_path") if modality == "image_text" else None),
                    "failure_type": None,
                    "source": str(record.get("source_dataset")),
                    "pair_id": None,
                    "cell_id": None,
                    "category": str(record["category"]),
                    "sample_kind": "replay",
                }
            )
            if modality == "multi_image_text":
                from vfr.replay.schema import validate_multi_image_fields

                validate_multi_image_fields(dict(record))
                rows[-1]["image_paths"] = list(record["image_paths"])
        return self._collate_rows(rows)

    def _collate_rows(self, rows: Sequence[Mapping[str, Any]]) -> CollatedAnswerBatch:
        import torch

        image_paths = [
            list(row["image_paths"])
            if "image_paths" in row
            else [row["image_path"]]
            if row.get("image_path") is not None
            else []
            for row in rows
        ]
        has_images = [bool(paths) for paths in image_paths]
        if any(has_images) and not all(has_images):
            raise ValueError("a processor microbatch must be uniformly image-text or text-only")

        prompts = [
            self.render_prompt(str(row["instruction"]), has_image=has_image, image_count=len(paths))
            for row, has_image, paths in zip(rows, has_images, image_paths)
        ]
        answer_tokens = [
            tokenize_answer_continuation(
                self.tokenizer,
                prompt,
                str(row["answer"]) + (TURN_END_TOKEN if self.supervise_turn_end else ""),
            )
            for row, prompt in zip(rows, prompts)
        ]
        full_text = [
            prompt + str(row["answer"]) + (TURN_END_TOKEN if self.supervise_turn_end else "")
            for row, prompt in zip(rows, prompts)
        ]
        if self.supervise_turn_end:
            for row, tokenization in zip(rows, answer_tokens):
                if not tokenization.token_ids or tokenization.token_ids[-1] != TURN_END_TOKEN_ID:
                    raise ValueError(
                        f"{row['record_id']}: {TURN_END_TOKEN} did not tokenize to "
                        f"the required final id {TURN_END_TOKEN_ID}"
                    )

        images: list[Image.Image] = []
        try:
            if all(has_images):
                for paths in image_paths:
                    for raw_path in paths:
                        path = self._resolve_image(str(raw_path))
                        with Image.open(path) as image:
                            image.load()
                            images.append(image.convert("RGB"))
            encoded = self.processor(
                text=full_text,
                images=images if images else None,
                padding=True,
                return_tensors="pt",
            )
        finally:
            for image in images:
                image.close()

        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        if self.max_sequence_tokens is not None:
            actual = int(attention_mask.sum(dim=1).max().item())
            if actual > self.max_sequence_tokens:
                raise ValueError(
                    f"encoded sequence length {actual} exceeds configured "
                    f"maximum {self.max_sequence_tokens}; no silent truncation is allowed"
                )
        lengths = [item.token_count for item in answer_tokens]
        labels = build_answer_only_labels(input_ids, attention_mask, lengths)
        counts = labels[:, 1:].ne(-100).sum(dim=1)
        if counts.tolist() != lengths:
            raise AssertionError(f"supervised-token mismatch: labels={counts.tolist()}, answers={lengths}")
        return CollatedAnswerBatch(
            model_inputs=dict(encoded),
            labels=labels,
            answer_token_counts=counts.to(torch.long),
            record_ids=[str(row["record_id"]) for row in rows],
            answers=[str(row["answer"]) for row in rows],
            failure_types=[
                str(row["failure_type"]) if row.get("failure_type") is not None else None for row in rows
            ],
            sources=[str(row["source"]) if row.get("source") is not None else None for row in rows],
            pair_ids=[str(row["pair_id"]) if row.get("pair_id") is not None else None for row in rows],
            cell_ids=[str(row["cell_id"]) if row.get("cell_id") is not None else None for row in rows],
            categories=[str(row["category"]) if row.get("category") is not None else None for row in rows],
            sample_kinds=[str(row["sample_kind"]) for row in rows],
        )

    def _resolve_image(self, raw_path: str) -> Path:
        path = Path(raw_path)
        if not path.is_absolute():
            path = self.repo_root / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
