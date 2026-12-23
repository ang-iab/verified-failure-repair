"""Load approved replay sources into a compact common candidate representation."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from vfr.replay.image_registry import repository_path
from vfr.replay.normalize import (
    clean_stored_text,
    normalize_binary_answer,
    normalize_for_dedup,
    strip_image_tokens,
)


def _candidate(
    *,
    source_dataset: str,
    source_example_id: str,
    category: str,
    instruction: str,
    answer: str,
    image_path: str | None,
    image_id: str | None,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "source_dataset": source_dataset,
        "source_split": "train",
        "source_example_id": str(source_example_id),
        "category": category,
        "instruction": clean_stored_text(instruction),
        "answer": clean_stored_text(answer),
        "image_path": image_path,
        "image_id": None if image_id is None else str(image_id),
        "metadata": metadata,
    }


def _coco_identity(image_value: object) -> tuple[str, str]:
    name = Path(str(image_value)).name
    stem = Path(name).stem
    digits = "".join(character for character in stem if character.isdigit())
    if not digits:
        raise ValueError(f"cannot derive COCO image ID from {image_value!r}")
    image_id = str(int(digits))
    return image_id, f"{int(image_id):012d}.jpg"


def iter_llava_component(
    path: Path,
    *,
    component: str,
    category: str,
    repo_root: Path,
    coco_image_root: Path,
    max_context_turns: int,
) -> Iterator[dict[str, Any]]:
    records = json.loads(path.read_text(encoding="utf-8"))
    for record_index, record in enumerate(records):
        conversation_id = str(record.get("id", record_index))
        image_value = record.get("image")
        if not image_value:
            continue
        try:
            image_id, filename = _coco_identity(image_value)
        except ValueError:
            continue
        image_path = coco_image_root / filename
        repo_path = repository_path(repo_root, image_path)
        conversations = record.get("conversations")
        if not isinstance(conversations, list):
            continue
        history: list[tuple[str, str]] = []
        pending_user: tuple[int, str] | None = None
        assistant_turn = 0
        for source_turn_index, turn in enumerate(conversations):
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("from", "")).lower()
            text = strip_image_tokens(turn.get("value", ""))
            if role in {"human", "user"}:
                pending_user = (source_turn_index, text)
                continue
            if role not in {"gpt", "assistant"} or pending_user is None:
                continue
            user_turn_index, user_text = pending_user
            pending_user = None
            answer = text
            if not user_text or not answer:
                continue
            prior = history[-(2 * max_context_turns) :]
            if prior:
                context_lines = [
                    f"{'User' if prior_role == 'user' else 'Assistant'}: {prior_text}"
                    for prior_role, prior_text in prior
                ]
                instruction = (
                    "Previous conversation:\n"
                    + "\n".join(context_lines)
                    + f"\n\nCurrent user request: {user_text}"
                )
            else:
                instruction = user_text
            source_example_id = f"{component}:{conversation_id}:turn_{assistant_turn:02d}"
            yield _candidate(
                source_dataset="llava_instruct_150k",
                source_example_id=source_example_id,
                category=category,
                instruction=instruction,
                answer=answer,
                image_path=repo_path,
                image_id=image_id,
                metadata={
                    "source_category": component,
                    "source_conversation_id": conversation_id,
                    "source_user_turn_index": user_turn_index,
                    "source_assistant_turn_index": source_turn_index,
                    "source_turn_id": assistant_turn,
                    "original_answer_distribution": None,
                    "is_binary": normalize_binary_answer(answer) is not None,
                },
            )
            history.extend([("user", user_text), ("assistant", answer)])
            assistant_turn += 1


def load_vqav2(
    questions_path: Path,
    annotations_path: Path,
    *,
    repo_root: Path,
    coco_image_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    questions_obj = json.loads(questions_path.read_text(encoding="utf-8"))
    annotations_obj = json.loads(annotations_path.read_text(encoding="utf-8"))
    question_by_id = {int(item["question_id"]): item for item in questions_obj.get("questions", [])}
    non_binary: list[dict[str, Any]] = []
    binary: list[dict[str, Any]] = []
    for annotation in annotations_obj.get("annotations", []):
        question_id = int(annotation.get("question_id", -1))
        question = question_by_id.get(question_id)
        if question is None:
            continue
        image_id = str(int(question["image_id"]))
        image_path = coco_image_root / f"{int(image_id):012d}.jpg"
        distribution = Counter(
            normalize_for_dedup(item.get("answer", ""))
            for item in annotation.get("answers", [])
            if normalize_for_dedup(item.get("answer", ""))
        )
        if not distribution:
            continue
        majority_answer, consensus_count = sorted(distribution.items(), key=lambda item: (-item[1], item[0]))[
            0
        ]
        original_target = clean_stored_text(annotation.get("multiple_choice_answer", majority_answer))
        binary_target = normalize_binary_answer(majority_answer)
        metadata = {
            "source_category": annotation.get("answer_type"),
            "question_type": annotation.get("question_type"),
            "original_answer_distribution": dict(sorted(distribution.items())),
            "consensus_count": consensus_count,
            "annotator_count": sum(distribution.values()),
            "multiple_choice_answer": original_target,
            "is_binary": binary_target is not None,
        }
        item = _candidate(
            source_dataset="vqav2",
            source_example_id=str(question_id),
            category=("natural_binary_vqa" if binary_target is not None else "general_open_ended_vqa"),
            instruction=question.get("question", ""),
            answer=binary_target or original_target,
            image_path=repository_path(repo_root, image_path),
            image_id=image_id,
            metadata=metadata,
        )
        (binary if binary_target is not None else non_binary).append(item)
    return non_binary, binary


def iter_coco_captions(
    annotations_path: Path,
    *,
    repo_root: Path,
    coco_image_root: Path,
    min_words: int,
    max_words: int,
) -> Iterator[dict[str, Any]]:
    obj = json.loads(annotations_path.read_text(encoding="utf-8"))
    filenames = {
        str(int(item["id"])): item.get("file_name", f"{int(item['id']):012d}.jpg")
        for item in obj.get("images", [])
    }
    captions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for annotation in obj.get("annotations", []):
        image_id = str(int(annotation["image_id"]))
        caption = clean_stored_text(annotation.get("caption", ""))
        word_count = len(caption.split())
        if min_words <= word_count <= max_words:
            captions[image_id].append(
                {
                    "annotation_id": annotation.get("id"),
                    "caption": caption,
                    "word_count": word_count,
                }
            )
    for image_id in sorted(captions, key=int):
        unique: dict[str, dict[str, Any]] = {}
        for item in captions[image_id]:
            unique.setdefault(normalize_for_dedup(item["caption"]), item)
        if not unique:
            continue
        best = sorted(
            unique.values(),
            key=lambda item: (-min(item["word_count"], 30), item["annotation_id"]),
        )[0]
        filename = Path(filenames.get(image_id, f"{int(image_id):012d}.jpg")).name
        yield _candidate(
            source_dataset="coco_captions",
            source_example_id=str(best["annotation_id"]),
            category="detailed_description",
            instruction="Describe the image.",
            answer=best["caption"],
            image_path=repository_path(repo_root, coco_image_root / filename),
            image_id=image_id,
            metadata={
                "source_category": "captions_train2017",
                "caption_annotation_id": best["annotation_id"],
                "reference_caption_count": len(unique),
                "original_answer_distribution": None,
                "is_binary": False,
            },
        )


def iter_chartqa(
    annotations_path: Path,
    *,
    repo_root: Path,
    image_root: Path,
    authored_type: str,
) -> Iterator[dict[str, Any]]:
    records = json.loads(annotations_path.read_text(encoding="utf-8"))
    for index, record in enumerate(records):
        filename = Path(str(record.get("imgname", ""))).name
        if not filename:
            continue
        yield _candidate(
            source_dataset="chartqa",
            source_example_id=f"{authored_type}:{index}",
            category="chart_qa",
            instruction=record.get("query", ""),
            answer=record.get("label", ""),
            image_path=repository_path(repo_root, image_root / filename),
            image_id=Path(filename).stem,
            metadata={
                "source_category": authored_type,
                "chart_filename": filename,
                "original_answer_distribution": None,
                "is_binary": normalize_binary_answer(record.get("label")) is not None,
            },
        )


def iter_scienceqa(
    problems_path: Path,
    *,
    repo_root: Path,
    extracted_train_root: Path,
) -> Iterator[dict[str, Any]]:
    problems = json.loads(problems_path.read_text(encoding="utf-8"))
    for problem_id, problem in problems.items():
        if problem.get("split") != "train" or not problem.get("image"):
            continue
        choices = problem.get("choices")
        answer_index = problem.get("answer")
        if (
            not isinstance(choices, list)
            or not isinstance(answer_index, int)
            or not 0 <= answer_index < len(choices)
        ):
            continue
        image_name = Path(str(problem["image"])).name
        source_image_path = extracted_train_root / str(problem_id) / image_name
        lines: list[str] = []
        hint = clean_stored_text(problem.get("hint", ""))
        if hint:
            lines.append(f"Context: {hint}")
        lines.append(clean_stored_text(problem.get("question", "")))
        lines.append(
            "Choices: "
            + "; ".join(
                f"{chr(65 + index)}. {clean_stored_text(choice)}" for index, choice in enumerate(choices)
            )
        )
        lines.append("Answer with the correct choice text.")
        yield _candidate(
            source_dataset="scienceqa",
            source_example_id=str(problem_id),
            category="visual_reasoning_stem",
            instruction="\n".join(lines),
            answer=clean_stored_text(choices[answer_index]),
            image_path=str(source_image_path),
            image_id=str(problem_id),
            metadata={
                "source_category": problem.get("subject"),
                "grade": problem.get("grade"),
                "topic": problem.get("topic"),
                "skill": problem.get("skill"),
                "choice_index": answer_index,
                "choice_label": chr(65 + answer_index),
                "has_reference_explanation": bool(problem.get("solution")),
                "reference_explanation_included": False,
                "original_answer_distribution": None,
                "is_binary": False,
            },
        )


def iter_dolly(snapshot_root: Path) -> Iterator[dict[str, Any]]:
    jsonl_files = sorted(snapshot_root.rglob("*.jsonl"))
    if jsonl_files:
        index = 0
        for path in jsonl_files:
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    yield _dolly_candidate(record, index)
                    index += 1
        return
    parquet_files = sorted(snapshot_root.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"no Dolly JSONL or Parquet file under {snapshot_root}")
    import pyarrow.parquet as pq

    index = 0
    for path in parquet_files:
        table = pq.read_table(path)
        for record in table.to_pylist():
            yield _dolly_candidate(record, index)
            index += 1


def _dolly_candidate(record: dict[str, Any], index: int) -> dict[str, Any]:
    instruction = clean_stored_text(record.get("instruction", ""))
    context = clean_stored_text(record.get("context", ""))
    if context:
        instruction = f"{instruction}\n\nContext:\n{context}"
    category = clean_stored_text(record.get("category", ""))
    return _candidate(
        source_dataset="databricks_dolly_15k",
        source_example_id=str(record.get("id", index)),
        category="text_only_instruction",
        instruction=instruction,
        answer=record.get("response", ""),
        image_path=None,
        image_id=None,
        metadata={
            "source_category": category,
            "original_dolly_category": category,
            "context_preserved": bool(context),
            "original_answer_distribution": None,
            "is_binary": False,
        },
    )
