"""Dataclasses and validation for dataset-independent image annotations."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional


REQUIRED_ANNOTATION_FIELDS = {
    "image_id",
    "image_path",
    "width",
    "height",
    "source_dataset",
    "captions",
    "objects",
    "relations",
    "qa_pairs",
    "metadata",
}

REQUIRED_OBJECT_FIELDS = {
    "object_id",
    "name",
    "bbox",
    "attributes",
    "source",
    "confidence",
    "metadata",
}

REQUIRED_RELATION_FIELDS = {
    "subject_id",
    "object_id",
    "subject_name",
    "object_name",
    "relation",
    "source",
    "confidence",
    "metadata",
}

REQUIRED_QA_FIELDS = {
    "question_id",
    "question",
    "answer",
    "source",
    "metadata",
}


@dataclass
class UniversalObject:
    object_id: str
    name: str
    bbox: Optional[List[float]]
    attributes: List[str]
    source: str
    confidence: Optional[float]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, item: Dict[str, Any]) -> "UniversalObject":
        _require_fields(item, REQUIRED_OBJECT_FIELDS, "object")
        return cls(**item)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_id": self.object_id,
            "name": self.name,
            "bbox": self.bbox,
            "attributes": self.attributes,
            "source": self.source,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }

    def validate(self) -> None:
        _require_non_empty_string(self.object_id, "object.object_id")
        _require_non_empty_string(self.name, "object.name")
        _require_optional_bbox(self.bbox, "object.bbox")
        _require_string_list(self.attributes, "object.attributes")
        _require_non_empty_string(self.source, "object.source")
        _require_confidence(self.confidence, "object.confidence")
        _require_dict(self.metadata, "object.metadata")


@dataclass
class UniversalRelation:
    subject_id: Optional[str]
    object_id: Optional[str]
    subject_name: str
    object_name: str
    relation: str
    source: str
    confidence: Optional[float]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, item: Dict[str, Any]) -> "UniversalRelation":
        _require_fields(item, REQUIRED_RELATION_FIELDS, "relation")
        return cls(**item)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "object_id": self.object_id,
            "subject_name": self.subject_name,
            "object_name": self.object_name,
            "relation": self.relation,
            "source": self.source,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }

    def validate(self) -> None:
        _require_optional_string(self.subject_id, "relation.subject_id")
        _require_optional_string(self.object_id, "relation.object_id")
        _require_non_empty_string(self.subject_name, "relation.subject_name")
        _require_non_empty_string(self.object_name, "relation.object_name")
        _require_non_empty_string(self.relation, "relation.relation")
        _require_non_empty_string(self.source, "relation.source")
        _require_confidence(self.confidence, "relation.confidence")
        _require_dict(self.metadata, "relation.metadata")


@dataclass
class UniversalQA:
    question_id: str
    question: str
    answer: str
    source: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, item: Dict[str, Any]) -> "UniversalQA":
        _require_fields(item, REQUIRED_QA_FIELDS, "qa_pair")
        return cls(**item)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question": self.question,
            "answer": self.answer,
            "source": self.source,
            "metadata": self.metadata,
        }

    def validate(self) -> None:
        _require_non_empty_string(self.question_id, "qa_pair.question_id")
        _require_non_empty_string(self.question, "qa_pair.question")
        _require_non_empty_string(self.answer, "qa_pair.answer")
        _require_non_empty_string(self.source, "qa_pair.source")
        _require_dict(self.metadata, "qa_pair.metadata")


@dataclass
class UniversalAnnotation:
    image_id: str
    image_path: Optional[str]
    width: Optional[int]
    height: Optional[int]
    source_dataset: str
    captions: List[str]
    objects: List[UniversalObject]
    relations: List[UniversalRelation]
    qa_pairs: List[UniversalQA]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, item: Dict[str, Any]) -> "UniversalAnnotation":
        _require_fields(item, REQUIRED_ANNOTATION_FIELDS, "annotation")
        for field_name in ["objects", "relations", "qa_pairs"]:
            if not isinstance(item[field_name], list):
                raise ValueError(f"annotation.{field_name} must be a list")
        data = dict(item)
        data["objects"] = [UniversalObject.from_dict(obj) for obj in item["objects"]]
        data["relations"] = [UniversalRelation.from_dict(relation) for relation in item["relations"]]
        data["qa_pairs"] = [UniversalQA.from_dict(qa) for qa in item["qa_pairs"]]
        return cls(**data)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_id": self.image_id,
            "image_path": self.image_path,
            "width": self.width,
            "height": self.height,
            "source_dataset": self.source_dataset,
            "captions": self.captions,
            "objects": [obj.to_dict() for obj in self.objects],
            "relations": [relation.to_dict() for relation in self.relations],
            "qa_pairs": [qa.to_dict() for qa in self.qa_pairs],
            "metadata": self.metadata,
        }

    def validate(self) -> None:
        _require_non_empty_string(self.image_id, "image_id")
        _require_optional_string(self.image_path, "image_path")
        _require_optional_nonnegative_int(self.width, "width")
        _require_optional_nonnegative_int(self.height, "height")
        _require_non_empty_string(self.source_dataset, "source_dataset")
        _require_string_list(self.captions, "captions")
        _require_dict(self.metadata, "metadata")

        object_ids = set()
        for index, obj in enumerate(self.objects):
            try:
                obj.validate()
            except ValueError as exc:
                raise ValueError(f"objects[{index}]: {exc}") from exc
            if obj.object_id in object_ids:
                raise ValueError(f"duplicate object_id: {obj.object_id}")
            object_ids.add(obj.object_id)

        for index, relation in enumerate(self.relations):
            try:
                relation.validate()
            except ValueError as exc:
                raise ValueError(f"relations[{index}]: {exc}") from exc
            for field_name, object_id in [
                ("subject_id", relation.subject_id),
                ("object_id", relation.object_id),
            ]:
                if object_id is not None and object_id not in object_ids:
                    raise ValueError(
                        f"relations[{index}].{field_name} references unknown object {object_id!r}"
                    )

        question_ids = set()
        for index, qa in enumerate(self.qa_pairs):
            try:
                qa.validate()
            except ValueError as exc:
                raise ValueError(f"qa_pairs[{index}]: {exc}") from exc
            if qa.question_id in question_ids:
                raise ValueError(f"duplicate question_id: {qa.question_id}")
            question_ids.add(qa.question_id)


def _require_fields(item: Dict[str, Any], fields: set, context: str) -> None:
    if not isinstance(item, dict):
        raise ValueError(f"{context} must be a dict")
    missing = sorted(fields - set(item))
    if missing:
        raise ValueError(f"{context} missing required fields: {missing}")


def _require_non_empty_string(value: Any, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _require_optional_string(value: Any, field_name: str) -> None:
    if value is not None:
        _require_non_empty_string(value, field_name)


def _require_string_list(value: Any, field_name: str) -> None:
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list[str]")
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field_name}[{index}] must be a non-empty string")


def _require_optional_nonnegative_int(value: Any, field_name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative int or null")


def _require_confidence(value: Any, field_name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number or null")
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{field_name} must be between 0 and 1")


def _require_optional_bbox(value: Any, field_name: str) -> None:
    if value is None:
        return
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{field_name} must be [x, y, width, height] or null")
    for index, coordinate in enumerate(value):
        if isinstance(coordinate, bool) or not isinstance(coordinate, (int, float)):
            raise ValueError(f"{field_name}[{index}] must be a number")
        if not math.isfinite(float(coordinate)):
            raise ValueError(f"{field_name}[{index}] must be finite")
    if float(value[2]) <= 0 or float(value[3]) <= 0:
        raise ValueError(f"{field_name} width and height must be positive")


def _require_dict(value: Any, field_name: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a dict")
