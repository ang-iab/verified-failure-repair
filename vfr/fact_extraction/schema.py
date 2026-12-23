"""Schema and validation for dataset-independent atomic visual facts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


ALLOWED_FACT_TYPES = {
    "object_existence",
    "attribute",
    "weak_attribute",
    "spatial_relation",
    "count",
    "caption",
}

ALLOWED_SPATIAL_RELATIONS = {
    "left_of",
    "right_of",
    "above",
    "below",
    "on",
    "under",
    "near",
    "inside",
    "in_front_of",
    "behind",
    "overlapping",
}

REQUIRED_FACT_FIELDS = {
    "fact_id",
    "image_id",
    "image_path",
    "source_dataset",
    "fact_type",
    "subject",
    "object",
    "relation",
    "attribute",
    "count",
    "question",
    "answer",
    "confidence",
    "metadata",
}


@dataclass
class UniversalFact:
    fact_id: str
    image_id: str
    image_path: Optional[str]
    source_dataset: str
    fact_type: str
    subject: Optional[Dict[str, Any]]
    object: Optional[Dict[str, Any]]
    relation: Optional[str]
    attribute: Optional[str]
    count: Optional[int]
    question: Optional[str]
    answer: Optional[str]
    confidence: Optional[float]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, item: Dict[str, Any]) -> "UniversalFact":
        if not isinstance(item, dict):
            raise ValueError("fact must be a dict")
        missing = sorted(REQUIRED_FACT_FIELDS - set(item))
        if missing:
            raise ValueError(f"fact missing required fields: {missing}")
        return cls(**item)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "image_id": self.image_id,
            "image_path": self.image_path,
            "source_dataset": self.source_dataset,
            "fact_type": self.fact_type,
            "subject": self.subject,
            "object": self.object,
            "relation": self.relation,
            "attribute": self.attribute,
            "count": self.count,
            "question": self.question,
            "answer": self.answer,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }

    def validate(self) -> None:
        _require_non_empty_string(self.fact_id, "fact_id")
        _require_non_empty_string(self.image_id, "image_id")
        _require_optional_string(self.image_path, "image_path")
        _require_non_empty_string(self.source_dataset, "source_dataset")
        if self.fact_type not in ALLOWED_FACT_TYPES:
            raise ValueError(f"fact_type must be one of {sorted(ALLOWED_FACT_TYPES)}")
        _validate_entity(self.subject, "subject")
        _validate_entity(self.object, "object")
        _require_optional_string(self.relation, "relation")
        _require_optional_string(self.attribute, "attribute")
        _require_optional_string(self.question, "question")
        _require_optional_string(self.answer, "answer")
        _require_confidence(self.confidence)
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dict")

        if self.fact_type == "object_existence":
            _require_entity(self.subject, "object_existence subject")
        elif self.fact_type == "count":
            _require_entity(self.subject, "count subject")
            if isinstance(self.count, bool) or not isinstance(self.count, int):
                raise ValueError("count facts must have an integer count")
            if self.count < 0:
                raise ValueError("count facts must have a non-negative count")
        elif self.fact_type in {"attribute", "weak_attribute"}:
            _require_entity(self.subject, f"{self.fact_type} subject")
            _require_non_empty_string(self.attribute, "attribute")
        elif self.fact_type == "spatial_relation":
            _require_entity(self.subject, "spatial_relation subject")
            _require_entity(self.object, "spatial_relation object")
            if self.relation not in ALLOWED_SPATIAL_RELATIONS:
                raise ValueError("spatial_relation facts require a normalized allowed relation")
        elif self.fact_type == "caption":
            caption = self.metadata.get("caption")
            _require_non_empty_string(caption, "metadata.caption")


def _validate_entity(value: Any, field_name: str) -> None:
    if value is None:
        return
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a dict or null")
    _require_non_empty_string(value.get("name"), f"{field_name}.name")
    object_id = value.get("object_id")
    if object_id is not None:
        _require_non_empty_string(object_id, f"{field_name}.object_id")


def _require_entity(value: Any, field_name: str) -> None:
    if value is None:
        raise ValueError(f"{field_name} is required")
    _validate_entity(value, field_name)


def _require_non_empty_string(value: Any, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _require_optional_string(value: Any, field_name: str) -> None:
    if value is not None:
        _require_non_empty_string(value, field_name)


def _require_confidence(value: Any) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("confidence must be a number or null")
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
