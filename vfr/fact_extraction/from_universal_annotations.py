"""Build atomic facts exclusively from universal image annotations."""

from __future__ import annotations

from collections import Counter
import re
from typing import Dict, Iterable, Iterator, List, Optional

from vfr.annotation_converters.normalize import (
    canonicalize_object_name,
    normalize_attribute,
    normalize_object_name,
)
from vfr.annotation_converters.schema import (
    UniversalAnnotation,
    UniversalObject,
    UniversalRelation,
)
from vfr.fact_extraction.schema import (
    ALLOWED_SPATIAL_RELATIONS,
    UniversalFact,
)
from vfr.fact_extraction.coco_caption_counts import (
    extract_consensus_counts_with_skips,
)
from vfr.source_datasets import is_coco_caption_source, is_gqa_source


GQA_OBJECT_CONFIDENCE = 0.7
GQA_COUNT_CONFIDENCE = 0.7
WEAK_CAPTION_OBJECT_CONFIDENCE = 0.5
NAME_HEURISTIC_ATTRIBUTE_CONFIDENCE = 0.6
CAPTION_REGEX_RELATION_CONFIDENCE = 0.6

SPATIAL_RELATION_ALIASES = {
    "to the left of": "left_of",
    "left of": "left_of",
    "left_of": "left_of",
    "to the right of": "right_of",
    "right of": "right_of",
    "right_of": "right_of",
    "above": "above",
    "below": "below",
    "on": "on",
    "on top of": "on",
    "under": "under",
    "beneath": "under",
    "near": "near",
    "next to": "near",
    "beside": "near",
    "inside": "inside",
    "in": "inside",
    "in front of": "in_front_of",
    "in_front_of": "in_front_of",
    "behind": "behind",
    "in back of": "behind",
    "overlapping": "overlapping",
}


def build_facts_for_annotation(
    annotation: UniversalAnnotation,
    include_caption_facts: bool = True,
    min_confidence: Optional[float] = None,
) -> List[UniversalFact]:
    annotation.validate()
    facts: List[UniversalFact] = []
    caption_count_skips_by_index: Dict[int, List[Dict]] = {}

    for index, obj in enumerate(annotation.objects):
        facts.append(_object_existence_fact(annotation, obj, index))
        for attribute_index, attribute in enumerate(obj.attributes):
            facts.append(_attribute_fact(annotation, obj, index, attribute, attribute_index))

    object_counts = Counter(canonicalize_object_name(obj.name) for obj in annotation.objects)
    for index, (name, count) in enumerate(object_counts.items()):
        facts.append(_count_fact(annotation, name, count, index))

    if is_coco_caption_source(annotation.source_dataset):
        count_evidence, count_skips = extract_consensus_counts_with_skips(annotation.captions)
        caption_count_skips_by_index = _count_skips_by_caption_index(count_skips)
        for index, evidence in enumerate(count_evidence):
            facts.append(_caption_count_fact(annotation, evidence, index))

    for index, relation in enumerate(annotation.relations):
        normalized_relation = normalize_spatial_relation(relation.relation)
        if normalized_relation is not None:
            facts.append(_spatial_relation_fact(annotation, relation, normalized_relation, index))

    if include_caption_facts:
        for index, caption in enumerate(annotation.captions):
            facts.append(
                _caption_fact(
                    annotation,
                    caption,
                    index,
                    count_extraction_skips=caption_count_skips_by_index.get(index, []),
                )
            )

    filtered = [fact for fact in facts if _passes_confidence(fact, min_confidence)]
    for fact in filtered:
        fact.validate()
    return filtered


def build_facts_from_records(
    records: Iterable[Dict],
    include_caption_facts: bool = True,
    min_confidence: Optional[float] = None,
) -> Iterator[UniversalFact]:
    for record in records:
        annotation = UniversalAnnotation.from_dict(record)
        for fact in build_facts_for_annotation(
            annotation,
            include_caption_facts=include_caption_facts,
            min_confidence=min_confidence,
        ):
            yield fact


def normalize_spatial_relation(relation: str) -> Optional[str]:
    normalized = " ".join(str(relation).strip().lower().split())
    canonical = SPATIAL_RELATION_ALIASES.get(normalized)
    if canonical in ALLOWED_SPATIAL_RELATIONS:
        return canonical
    return None


def _object_existence_fact(
    annotation: UniversalAnnotation, obj: UniversalObject, index: int
) -> UniversalFact:
    confidence = _object_confidence(annotation, obj)
    return _base_fact(
        annotation,
        fact_id=_fact_id(annotation, "object_existence", index),
        fact_type="object_existence",
        subject=_entity(obj.object_id, obj.name),
        answer="Yes",
        confidence=confidence,
        metadata={
            "object_source": obj.source,
            "canonical_name": canonicalize_object_name(obj.name),
            "original_name": normalize_object_name(obj.name),
            "source_object_metadata": obj.metadata,
        },
    )


def _attribute_fact(
    annotation: UniversalAnnotation,
    obj: UniversalObject,
    object_index: int,
    attribute: str,
    attribute_index: int,
) -> UniversalFact:
    heuristic = annotation.metadata.get("attribute_extraction") == ("leading_basic_color_only")
    confidence = NAME_HEURISTIC_ATTRIBUTE_CONFIDENCE if heuristic else obj.confidence
    metadata = {
        "object_source": obj.source,
        "canonical_name": canonicalize_object_name(obj.name),
        "original_name": normalize_object_name(obj.name),
        "source_object_metadata": obj.metadata,
    }
    if heuristic:
        metadata["attribute_source"] = "name_heuristic"
    return _base_fact(
        annotation,
        fact_id=_fact_id(annotation, "attribute", object_index, attribute_index),
        fact_type="attribute",
        subject=_entity(obj.object_id, obj.name),
        attribute=normalize_attribute(attribute),
        answer="Yes",
        confidence=confidence,
        metadata=metadata,
    )


def _count_fact(annotation: UniversalAnnotation, name: str, count: int, index: int) -> UniversalFact:
    confidence = (
        GQA_COUNT_CONFIDENCE
        if is_gqa_source(annotation.source_dataset)
        else _aggregate_object_confidence(annotation.objects, name)
    )
    return _base_fact(
        annotation,
        fact_id=_fact_id(annotation, "count", index),
        fact_type="count",
        subject={"name": name},
        count=count,
        answer=str(count),
        confidence=confidence,
        metadata={
            "count_source": "universal_object_name_frequency",
            "count_warning": "object lists may contain duplicates or descriptive names",
            "canonical_name": name,
        },
    )


def _caption_count_fact(annotation: UniversalAnnotation, evidence: Dict, index: int) -> UniversalFact:
    name = canonicalize_object_name(evidence["name"])
    count = int(evidence["count"])
    return _base_fact(
        annotation,
        fact_id=_fact_id(annotation, "caption_count", index),
        fact_type="count",
        subject={"name": name},
        count=count,
        answer=str(count),
        confidence=0.9,
        metadata={
            "count_source": "coco_human_captions",
            "count_reliability": "high_under_project_policy",
            "source_dataset": annotation.source_dataset,
            "canonical_name": name,
            "count_votes": evidence["votes"],
            "parsing": evidence["parsing"],
            "count_extraction": "conservative_exact_caption_consensus",
        },
    )


def _spatial_relation_fact(
    annotation: UniversalAnnotation,
    relation: UniversalRelation,
    normalized_relation: str,
    index: int,
) -> UniversalFact:
    relation_source = relation.metadata.get("relation_source", relation.source)
    confidence = relation.confidence
    if str(relation_source).endswith("caption_regex") and confidence is None:
        confidence = CAPTION_REGEX_RELATION_CONFIDENCE
    metadata = {
        "relation_source": relation_source,
        "original_relation": relation.relation,
        "image_width": annotation.width,
        "image_height": annotation.height,
        "mirror_or_reflection_present": _has_mirror_or_reflection(annotation),
        "source_relation_metadata": relation.metadata,
    }
    return _base_fact(
        annotation,
        fact_id=_fact_id(annotation, "spatial_relation", index),
        fact_type="spatial_relation",
        subject=_entity(relation.subject_id, relation.subject_name),
        object=_entity(relation.object_id, relation.object_name),
        relation=normalized_relation,
        answer="Yes",
        confidence=confidence,
        metadata=metadata,
    )


def _caption_fact(
    annotation: UniversalAnnotation,
    caption: str,
    index: int,
    count_extraction_skips: Optional[List[Dict]] = None,
) -> UniversalFact:
    metadata = {"caption": caption, "caption_index": index}
    if count_extraction_skips:
        metadata["count_extraction_skips"] = count_extraction_skips
    return _base_fact(
        annotation,
        fact_id=_fact_id(annotation, "caption", index),
        fact_type="caption",
        confidence=None,
        metadata=metadata,
    )


def _base_fact(
    annotation: UniversalAnnotation,
    fact_id: str,
    fact_type: str,
    subject: Optional[Dict] = None,
    object: Optional[Dict] = None,
    relation: Optional[str] = None,
    attribute: Optional[str] = None,
    count: Optional[int] = None,
    question: Optional[str] = None,
    answer: Optional[str] = None,
    confidence: Optional[float] = None,
    metadata: Optional[Dict] = None,
) -> UniversalFact:
    return UniversalFact(
        fact_id=fact_id,
        image_id=annotation.image_id,
        image_path=annotation.image_path,
        source_dataset=annotation.source_dataset,
        fact_type=fact_type,
        subject=subject,
        object=object,
        relation=relation,
        attribute=attribute,
        count=count,
        question=question,
        answer=answer,
        confidence=confidence,
        metadata=metadata or {},
    )


def _entity(object_id: Optional[str], name: str) -> Dict:
    normalized = normalize_object_name(name)
    entity = {
        "name": normalized,
        "canonical_name": canonicalize_object_name(normalized),
    }
    if object_id is not None:
        entity["object_id"] = object_id
    return entity


def _object_confidence(annotation: UniversalAnnotation, obj: UniversalObject) -> Optional[float]:
    if obj.confidence is not None:
        return obj.confidence
    if is_gqa_source(annotation.source_dataset):
        return GQA_OBJECT_CONFIDENCE
    if "caption" in obj.source:
        return WEAK_CAPTION_OBJECT_CONFIDENCE
    return None


def _aggregate_object_confidence(objects: List[UniversalObject], normalized_name: str) -> Optional[float]:
    confidences = [
        obj.confidence
        for obj in objects
        if canonicalize_object_name(obj.name) == normalized_name and obj.confidence is not None
    ]
    return min(confidences) if confidences else None


def _fact_id(annotation: UniversalAnnotation, fact_type: str, *indices: int) -> str:
    suffix = "_".join(f"{index:04d}" for index in indices)
    dataset = _safe_id(annotation.source_dataset)
    image_id = _safe_id(annotation.image_id)
    return f"{dataset}_{image_id}_{fact_type}_{suffix}"


def _safe_id(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value)).strip("_")


def _passes_confidence(fact: UniversalFact, min_confidence: Optional[float]) -> bool:
    if min_confidence is None or fact.confidence is None:
        return True
    return fact.confidence >= min_confidence


def _has_mirror_or_reflection(annotation: UniversalAnnotation) -> bool:
    terms = " ".join(
        annotation.captions
        + [obj.name for obj in annotation.objects]
        + [str(obj.metadata.get("original_name", "")) for obj in annotation.objects]
    ).lower()
    return bool(re.search(r"\b(?:mirror|reflection|reflected|reflecting)\b", terms))


def _count_skips_by_caption_index(skips: List[Dict]) -> Dict[int, List[Dict]]:
    by_index: Dict[int, List[Dict]] = {}
    for skip in skips:
        index = skip.get("metadata", {}).get("caption_index")
        if isinstance(index, int):
            by_index.setdefault(index, []).append(skip)
        for vote in skip.get("metadata", {}).get("caption_votes", []):
            vote_index = vote.get("caption_index")
            if isinstance(vote_index, int):
                by_index.setdefault(vote_index, []).append(skip)
    return by_index
