"""Build COCO facts from universal annotations, not raw COCO fields."""

from __future__ import annotations

from collections import Counter
import re
from typing import Dict, Iterable, Iterator, List, Optional

from vfr.annotation_converters.normalize import (
    canonicalize_object_name,
    normalize_attribute,
    normalize_object_name,
    normalize_relation,
)
from vfr.annotation_converters.schema import UniversalAnnotation
from vfr.fact_extraction.schema import UniversalFact
from vfr.source_datasets import is_coco_instance_source


def build_coco_facts_for_annotation(
    annotation: UniversalAnnotation,
    include_raw_caption_facts: bool = True,
    include_weak_attribute_facts: bool = False,
    min_confidence: Optional[float] = None,
) -> List[UniversalFact]:
    """Build strong instance facts plus explicitly weak derived facts."""
    annotation.validate()
    if not is_coco_instance_source(annotation.source_dataset):
        raise ValueError("COCO fact builder requires a COCO instance source_dataset")

    facts: List[UniversalFact] = []
    for index, obj in enumerate(annotation.objects):
        facts.append(
            _fact(
                annotation,
                f"object_existence_{index:04d}",
                "object_existence",
                subject=_entity(obj.object_id, obj.name),
                answer="Yes",
                confidence=1.0,
                metadata={
                    "object_source": obj.source,
                    "source_object_metadata": obj.metadata,
                },
            )
        )

    counts = Counter(canonicalize_object_name(obj.name) for obj in annotation.objects)
    for index, (name, count) in enumerate(counts.items()):
        facts.append(
            _fact(
                annotation,
                f"count_{index:04d}",
                "count",
                subject={"name": name},
                count=count,
                answer=str(count),
                confidence=1.0,
                metadata={"count_source": "coco_instance_annotations"},
            )
        )

    for index, relation in enumerate(annotation.relations):
        facts.append(
            _fact(
                annotation,
                f"spatial_relation_{index:04d}",
                "spatial_relation",
                subject=_entity(relation.subject_id, relation.subject_name),
                object=_entity(relation.object_id, relation.object_name),
                relation=normalize_relation(relation.relation),
                answer="Yes",
                confidence=relation.confidence,
                metadata={
                    "relation_source": relation.metadata.get("relation_source", relation.source),
                    "confidence_note": "weak_bbox_derived",
                    "image_width": annotation.width,
                    "image_height": annotation.height,
                    "mirror_or_reflection_present": _has_mirror_or_reflection(annotation),
                    "source_relation_metadata": relation.metadata,
                },
            )
        )

    if include_raw_caption_facts:
        for index, caption in enumerate(annotation.captions):
            facts.append(
                _fact(
                    annotation,
                    f"caption_{index:04d}",
                    "caption",
                    confidence=None,
                    metadata={"caption": caption, "caption_index": index},
                )
            )

    if include_weak_attribute_facts:
        for index, hint in enumerate(annotation.metadata.get("weak_attribute_hints", [])):
            facts.append(
                _fact(
                    annotation,
                    f"weak_attribute_{index:04d}",
                    "weak_attribute",
                    subject={"name": normalize_object_name(hint["subject_name"])},
                    attribute=normalize_attribute(hint["attribute"]),
                    answer="Yes",
                    confidence=float(hint.get("confidence", 0.5)),
                    metadata={
                        "attribute_source": "caption_color_heuristic",
                        "caption": hint.get("caption"),
                        "weak": True,
                    },
                )
            )

    filtered = [fact for fact in facts if _passes_confidence(fact, min_confidence)]
    for fact in filtered:
        fact.validate()
    return filtered


def build_coco_facts_from_records(
    records: Iterable[Dict],
    include_raw_caption_facts: bool = True,
    include_weak_attribute_facts: bool = False,
    min_confidence: Optional[float] = None,
) -> Iterator[UniversalFact]:
    for record in records:
        annotation = UniversalAnnotation.from_dict(record)
        yield from build_coco_facts_for_annotation(
            annotation,
            include_raw_caption_facts=include_raw_caption_facts,
            include_weak_attribute_facts=include_weak_attribute_facts,
            min_confidence=min_confidence,
        )


def _fact(
    annotation: UniversalAnnotation,
    suffix: str,
    fact_type: str,
    subject=None,
    object=None,
    relation=None,
    attribute=None,
    count=None,
    question=None,
    answer=None,
    confidence=None,
    metadata=None,
) -> UniversalFact:
    image_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", annotation.image_id)
    source_dataset = re.sub(r"[^a-zA-Z0-9_-]+", "_", annotation.source_dataset)
    return UniversalFact(
        fact_id=f"{source_dataset}_{image_id}_{suffix}",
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


def _entity(object_id: Optional[str], name: str) -> Dict[str, str]:
    normalized = normalize_object_name(name)
    entity = {
        "name": normalized,
        "canonical_name": canonicalize_object_name(normalized),
    }
    if object_id is not None:
        entity["object_id"] = object_id
    return entity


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
