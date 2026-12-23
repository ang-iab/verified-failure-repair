"""Convert clean COCO caption records into universal annotations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from vfr.annotation_converters.schema import UniversalAnnotation
from vfr.source_datasets import (
    COCO_CAPTION_SOURCES,
    COCO_VAL2017_CAPTIONS,
    require_source_family,
)


SOURCE_DATASET = COCO_VAL2017_CAPTIONS


def convert_coco_record(
    record: Dict[str, Any],
    image_root: Optional[Path] = None,
    source_dataset: str = SOURCE_DATASET,
) -> UniversalAnnotation:
    require_source_family(source_dataset, COCO_CAPTION_SOURCES, "COCO caption")
    image_id = str(record["image_id"])
    image_name = str(record["image_name"])
    raw_captions = record.get("captions", [])
    if not isinstance(raw_captions, list):
        raise ValueError(f"COCO image {image_id}: captions must be a list")
    captions = _clean_unique_strings(raw_captions)

    annotation = UniversalAnnotation(
        image_id=image_id,
        image_path=str(image_root / image_name) if image_root is not None else None,
        width=None,
        height=None,
        source_dataset=source_dataset,
        captions=captions,
        objects=[],
        relations=[],
        qa_pairs=[],
        metadata={
            "image_name": image_name,
            "raw_captions": raw_captions,
            "object_extraction": "not_performed_caption_only",
            "relation_extraction": "not_performed_caption_only",
        },
    )
    annotation.validate()
    return annotation


def convert_coco_records(
    records: List[Dict[str, Any]],
    image_root: Optional[Path] = None,
    limit: Optional[int] = None,
    source_dataset: str = SOURCE_DATASET,
) -> List[UniversalAnnotation]:
    require_source_family(source_dataset, COCO_CAPTION_SOURCES, "COCO caption")
    selected = records if limit is None else records[:limit]
    return [convert_coco_record(record, image_root, source_dataset) for record in selected]


def _clean_unique_strings(values: List[Any]) -> List[str]:
    result = []
    seen = set()
    for value in values:
        text = " ".join(str(value).strip().split())
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result
