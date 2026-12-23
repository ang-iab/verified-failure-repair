"""Canonical dataset source identifiers and family-level policy helpers."""

from __future__ import annotations

from typing import Collection


GQA_VAL = "gqa_val"
GQA_TRAIN_BALANCED = "gqa_train_balanced"

COCO_VAL2017 = "coco_val2017"
COCO_TRAIN2017 = "coco_train2017"

COCO_VAL2017_CAPTIONS = "coco_val2017_captions"
COCO_TRAIN2017_CAPTIONS = "coco_train2017_captions"

COCO_VAL2017_INSTANCES_FILENAME = "instances_val2017.json"
COCO_TRAIN2017_INSTANCES_FILENAME = "instances_train2017.json"

GQA_SOURCES = frozenset({GQA_VAL, GQA_TRAIN_BALANCED})
COCO_INSTANCE_SOURCES = frozenset({COCO_VAL2017, COCO_TRAIN2017})
COCO_CAPTION_SOURCES = frozenset({COCO_VAL2017_CAPTIONS, COCO_TRAIN2017_CAPTIONS})

_CAPTION_TO_INSTANCE_SOURCE = {
    COCO_VAL2017_CAPTIONS: COCO_VAL2017,
    COCO_TRAIN2017_CAPTIONS: COCO_TRAIN2017,
}
_INSTANCE_FILENAMES = {
    COCO_VAL2017: COCO_VAL2017_INSTANCES_FILENAME,
    COCO_TRAIN2017: COCO_TRAIN2017_INSTANCES_FILENAME,
}


def is_gqa_source(source_dataset: str) -> bool:
    return source_dataset in GQA_SOURCES


def is_coco_instance_source(source_dataset: str) -> bool:
    return source_dataset in COCO_INSTANCE_SOURCES


def is_coco_caption_source(source_dataset: str) -> bool:
    return source_dataset in COCO_CAPTION_SOURCES


def require_source_family(
    source_dataset: str,
    allowed_sources: Collection[str],
    family_name: str,
) -> str:
    if source_dataset not in allowed_sources:
        allowed = ", ".join(sorted(allowed_sources))
        raise ValueError(f"{family_name} source_dataset must be one of: {allowed}; got {source_dataset!r}")
    return source_dataset


def expected_coco_instance_source(caption_source_dataset: str) -> str:
    require_source_family(caption_source_dataset, COCO_CAPTION_SOURCES, "COCO caption")
    return _CAPTION_TO_INSTANCE_SOURCE[caption_source_dataset]


def expected_coco_instance_filename(caption_source_dataset: str) -> str:
    instance_source = expected_coco_instance_source(caption_source_dataset)
    return _INSTANCE_FILENAMES[instance_source]
