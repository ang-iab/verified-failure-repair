"""COCO instance count index used to verify caption-derived count proposals."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict

from vfr.annotation_converters.normalize import canonicalize_object_name


@dataclass(frozen=True)
class CocoInstanceCountIndex:
    counts_by_image: Dict[str, Dict[str, int]]
    categories: Dict[str, str]


def load_coco_instance_count_index(path: Path, include_crowd: bool = False) -> CocoInstanceCountIndex:
    """Load COCO instances and count valid annotations by image/category."""
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    category_by_id = {
        item["id"]: canonicalize_object_name(item["name"])
        for item in data.get("categories", [])
        if "id" in item and item.get("name")
    }
    categories = {
        canonical: str(item["name"])
        for item in data.get("categories", [])
        if item.get("id") in category_by_id
        for canonical in [category_by_id[item["id"]]]
    }

    counts = {str(image["id"]): Counter() for image in data.get("images", []) if image.get("id") is not None}
    for annotation in data.get("annotations", []):
        image_id = annotation.get("image_id")
        category_id = annotation.get("category_id")
        if image_id is None or category_id not in category_by_id:
            continue
        if not include_crowd and annotation.get("iscrowd"):
            continue
        bbox = annotation.get("bbox")
        if not _valid_bbox(bbox):
            continue
        image_key = str(image_id)
        counts.setdefault(image_key, Counter())
        counts[image_key][category_by_id[category_id]] += 1

    return CocoInstanceCountIndex(
        counts_by_image={key: dict(value) for key, value in counts.items()},
        categories=categories,
    )


def _valid_bbox(value) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 4
        and all(isinstance(item, (int, float)) for item in value)
        and value[2] > 0
        and value[3] > 0
    )
