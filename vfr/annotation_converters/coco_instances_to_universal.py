"""Convert COCO instances plus captions into universal image annotations."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from vfr.annotation_converters.normalize import (
    normalize_attribute,
    normalize_object_name,
    normalize_relation,
)
from vfr.annotation_converters.schema import (
    UniversalAnnotation,
    UniversalObject,
    UniversalRelation,
)
from vfr.source_datasets import (
    COCO_INSTANCE_SOURCES,
    COCO_VAL2017,
    require_source_family,
)


SOURCE_DATASET = COCO_VAL2017
ALLOWED_COLORS = {
    "red",
    "blue",
    "green",
    "yellow",
    "black",
    "white",
    "brown",
    "gray",
    "orange",
    "purple",
}


@dataclass(frozen=True)
class BBoxRelationThresholds:
    horizontal_center_fraction: float = 0.30
    vertical_center_fraction: float = 0.20
    near_distance_fraction: float = 0.12
    overlap_iou: float = 0.20

    def to_dict(self) -> Dict[str, float]:
        return {
            "horizontal_center_fraction": self.horizontal_center_fraction,
            "vertical_center_fraction": self.vertical_center_fraction,
            "near_distance_fraction": self.near_distance_fraction,
            "overlap_iou": self.overlap_iou,
        }

    def validate(self) -> None:
        for name, value in self.to_dict().items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")


def convert_coco_instances_and_captions(
    instances: Dict[str, Any],
    caption_rows: List[Dict[str, Any]],
    image_root: Optional[Path] = None,
    limit: Optional[int] = None,
    include_crowd: bool = False,
    derive_bbox_relations: bool = True,
    max_relations_per_image: Optional[int] = 50,
    relation_confidence_threshold: float = 0.0,
    extract_weak_attributes: bool = False,
    thresholds: Optional[BBoxRelationThresholds] = None,
    source_dataset: str = SOURCE_DATASET,
) -> Tuple[List[UniversalAnnotation], Dict[str, int]]:
    """Convert loaded COCO structures and return annotations plus skip statistics."""
    require_source_family(source_dataset, COCO_INSTANCE_SOURCES, "COCO instance")
    relation_thresholds = thresholds or BBoxRelationThresholds()
    relation_thresholds.validate()
    if max_relations_per_image is not None and max_relations_per_image < 0:
        raise ValueError("max_relations_per_image must be non-negative")
    if not 0.0 <= relation_confidence_threshold <= 1.0:
        raise ValueError("relation_confidence_threshold must be between 0 and 1")

    images = instances.get("images")
    categories = instances.get("categories")
    raw_annotations = instances.get("annotations")
    if not isinstance(images, list) or not isinstance(categories, list):
        raise ValueError("COCO instances file must contain images and categories lists")
    if not isinstance(raw_annotations, list):
        raise ValueError("COCO instances file must contain an annotations list")
    if not isinstance(caption_rows, list):
        raise ValueError("clean COCO captions must be a list")

    category_names = {
        int(category["id"]): normalize_object_name(category["name"])
        for category in categories
        if "id" in category and str(category.get("name", "")).strip()
    }
    captions_by_image = _captions_by_image(caption_rows)
    valid_image_ids = {int(image["id"]) for image in images if isinstance(image, dict) and "id" in image}
    annotations_by_image: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    invalid_by_image: Dict[int, int] = defaultdict(int)
    global_invalid = 0

    for raw in raw_annotations:
        if not isinstance(raw, dict):
            global_invalid += 1
            continue
        image_id = _optional_int(raw.get("image_id"))
        category_id = _optional_int(raw.get("category_id"))
        if image_id is None or category_id is None:
            global_invalid += 1
            continue
        if image_id not in valid_image_ids or category_id not in category_names:
            invalid_by_image[image_id] += 1
            continue
        bbox = _valid_bbox(raw.get("bbox"))
        if bbox is None:
            invalid_by_image[image_id] += 1
            continue
        item = dict(raw)
        item["bbox"] = bbox
        annotations_by_image[image_id].append(item)

    selected_images = sorted(images, key=lambda item: int(item["id"]))
    if limit is not None:
        selected_images = selected_images[:limit]

    output: List[UniversalAnnotation] = []
    stats = {
        "images": 0,
        "objects": 0,
        "relations": 0,
        "crowd_annotations_skipped": 0,
        "invalid_annotations_skipped": global_invalid,
    }
    for image in selected_images:
        image_id = int(image["id"])
        width = int(image["width"])
        height = int(image["height"])
        objects: List[UniversalObject] = []
        crowd_skipped = 0

        for raw in sorted(annotations_by_image.get(image_id, []), key=lambda item: int(item["id"])):
            iscrowd = int(raw.get("iscrowd", 0))
            if iscrowd and not include_crowd:
                crowd_skipped += 1
                continue
            annotation_id = int(raw["id"])
            category_id = int(raw["category_id"])
            bbox = list(raw["bbox"])
            obj = UniversalObject(
                object_id=f"coco_{image_id}_ann_{annotation_id}",
                name=category_names[category_id],
                bbox=bbox,
                attributes=[],
                source="coco_instances",
                confidence=1.0,
                metadata={
                    "annotation_id": annotation_id,
                    "category_id": category_id,
                    "area": raw.get("area"),
                    "iscrowd": iscrowd,
                    "bbox": bbox,
                    "original_bbox": bbox,
                },
            )
            obj.validate()
            objects.append(obj)

        captions = captions_by_image.get(image_id, [])
        relations = (
            derive_relations_from_bboxes(
                objects,
                width,
                height,
                thresholds=relation_thresholds,
                max_relations=max_relations_per_image,
                min_confidence=relation_confidence_threshold,
            )
            if derive_bbox_relations
            else []
        )
        weak_attributes = (
            extract_weak_color_attributes(captions, (obj.name for obj in objects))
            if extract_weak_attributes
            else []
        )
        file_name = str(image.get("file_name", "")).strip()
        annotation = UniversalAnnotation(
            image_id=str(image_id),
            image_path=str(image_root / file_name) if image_root is not None else None,
            width=width,
            height=height,
            source_dataset=source_dataset,
            captions=captions,
            objects=objects,
            relations=relations,
            qa_pairs=[],
            metadata={
                "file_name": file_name,
                "object_source": "coco_instances",
                "bbox_relation_extraction": ("enabled" if derive_bbox_relations else "disabled"),
                "bbox_relation_thresholds": relation_thresholds.to_dict(),
                "max_relations_per_image": max_relations_per_image,
                "relation_confidence_threshold": relation_confidence_threshold,
                "weak_attribute_extraction": (
                    "caption_color_heuristic" if extract_weak_attributes else "disabled"
                ),
                "weak_attribute_hints": weak_attributes,
                "crowd_annotations_skipped": crowd_skipped,
                "invalid_annotations_skipped": invalid_by_image.get(image_id, 0),
            },
        )
        annotation.validate()
        output.append(annotation)
        stats["images"] += 1
        stats["objects"] += len(objects)
        stats["relations"] += len(relations)
        stats["crowd_annotations_skipped"] += crowd_skipped
        stats["invalid_annotations_skipped"] += invalid_by_image.get(image_id, 0)

    return output, stats


def derive_relations_from_bboxes(
    objects: List[UniversalObject],
    image_width: int,
    image_height: int,
    thresholds: Optional[BBoxRelationThresholds] = None,
    max_relations: Optional[int] = 50,
    min_confidence: float = 0.0,
) -> List[UniversalRelation]:
    """Derive weak geometric relations and cap the strongest candidates."""
    settings = thresholds or BBoxRelationThresholds()
    settings.validate()
    if image_width <= 0 or image_height <= 0 or (max_relations is not None and max_relations <= 0):
        return []
    diagonal = math.hypot(image_width, image_height)
    candidates = []

    for first_index, first in enumerate(objects):
        if first.bbox is None:
            continue
        for second in objects[first_index + 1 :]:
            if second.bbox is None:
                continue
            first_center = _bbox_center(first.bbox)
            second_center = _bbox_center(second.bbox)
            dx = (second_center[0] - first_center[0]) / image_width
            dy = (second_center[1] - first_center[1]) / image_height

            if abs(dx) >= settings.horizontal_center_fraction:
                if dx > 0:
                    candidates.extend(
                        _directional_pair(first, second, "left_of", "right_of", 0.7, abs(dx), settings)
                    )
                else:
                    candidates.extend(
                        _directional_pair(first, second, "right_of", "left_of", 0.7, abs(dx), settings)
                    )
            if abs(dy) >= settings.vertical_center_fraction:
                if dy > 0:
                    candidates.extend(
                        _directional_pair(first, second, "above", "below", 0.7, abs(dy), settings)
                    )
                else:
                    candidates.extend(
                        _directional_pair(first, second, "below", "above", 0.7, abs(dy), settings)
                    )

            distance_fraction = math.dist(first_center, second_center) / diagonal
            if distance_fraction <= settings.near_distance_fraction:
                candidates.append(
                    _relation_candidate(
                        first,
                        second,
                        "near",
                        0.6,
                        settings.near_distance_fraction - distance_fraction,
                        settings,
                    )
                )
            iou = _bbox_iou(first.bbox, second.bbox)
            if iou >= settings.overlap_iou:
                candidates.append(_relation_candidate(first, second, "overlapping", 0.6, iou, settings))

    candidates = [item for item in candidates if item[0] >= min_confidence]
    candidates.sort(
        key=lambda item: (
            -item[0],
            -item[1],
            item[2].subject_id or "",
            item[2].object_id or "",
            item[2].relation,
        )
    )
    selected = candidates if max_relations is None else candidates[:max_relations]
    return [relation for _, _, relation in selected]


def extract_weak_color_attributes(
    captions: Iterable[str], category_names: Iterable[str]
) -> List[Dict[str, Any]]:
    """Extract only direct color + COCO category phrases from captions."""
    hints = []
    seen = set()
    categories = sorted(
        {normalize_object_name(name) for name in category_names if str(name).strip()},
        key=len,
        reverse=True,
    )
    for caption in captions:
        normalized_caption = normalize_object_name(caption)
        for category in categories:
            forms = {category, _simple_plural(category)}
            for color in sorted(ALLOWED_COLORS):
                for form in forms:
                    if re.search(rf"\b{re.escape(color)}\s+{re.escape(form)}\b", normalized_caption):
                        key = (category, color, caption)
                        if key in seen:
                            continue
                        seen.add(key)
                        hints.append(
                            {
                                "subject_name": category,
                                "attribute": normalize_attribute(color),
                                "confidence": 0.5,
                                "caption": caption,
                                "attribute_source": "caption_color_heuristic",
                                "weak": True,
                            }
                        )
    return hints


def _captions_by_image(rows: List[Dict[str, Any]]) -> Dict[int, List[str]]:
    result = {}
    for row in rows:
        if not isinstance(row, dict) or "image_id" not in row:
            continue
        captions = row.get("captions", [])
        if not isinstance(captions, list):
            raise ValueError("COCO caption rows must contain a captions list")
        result[int(row["image_id"])] = [
            " ".join(str(caption).strip().split()) for caption in captions if str(caption).strip()
        ]
    return result


def _valid_bbox(value: Any) -> Optional[List[float]]:
    if not isinstance(value, list) or len(value) != 4:
        return None
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        return None
    bbox = [float(item) for item in value]
    if not all(math.isfinite(item) for item in bbox) or bbox[2] <= 0 or bbox[3] <= 0:
        return None
    return bbox


def _optional_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _bbox_center(bbox: List[float]) -> Tuple[float, float]:
    return bbox[0] + bbox[2] / 2.0, bbox[1] + bbox[3] / 2.0


def _bbox_iou(first: List[float], second: List[float]) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[0] + first[2], second[0] + second[2])
    bottom = min(first[1] + first[3], second[1] + second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    if intersection == 0:
        return 0.0
    union = first[2] * first[3] + second[2] * second[3] - intersection
    return intersection / union if union > 0 else 0.0


def _directional_pair(
    first: UniversalObject,
    second: UniversalObject,
    forward: str,
    reverse: str,
    confidence: float,
    strength: float,
    thresholds: BBoxRelationThresholds,
) -> List[Tuple[float, float, UniversalRelation]]:
    return [
        _relation_candidate(first, second, forward, confidence, strength, thresholds),
        _relation_candidate(second, first, reverse, confidence, strength, thresholds),
    ]


def _relation_candidate(
    subject: UniversalObject,
    object_: UniversalObject,
    relation: str,
    confidence: float,
    strength: float,
    thresholds: BBoxRelationThresholds,
) -> Tuple[float, float, UniversalRelation]:
    normalized_relation = normalize_relation(relation)
    item = UniversalRelation(
        subject_id=subject.object_id,
        object_id=object_.object_id,
        subject_name=subject.name,
        object_name=object_.name,
        relation=normalized_relation,
        source="coco_bbox_heuristic",
        confidence=confidence,
        metadata={
            "relation_source": "coco_bbox_heuristic",
            "confidence_note": "weak_bbox_derived",
            "subject_bbox": subject.bbox,
            "object_bbox": object_.bbox,
            "thresholds": thresholds.to_dict(),
        },
    )
    item.validate()
    return confidence, strength, item


def _simple_plural(name: str) -> str:
    if name.endswith("y") and len(name) > 1 and name[-2] not in "aeiou":
        return name[:-1] + "ies"
    if name.endswith(("s", "x", "z", "ch", "sh")):
        return name + "es"
    return name + "s"
