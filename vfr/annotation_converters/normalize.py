"""Transparent normalization helpers shared by annotation converters."""

from __future__ import annotations

import re


RELATION_ALIASES = {
    "to the left of": "left_of",
    "left of": "left_of",
    "left_of": "left_of",
    "to the right of": "right_of",
    "right of": "right_of",
    "right_of": "right_of",
    "on top of": "on",
    "beneath": "under",
    "next to": "near",
    "beside": "near",
    "in front of": "in_front_of",
    "in back of": "behind",
    "overlap": "overlapping",
    "overlaps": "overlapping",
    "overlapping": "overlapping",
}

OBJECT_ALIASES = {
    "man": "person",
    "woman": "person",
    "boy": "person",
    "girl": "person",
    "child": "person",
    "children": "person",
    "people": "person",
    "men": "person",
    "women": "person",
    "bike": "bicycle",
    "bikes": "bicycle",
    "bicycles": "bicycle",
    "motorbike": "motorcycle",
    "motorbikes": "motorcycle",
    "motor bike": "motorcycle",
    "motor bikes": "motorcycle",
    "motorcycles": "motorcycle",
    "tv": "television",
    "tvs": "television",
    "televisions": "television",
    "cellphone": "phone",
    "cellphones": "phone",
    "cell phone": "phone",
    "cell phones": "phone",
    "mobile phone": "phone",
    "mobile phones": "phone",
    "phones": "phone",
    "sofa": "couch",
    "sofas": "couch",
    "couches": "couch",
    "automobile": "car",
    "automobiles": "car",
    "cars": "car",
    "mug": "cup",
    "mugs": "cup",
    "cups": "cup",
    "trees": "tree",
    "flowers": "flower",
    "bushes": "bush",
    "plants": "plant",
    "chairs": "chair",
    "tables": "table",
    "benches": "bench",
    "windows": "window",
    "buildings": "building",
    "walls": "wall",
    "doors": "door",
    "houses": "house",
    "signs": "sign",
    "poles": "pole",
    "roads": "road",
    "streets": "street",
    "sidewalks": "sidewalk",
    "bags": "bag",
    "backpacks": "backpack",
    "baskets": "basket",
    "boxes": "box",
    "suitcases": "suitcase",
    "handbags": "handbag",
    "lamps": "lamp",
    "shelves": "shelf",
    "cabinets": "cabinet",
    "desks": "desk",
    "pictures": "picture",
    "paintings": "painting",
    "mirrors": "mirror",
    "books": "book",
}

# These canonical heads are useful when GQA supplies descriptive phrases such
# as "elderly standing woman" or "white parked automobile".
CANONICAL_HEADS = set(OBJECT_ALIASES) | set(OBJECT_ALIASES.values())


def normalize_object_name(name: str) -> str:
    """Normalize spelling and whitespace while preserving the original category."""
    return _normalize_text(name)


def canonicalize_object_name(name: str) -> str:
    """Return a conservative canonical identity for matching and counting."""
    normalized = normalize_object_name(name)
    direct = OBJECT_ALIASES.get(normalized)
    if direct is not None:
        return direct

    # Preserve known multiword categories before considering the final word.
    if normalized in CANONICAL_HEADS:
        return normalized
    head = normalized.rsplit(" ", 1)[-1]
    if head in CANONICAL_HEADS:
        return OBJECT_ALIASES.get(head, head)
    return normalized


def normalize_relation(rel: str) -> str:
    normalized = _normalize_text(rel)
    return RELATION_ALIASES.get(normalized, normalized)


def normalize_attribute(attr: str) -> str:
    return _normalize_text(attr)


def _normalize_text(value: str) -> str:
    normalized = " ".join(str(value).strip().lower().split())
    return re.sub(r"\bgrey\b", "gray", normalized)
