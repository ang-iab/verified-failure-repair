"""Typed operators that consume universal atomic facts only."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import random
from typing import Any, Dict, List, Optional, Set, Tuple

from vfr.annotation_converters.normalize import (
    canonicalize_object_name,
    normalize_attribute,
    normalize_object_name,
)
from vfr.fact_extraction.schema import UniversalFact
from prompts.questions import (
    attribute_existence_question,
    exact_count_question,
    existence_question,
    negated_spatial_existence_question,
    negated_existence_question,
    spatial_existence_question,
)
from vfr.source_datasets import (
    COCO_VAL2017_INSTANCES_FILENAME,
    expected_coco_instance_filename,
    is_coco_caption_source,
    is_coco_instance_source,
    is_gqa_source,
)


ALLOWED_FAILURE_TYPES = {
    "object_existence",
    "attribute_swap",
    "spatial_relation",
    "counting_comparison",
    "negation_discourse",
}

KNOWN_COLORS = (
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
)

SEMANTIC_GROUPS = {
    "person": "human_like",
    "mannequin": "human_like",
    "statue": "human_like",
    "doll": "human_like",
    "cat": "animal",
    "dog": "animal",
    "bird": "animal",
    "horse": "animal",
    "sheep": "animal",
    "cow": "animal",
    "elephant": "animal",
    "bear": "animal",
    "zebra": "animal",
    "giraffe": "animal",
    "rabbit": "animal",
    "squirrel": "animal",
    "deer": "animal",
    "goat": "animal",
    "pig": "animal",
    "monkey": "animal",
    "lion": "animal",
    "tiger": "animal",
    "fox": "animal",
    "wolf": "animal",
    "raccoon": "animal",
    "panda": "animal",
    "camel": "animal",
    "donkey": "animal",
    "chicken": "animal",
    "duck": "animal",
    "goose": "animal",
    "fish": "animal",
    "shark": "animal",
    "whale": "animal",
    "dolphin": "animal",
    "turtle": "animal",
    "frog": "animal",
    "snake": "animal",
    "lizard": "animal",
    "car": "vehicle",
    "bus": "vehicle",
    "train": "vehicle",
    "truck": "vehicle",
    "van": "vehicle",
    "bicycle": "vehicle",
    "motorcycle": "vehicle",
    "scooter": "vehicle",
    "boat": "vehicle",
    "ship": "vehicle",
    "airplane": "vehicle",
    "helicopter": "vehicle",
    "cart": "vehicle",
    "wagon": "vehicle",
    "raft": "vehicle",
    "chair": "furniture",
    "couch": "furniture",
    "table": "furniture",
    "bed": "furniture",
    "cabinet": "furniture",
    "dresser": "furniture",
    "cup": "tableware",
    "bowl": "tableware",
    "plate": "tableware",
    "glass": "tableware",
    "fork": "tableware",
    "knife": "tableware",
    "spoon": "tableware",
    "bottle": "tableware",
    "refrigerator": "appliance",
    "oven": "appliance",
    "stove": "appliance",
    "microwave": "appliance",
    "toaster": "appliance",
    "sink": "appliance",
    "dishwasher": "appliance",
    "washing machine": "appliance",
    "fan": "appliance",
    "laptop": "electronics",
    "keyboard": "electronics",
    "computer mouse": "electronics",
    "monitor": "electronics",
    "television": "electronics",
    "phone": "electronics",
    "headphones": "electronics",
    "printer": "electronics",
    "tablet": "electronics",
    "book": "media",
    "apple": "food",
    "orange": "food",
    "banana": "food",
    "grape": "food",
    "strawberry": "food",
    "broccoli": "food",
    "carrot": "food",
    "pizza": "food",
    "sandwich": "food",
    "hot dog": "food",
    "hamburger": "food",
    "donut": "food",
    "watch": "accessory",
    "glasses": "accessory",
    "earring": "accessory",
    "necklace": "accessory",
    "bracelet": "accessory",
    "umbrella": "accessory",
    "window": "architecture",
    "door": "architecture",
    "sign": "street_scene",
    "pole": "street_scene",
    "traffic light": "street_scene",
    "parking meter": "street_scene",
    "tree": "nature",
    "flower": "nature",
    "bush": "nature",
    "bag": "container",
    "purse": "container",
    "suitcase": "container",
    "basket": "container",
    "bucket": "container",
    "lamp": "interior",
    "cabinet": "interior",
    "counter": "interior",
    "lamp": "decor",
    "vase": "decor",
    "picture": "decor",
    "mirror": "decor",
    "clock": "decor",
    "ball": "sports_equipment",
    "tennis racket": "sports_equipment",
    "skateboard": "sports_equipment",
    "snowboard": "sports_equipment",
    "skis": "sports_equipment",
    "surfboard": "sports_equipment",
    "kite": "sports_equipment",
    "frisbee": "sports_equipment",
    "paddle": "sports_equipment",
}

RISKY_OBJECT_PAIRS = {
    frozenset(("bowl", "cup")),
    frozenset(("cup", "glass")),
    frozenset(("cup", "wine glass")),
    frozenset(("wine glass", "glass")),
    frozenset(("book", "laptop")),
    frozenset(("plate", "bowl")),
    frozenset(("plate", "cup")),
    frozenset(("chair", "table")),
    frozenset(("keyboard", "mouse")),
    frozenset(("keyboard", "monitor")),
    frozenset(("keyboard", "laptop")),
    frozenset(("mouse", "monitor")),
    frozenset(("mouse", "laptop")),
    frozenset(("monitor", "laptop")),
    frozenset(("street", "road")),
    frozenset(("building", "house")),
    frozenset(("tree", "plant")),
    frozenset(("picture", "painting")),
    frozenset(("door", "house")),
    frozenset(("knife", "plate")),
    frozenset(("plate", "table")),
    frozenset(("bowl", "table")),
    frozenset(("cup", "table")),
    frozenset(("glass", "table")),
    frozenset(("wine glass", "table")),
    frozenset(("fork", "plate")),
    frozenset(("spoon", "plate")),
    frozenset(("knife", "fork")),
    frozenset(("knife", "spoon")),
    frozenset(("fork", "spoon")),
    frozenset(("bottle", "cup")),
    frozenset(("bottle", "glass")),
    frozenset(("bottle", "wine glass")),
    frozenset(("tray", "plate")),
    frozenset(("tray", "bowl")),
    frozenset(("tray", "cup")),
    frozenset(("plate", "food")),
    frozenset(("bowl", "food")),
    frozenset(("cup", "drink")),
    frozenset(("glass", "drink")),
    frozenset(("bottle", "drink")),
    frozenset(("television", "screen")),
    frozenset(("monitor", "screen")),
    frozenset(("laptop", "screen")),
    frozenset(("cell phone", "phone")),
    frozenset(("remote", "television")),
    frozenset(("remote", "screen")),
    frozenset(("remote", "monitor")),
    frozenset(("desk", "laptop")),
    frozenset(("desk", "keyboard")),
    frozenset(("desk", "mouse")),
    frozenset(("desk", "monitor")),
    frozenset(("table", "laptop")),
    frozenset(("table", "keyboard")),
    frozenset(("table", "mouse")),
    frozenset(("table", "monitor")),
    frozenset(("bed", "pillow")),
    frozenset(("bed", "blanket")),
    frozenset(("couch", "pillow")),
    frozenset(("couch", "blanket")),
    frozenset(("chair", "desk")),
    frozenset(("chair", "table")),
    frozenset(("lamp", "table")),
    frozenset(("lamp", "desk")),
    frozenset(("shelf", "book")),
    frozenset(("bookcase", "book")),
    frozenset(("cabinet", "drawer")),
    frozenset(("rug", "floor")),
    frozenset(("carpet", "floor")),
    frozenset(("window", "building")),
    frozenset(("door", "building")),
    frozenset(("roof", "building")),
    frozenset(("roof", "house")),
    frozenset(("garage", "house")),
    frozenset(("porch", "house")),
    frozenset(("balcony", "building")),
    frozenset(("stairs", "building")),
    frozenset(("stairs", "house")),
    frozenset(("floor", "room")),
    frozenset(("ceiling", "room")),
    frozenset(("television", "monitor")),
    frozenset(("car", "street")),
    frozenset(("car", "road")),
    frozenset(("bus", "street")),
    frozenset(("bus", "road")),
    frozenset(("truck", "street")),
    frozenset(("truck", "road")),
    frozenset(("bicycle", "street")),
    frozenset(("bicycle", "road")),
    frozenset(("motorcycle", "street")),
    frozenset(("motorcycle", "road")),
    frozenset(("sidewalk", "street")),
    frozenset(("sidewalk", "road")),
    frozenset(("crosswalk", "street")),
    frozenset(("crosswalk", "road")),
    frozenset(("lane", "street")),
    frozenset(("lane", "road")),
    frozenset(("traffic light", "street")),
    frozenset(("traffic light", "road")),
    frozenset(("stop sign", "street")),
    frozenset(("stop sign", "road")),
    frozenset(("sign", "street")),
    frozenset(("sign", "road")),
    frozenset(("pole", "street")),
    frozenset(("pole", "sidewalk")),
    frozenset(("parking meter", "street")),
    frozenset(("parking meter", "sidewalk")),
    frozenset(("wheel", "car")),
    frozenset(("tire", "car")),
    frozenset(("wheel", "bicycle")),
    frozenset(("tire", "bicycle")),
    frozenset(("wheel", "motorcycle")),
    frozenset(("tire", "motorcycle")),
    frozenset(("person", "shirt")),
    frozenset(("person", "pants")),
    frozenset(("person", "jeans")),
    frozenset(("person", "jacket")),
    frozenset(("person", "coat")),
    frozenset(("person", "dress")),
    frozenset(("person", "hat")),
    frozenset(("person", "tie")),
    frozenset(("person", "shoe")),
    frozenset(("person", "shoes")),
    frozenset(("person", "bag")),
    frozenset(("person", "backpack")),
    frozenset(("person", "handbag")),
    frozenset(("person", "watch")),
    frozenset(("person", "glasses")),
    frozenset(("person", "umbrella")),
    frozenset(("person", "hair")),
    frozenset(("person", "head")),
    frozenset(("person", "face")),
    frozenset(("person", "hand")),
    frozenset(("person", "arm")),
    frozenset(("person", "leg")),
    frozenset(("person", "foot")),
    frozenset(("person", "eye")),
    frozenset(("person", "ear")),
    frozenset(("person", "nose")),
    frozenset(("person", "mouth")),
    frozenset(("tree", "leaves")),
    frozenset(("tree", "leaf")),
    frozenset(("tree", "branch")),
    frozenset(("plant", "leaves")),
    frozenset(("flower", "plant")),
    frozenset(("flowers", "plant")),
    frozenset(("grass", "field")),
    frozenset(("cloud", "sky")),
    frozenset(("clouds", "sky")),
    frozenset(("ocean", "water")),
    frozenset(("river", "water")),
    frozenset(("lake", "water")),
    frozenset(("beach", "sand")),
    frozenset(("mountain", "sky")),
    frozenset(("picture", "frame")),
    frozenset(("painting", "frame")),
    frozenset(("photo", "frame")),
    frozenset(("sink", "counter")),
    frozenset(("sink", "cabinet")),
    frozenset(("stove", "oven")),
    frozenset(("stove", "kitchen")),
    frozenset(("oven", "kitchen")),
    frozenset(("refrigerator", "kitchen")),
    frozenset(("microwave", "kitchen")),
    frozenset(("toilet", "bathroom")),
    frozenset(("sink", "bathroom")),
    frozenset(("mirror", "bathroom")),
    frozenset(("towel", "bathroom")),
    frozenset(("baseball bat", "baseball glove")),
    frozenset(("baseball bat", "sports ball")),
    frozenset(("baseball glove", "sports ball")),
    frozenset(("tennis racket", "sports ball")),
    frozenset(("tennis racket", "court")),
    frozenset(("sports ball", "court")),
    frozenset(("skateboard", "person")),
    frozenset(("snowboard", "person")),
    frozenset(("skis", "person")),
    frozenset(("surfboard", "person")),
    frozenset(("horse", "person")),
    frozenset(("horse", "fence")),
    frozenset(("cow", "grass")),
    frozenset(("sheep", "grass")),
    frozenset(("zebra", "grass")),
    frozenset(("giraffe", "tree")),
    frozenset(("elephant", "tree")),
    frozenset(("bird", "sky")),
    frozenset(("bird", "tree")),
    frozenset(("cat", "bed")),
    frozenset(("cat", "couch")),
    frozenset(("dog", "person")),
    frozenset(("dog", "grass")),
    frozenset(("teddy bear", "bear")),
}

LOW_CONTRAST_COLOR_PAIRS = {
    frozenset(("red", "orange")),
    frozenset(("red", "brown")),
    frozenset(("gray", "black")),
    frozenset(("gray", "white")),
    frozenset(("blue", "purple")),
}

COLOR_CONFUSION_GROUPS = {
    "black": {"black", "gray", "grey", "dark", "charcoal"},
    "gray": {"gray", "grey", "black", "silver", "dark"},
    "grey": {"gray", "grey", "black", "silver", "dark"},
    "white": {"white", "gray", "grey", "silver", "light"},
    "red": {"red", "orange", "brown", "maroon", "pink"},
    "orange": {"orange", "red", "brown", "yellow"},
    "brown": {"brown", "red", "orange", "tan", "beige"},
    "yellow": {"yellow", "gold", "orange"},
    "blue": {"blue", "purple", "navy"},
    "purple": {"purple", "blue", "pink"},
    "green": {"green", "teal"},
}

MAX_DISTRACTOR_COOCCURRENCE = 0.35
COUNT_DELTA_RANGE = (-5, 5)

SPATIAL_SWAPS = {
    "left_of": "right_of",
    "right_of": "left_of",
    "above": "below",
    "below": "above",
    "on": "under",
    "under": "on",
    "in_front_of": "behind",
    "behind": "in_front_of",
}

NEGATABLE_SPATIAL_RELATIONS = {
    "left_of",
    "right_of",
    "above",
    "below",
    "on",
    "under",
    "inside",
    "in_front_of",
    "behind",
    "overlapping",
}

SUBJECTIVE_SPATIAL_RELATIONS = {"near", "far_from"}
FRONT_BEHIND_RELATIONS = {"in_front_of", "behind"}
HORIZONTAL_MARGIN_THRESHOLD = 0.30
VERTICAL_MARGIN_THRESHOLD = 0.20

UNVERIFIED = {
    "answerable": None,
    "minimal": None,
    "valid_answer_change": None,
    "deduplicated": None,
    "human_audited": False,
}


@dataclass
class GenerationContext:
    image_objects: Dict[Tuple[str, str], Set[str]] = field(default_factory=dict)
    entity_attributes: Dict[Tuple[str, str, str], Set[str]] = field(default_factory=dict)
    entity_relations: Dict[Tuple[str, str, str, str], Set[str]] = field(default_factory=dict)
    object_vocabulary: Set[str] = field(default_factory=set)
    image_object_counts: Dict[Tuple[str, str], Dict[str, int]] = field(default_factory=dict)
    object_image_counts: Dict[str, int] = field(default_factory=dict)
    object_cooccurrence: Dict[Tuple[str, str], int] = field(default_factory=dict)
    object_distractor_cache: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    mirror_images: Set[Tuple[str, str]] = field(default_factory=set)
    coco_instance_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    coco_categories: Dict[str, str] = field(default_factory=dict)
    coco_instance_verifier: str = COCO_VAL2017_INSTANCES_FILENAME
    skipped_candidates: List[Dict[str, Any]] = field(default_factory=list)

    def objects_for(self, fact: UniversalFact) -> Set[str]:
        return self.image_objects.get((fact.source_dataset, fact.image_id), set())

    def attributes_for(self, fact: UniversalFact) -> Set[str]:
        subject_key = _subject_key(fact)
        return self.entity_attributes.get((fact.source_dataset, fact.image_id, subject_key), set())

    def relations_for(self, fact: UniversalFact) -> Set[str]:
        if fact.subject is None or fact.object is None:
            return set()
        key = (
            fact.source_dataset,
            fact.image_id,
            canonicalize_object_name(fact.subject["name"]),
            canonicalize_object_name(fact.object["name"]),
        )
        return self.entity_relations.get(key, set())

    def conditional_cooccurrence(self, source: str, candidate: str) -> float:
        denominator = self.object_image_counts.get(source, 0)
        if denominator == 0:
            return 0.0
        key = tuple(sorted((source, candidate)))
        return self.object_cooccurrence.get(key, 0) / denominator

    def has_mirror_or_reflection(self, fact: UniversalFact) -> bool:
        return (fact.source_dataset, fact.image_id) in self.mirror_images or bool(
            fact.metadata.get("mirror_or_reflection_present")
        )

    def object_count(self, fact: UniversalFact, object_name: str) -> int:
        counts = self.image_object_counts.get((fact.source_dataset, fact.image_id), {})
        return counts.get(canonicalize_object_name(object_name), 0)

    def has_coco_category(self, object_name: str) -> bool:
        return canonicalize_object_name(object_name) in self.coco_categories

    def coco_category_name(self, object_name: str) -> Optional[str]:
        return self.coco_categories.get(canonicalize_object_name(object_name))

    def coco_instance_count(self, image_id: str, object_name: str) -> Optional[int]:
        image_counts = self.coco_instance_counts.get(str(image_id))
        if image_counts is None:
            return None
        return image_counts.get(canonicalize_object_name(object_name), 0)

    def log_skip(
        self,
        fact: UniversalFact,
        failure_type: str,
        skip_reason: str,
        candidate_question: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.skipped_candidates.append(
            {
                "image_id": fact.image_id,
                "source_dataset": fact.source_dataset,
                "failure_type": failure_type,
                "candidate_question": candidate_question,
                "skip_reason": skip_reason,
                "source_caption": fact.metadata.get("caption"),
                "metadata": {
                    "fact_id": fact.fact_id,
                    "fact_type": fact.fact_type,
                    **(metadata or {}),
                },
            }
        )


@dataclass
class GeneratedPair:
    pair_id: str
    image_id: str
    image_path: Optional[str]
    source_dataset: str
    failure_type: str
    changed_factor: Dict[str, Any]
    q1: str
    a1: str
    q2: str
    a2: str
    source_fact_ids: list[str]
    verification: Dict[str, Any] = field(default_factory=lambda: dict(UNVERIFIED))
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, item: Dict[str, Any]) -> "GeneratedPair":
        return cls(**item)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "image_id": self.image_id,
            "image_path": self.image_path,
            "source_dataset": self.source_dataset,
            "failure_type": self.failure_type,
            "changed_factor": self.changed_factor,
            "q1": self.q1,
            "a1": self.a1,
            "q2": self.q2,
            "a2": self.a2,
            "source_fact_ids": self.source_fact_ids,
            "verification": self.verification,
            "metadata": self.metadata,
        }

    def validate(self) -> None:
        _require_string(self.pair_id, "pair_id")
        _require_string(self.image_id, "image_id")
        if self.image_path is not None:
            _require_string(self.image_path, "image_path")
        _require_string(self.source_dataset, "source_dataset")
        if self.failure_type not in ALLOWED_FAILURE_TYPES:
            raise ValueError(f"unsupported failure_type {self.failure_type!r}")
        if not isinstance(self.changed_factor, dict):
            raise ValueError("changed_factor must be a dict")
        for key in ("slot", "from", "to"):
            if key not in self.changed_factor:
                raise ValueError(f"changed_factor missing {key!r}")
        if self.changed_factor["from"] == self.changed_factor["to"]:
            raise ValueError("changed_factor must change one value")
        _require_string(self.q1, "q1")
        _require_string(self.q2, "q2")
        if self.q1 == self.q2:
            raise ValueError("q1 and q2 must differ")
        if self.a1 not in {"Yes", "No"} or self.a2 not in {"Yes", "No"}:
            raise ValueError("answers must be Yes or No")
        if not isinstance(self.source_fact_ids, list) or not self.source_fact_ids:
            raise ValueError("source_fact_ids must be a non-empty list")
        if not all(isinstance(item, str) and item for item in self.source_fact_ids):
            raise ValueError("source_fact_ids must contain non-empty strings")
        if not isinstance(self.verification, dict):
            raise ValueError("verification must be a dict")
        missing_verification = set(UNVERIFIED) - set(self.verification)
        if missing_verification:
            raise ValueError(f"verification missing keys {sorted(missing_verification)}")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dict")
        for key in ("source", "operator", "split_purpose"):
            _require_string(self.metadata.get(key), f"metadata.{key}")


def generate_object_existence_pair(
    fact: UniversalFact, context: GenerationContext, rng: random.Random
) -> Optional[GeneratedPair]:
    if fact.fact_type != "object_existence" or fact.subject is None:
        return None
    original_name = normalize_object_name(fact.subject["name"])
    object_name = canonicalize_object_name(original_name)
    image_objects = context.objects_for(fact)
    safe_candidates = _safe_object_distractors(object_name, image_objects, context)
    distractor = rng.choice(safe_candidates) if safe_candidates else None
    if distractor is None:
        return None
    return _make_pair(
        fact,
        failure_type="object_existence",
        operator="object_existence_distractor",
        changed_factor={"slot": "object", "from": object_name, "to": distractor},
        q1=existence_question(object_name),
        q2=existence_question(distractor),
        metadata={
            "source_reliability": _source_reliability(fact),
            "generation_risk": "medium_requires_manual_audit",
            "canonical_subject": object_name,
            "original_subject": original_name,
            "canonical_object": None,
            "original_object": None,
            "distractor_strategy": ("observed_vocabulary_same_semantic_group_cooccurrence_filtered"),
            "distractor_semantic_group": _semantic_group(distractor),
            "distractor_conditional_cooccurrence": round(
                context.conditional_cooccurrence(object_name, distractor), 4
            ),
            "used_alias_closure": True,
            "skipped_reason": None,
        },
    )


def generate_attribute_swap_pair(
    fact: UniversalFact, context: GenerationContext, rng: random.Random
) -> Optional[GeneratedPair]:
    if fact.fact_type != "attribute" or fact.subject is None or not fact.attribute:
        return None
    attribute = normalize_attribute(fact.attribute)
    if attribute not in KNOWN_COLORS:
        return None
    original_name = normalize_object_name(fact.subject["name"])
    object_name = canonicalize_object_name(original_name)
    known_attributes = context.attributes_for(fact)
    candidates = _attribute_distractors(attribute, known_attributes, fact, context, object_name)
    if not candidates:
        return None
    distractor = rng.choice(candidates)
    confusable_checked = sorted(_confusable_attributes(distractor))
    return _make_pair(
        fact,
        failure_type="attribute_swap",
        operator="color_attribute_swap",
        changed_factor={"slot": "attribute", "from": attribute, "to": distractor},
        q1=attribute_existence_question(object_name, attribute),
        q2=attribute_existence_question(object_name, distractor),
        metadata={
            "source_reliability": _source_reliability(fact),
            "generation_risk": "medium_attribute_binding_requires_audit",
            "canonical_subject": object_name,
            "original_subject": original_name,
            "canonical_object": None,
            "original_object": None,
            "distractor_strategy": "high_contrast_color_family",
            "attribute_filter": {
                "positive_attribute": attribute,
                "negative_attribute": distractor,
                "confusable_attributes_checked": confusable_checked,
                "confusable_attribute_present": False,
                "uses_existential_form": True,
            },
            "used_alias_closure": True,
            "skipped_reason": None,
        },
    )


def generate_spatial_relation_pair(
    fact: UniversalFact, context: GenerationContext, rng: random.Random
) -> Optional[GeneratedPair]:
    del rng
    if fact.fact_type != "spatial_relation" or fact.subject is None or fact.object is None:
        return None
    if not is_coco_instance_source(fact.source_dataset):
        context.log_skip(
            fact,
            "spatial_relation",
            "gqa_spatial_disabled"
            if is_gqa_source(fact.source_dataset)
            else "unsupported_spatial_relation_for_coco",
            metadata={"source_dataset": fact.source_dataset},
        )
        return None
    if fact.metadata.get("relation_source") != "coco_bbox_heuristic":
        context.log_skip(
            fact,
            "spatial_relation",
            "unsupported_spatial_relation_for_coco",
            metadata={"relation_source": fact.metadata.get("relation_source")},
        )
        return None
    if fact.relation in SUBJECTIVE_SPATIAL_RELATIONS:
        context.log_skip(
            fact,
            "spatial_relation",
            "relation_too_subjective",
            metadata={"relation": fact.relation},
        )
        return None
    if fact.relation not in SPATIAL_SWAPS:
        return None
    if context.has_mirror_or_reflection(fact):
        context.log_skip(fact, "spatial_relation", "mirror_or_reflection")
        return None
    original_subject = normalize_object_name(fact.subject["name"])
    original_object = normalize_object_name(fact.object["name"])
    subject = canonicalize_object_name(original_subject)
    object_name = canonicalize_object_name(original_object)
    if subject == object_name:
        return None
    if fact.relation in FRONT_BEHIND_RELATIONS and not _front_behind_is_explicit(fact):
        context.log_skip(
            fact,
            "spatial_relation",
            "unsupported_front_behind_inference",
            metadata={"relation": fact.relation},
        )
        return None
    margin = _spatial_margin_status(fact)
    if not margin["margin_passed"]:
        context.log_skip(
            fact,
            "spatial_relation",
            str(margin["skip_reason"]),
            metadata={"spatial": margin},
        )
        return None
    replacement = SPATIAL_SWAPS[fact.relation]
    if replacement in context.relations_for(fact):
        context.log_skip(
            fact,
            "spatial_relation",
            "global_negative_relation_not_verified",
            candidate_question=spatial_existence_question(subject, replacement, object_name),
            metadata={"relation": replacement},
        )
        return None
    return _make_pair(
        fact,
        failure_type="spatial_relation",
        operator="spatial_relation_swap",
        changed_factor={
            "slot": "relation",
            "from": fact.relation,
            "to": replacement,
        },
        q1=spatial_existence_question(subject, fact.relation, object_name),
        q2=spatial_existence_question(subject, replacement, object_name),
        metadata={
            "source_reliability": _source_reliability(fact),
            "generation_risk": "medium_image_plane_relation_requires_audit",
            "canonical_subject": subject,
            "original_subject": original_subject,
            "canonical_object": object_name,
            "original_object": original_object,
            "distractor_strategy": "inverse_spatial_relation",
            "spatial_frame": "image_plane_viewer_perspective",
            "spatial": {
                **margin,
                "relation_confidence": fact.confidence,
                "coordinate_frame": "image_plane",
                "global_negative_relation_verified": True,
            },
            "ambiguity": _ambiguity_metadata(context, fact, subject, object_name),
            "used_alias_closure": True,
            "skipped_reason": None,
        },
    )


def generate_counting_comparison_pair(
    fact: UniversalFact, context: GenerationContext, rng: random.Random
) -> Optional[GeneratedPair]:
    if fact.fact_type != "count" or fact.subject is None or fact.count is None:
        return None
    if (
        not is_coco_caption_source(fact.source_dataset)
        or fact.metadata.get("count_source") != "coco_human_captions"
    ):
        context.log_skip(
            fact,
            "counting_comparison",
            "gqa_counting_disabled" if is_gqa_source(fact.source_dataset) else "unsafe_count_source",
            metadata={
                "count_source": fact.metadata.get("count_source"),
                "source_dataset": fact.source_dataset,
            },
        )
        return None
    expected_verifier = expected_coco_instance_filename(fact.source_dataset)
    if context.coco_instance_verifier != expected_verifier:
        context.log_skip(
            fact,
            "counting_comparison",
            "mismatched_coco_instance_verifier",
            metadata={
                "expected_verification_source": expected_verifier,
                "actual_verification_source": context.coco_instance_verifier,
            },
        )
        return None
    if fact.count < 1:
        return None
    original_name = normalize_object_name(fact.subject["name"])
    object_name = canonicalize_object_name(original_name)
    if not context.has_coco_category(object_name):
        context.log_skip(
            fact,
            "counting_comparison",
            "no_coco_category_mapping",
            candidate_question=exact_count_question(object_name, fact.count),
            metadata={
                "caption_count": fact.count,
                "object": object_name,
                "source_captions": _count_source_captions(fact),
            },
        )
        return None
    instance_count = context.coco_instance_count(fact.image_id, object_name)
    if instance_count is None:
        context.log_skip(
            fact,
            "counting_comparison",
            "missing_coco_instance_annotation",
            candidate_question=exact_count_question(object_name, fact.count),
            metadata={
                "caption_count": fact.count,
                "object": object_name,
                "source_captions": _count_source_captions(fact),
            },
        )
        return None
    if fact.count != instance_count:
        context.log_skip(
            fact,
            "counting_comparison",
            "caption_instance_count_disagreement",
            candidate_question=exact_count_question(object_name, fact.count),
            metadata={
                "caption_count": fact.count,
                "instance_count": instance_count,
                "object": object_name,
                "source_captions": _count_source_captions(fact),
            },
        )
        return None
    replacement = _sample_false_count(fact.count, rng)
    if replacement is None:
        context.log_skip(
            fact,
            "counting_comparison",
            "invalid_count_delta",
            candidate_question=exact_count_question(object_name, fact.count),
            metadata={"caption_count": fact.count, "object": object_name},
        )
        return None
    delta = replacement - fact.count
    delta_lower_bound = _count_delta_lower_bound(fact.count)
    return _make_pair(
        fact,
        failure_type="counting_comparison",
        operator="exact_count_change",
        changed_factor={"slot": "count", "from": fact.count, "to": replacement},
        q1=exact_count_question(object_name, fact.count),
        q2=exact_count_question(object_name, replacement),
        metadata={
            "source_reliability": "high_under_project_policy",
            "generation_risk": "low_caption_consensus_requires_audit",
            "canonical_subject": object_name,
            "original_subject": original_name,
            "canonical_object": None,
            "original_object": None,
            "distractor_strategy": "random_nonzero_count_delta",
            "count_source": "coco_human_captions",
            "count_reliability": "high_under_project_policy",
            "parsing": fact.metadata.get("parsing", {}),
            "counting": {
                "proposal_source": "coco_human_captions",
                "verification_source": context.coco_instance_verifier,
                "caption_count": fact.count,
                "instance_count": instance_count,
                "count_agreement": True,
                "coco_category": context.coco_category_name(object_name),
                "count_policy": "caption_instance_agreement_required",
                "true_count": fact.count,
                "false_count": replacement,
                "delta": delta,
                "configured_delta_sampling_range": list(COUNT_DELTA_RANGE),
                "delta_sampling_range": [
                    delta_lower_bound,
                    COUNT_DELTA_RANGE[1],
                ],
                "delta_lower_bound": delta_lower_bound,
            },
            "used_alias_closure": True,
            "skipped_reason": None,
        },
    )


def generate_negation_discourse_pair(
    fact: UniversalFact, context: GenerationContext, rng: random.Random
) -> Optional[GeneratedPair]:
    if fact.subject is None:
        return None
    original_subject = normalize_object_name(fact.subject["name"])
    subject = canonicalize_object_name(original_subject)
    if fact.fact_type == "object_existence":
        distractor = _choose_object_distractor(subject, context.objects_for(fact), context, rng)
        if _prefer_absent_negation(fact) and distractor is not None:
            return _make_pair(
                fact,
                failure_type="negation_discourse",
                operator="absent_object_existence_negation",
                changed_factor={
                    "slot": "polarity",
                    "from": "affirmative_absent",
                    "to": "negated_absent",
                },
                q1=existence_question(distractor),
                q2=negated_existence_question(distractor),
                a1="No",
                a2="Yes",
                metadata={
                    **_negation_metadata(fact, distractor, distractor),
                    "canonical_subject": distractor,
                    "original_subject": distractor,
                    "distractor_strategy": ("absent_object_same_semantic_group_negation"),
                    "negated_question_answer": "Yes",
                    "ambiguity": {
                        "multiple_same_subject": False,
                        "multiple_same_object": False,
                        "uses_existential_form": True,
                    },
                },
            )
        return _make_pair(
            fact,
            failure_type="negation_discourse",
            operator="object_existence_negation",
            changed_factor={"slot": "polarity", "from": "positive", "to": "negative"},
            q1=existence_question(subject),
            q2=negated_existence_question(subject),
            metadata={
                **_negation_metadata(fact, subject, original_subject),
                "negated_question_answer": "No",
                "ambiguity": {
                    "multiple_same_subject": context.object_count(fact, subject) > 1,
                    "multiple_same_object": False,
                    "uses_existential_form": True,
                },
            },
        )
    if fact.fact_type == "attribute" and fact.attribute:
        attribute = normalize_attribute(fact.attribute)
        if "not" in attribute.split():
            return None
        known_attributes = context.attributes_for(fact)
        distractors = _attribute_distractors(attribute, known_attributes, fact, context, subject)
        if _prefer_absent_negation(fact) and distractors:
            distractor = rng.choice(distractors)
            return _make_pair(
                fact,
                failure_type="negation_discourse",
                operator="absent_attribute_negation",
                changed_factor={
                    "slot": "polarity",
                    "from": "affirmative_absent",
                    "to": "negated_absent",
                },
                q1=attribute_existence_question(subject, distractor),
                q2=negated_existence_question(f"{distractor} {subject}"),
                a1="No",
                a2="Yes",
                metadata={
                    **_negation_metadata(fact, subject, original_subject),
                    "distractor_strategy": "absent_high_contrast_color_negation",
                    "negated_question_answer": "Yes",
                    "ambiguity": {
                        "multiple_same_subject": context.object_count(fact, subject) > 1,
                        "multiple_same_object": False,
                        "uses_existential_form": True,
                    },
                },
            )
        return _make_pair(
            fact,
            failure_type="negation_discourse",
            operator="attribute_negation",
            changed_factor={"slot": "polarity", "from": "positive", "to": "negative"},
            q1=attribute_existence_question(subject, attribute),
            q2=negated_existence_question(f"{attribute} {subject}"),
            metadata={
                **_negation_metadata(fact, subject, original_subject),
                "negated_question_answer": "No",
                "ambiguity": {
                    "multiple_same_subject": context.object_count(fact, subject) > 1,
                    "multiple_same_object": False,
                    "uses_existential_form": True,
                },
            },
        )
    if (
        fact.fact_type == "spatial_relation"
        and fact.object is not None
        and fact.relation in NEGATABLE_SPATIAL_RELATIONS
    ):
        if not is_coco_instance_source(fact.source_dataset):
            context.log_skip(
                fact,
                "negation_discourse",
                "gqa_spatial_disabled"
                if is_gqa_source(fact.source_dataset)
                else "unsupported_spatial_relation_for_coco",
                metadata={"source_dataset": fact.source_dataset},
            )
            return None
        if fact.metadata.get("relation_source") != "coco_bbox_heuristic":
            context.log_skip(
                fact,
                "negation_discourse",
                "unsupported_spatial_relation_for_coco",
                metadata={"relation_source": fact.metadata.get("relation_source")},
            )
            return None
        if fact.relation in SUBJECTIVE_SPATIAL_RELATIONS:
            context.log_skip(
                fact,
                "negation_discourse",
                "relation_too_subjective",
                metadata={"relation": fact.relation},
            )
            return None
        if context.has_mirror_or_reflection(fact):
            context.log_skip(fact, "negation_discourse", "mirror_or_reflection")
            return None
        original_object = normalize_object_name(fact.object["name"])
        object_name = canonicalize_object_name(original_object)
        if subject == object_name:
            return None
        if fact.relation in FRONT_BEHIND_RELATIONS and not _front_behind_is_explicit(fact):
            context.log_skip(
                fact,
                "negation_discourse",
                "unsupported_front_behind_inference",
                metadata={"relation": fact.relation},
            )
            return None
        margin = _spatial_margin_status(fact)
        if not margin["margin_passed"]:
            context.log_skip(
                fact,
                "negation_discourse",
                str(margin["skip_reason"]),
                metadata={"spatial": margin},
            )
            return None
        replacement = SPATIAL_SWAPS.get(fact.relation)
        if _prefer_absent_negation(fact) and replacement is not None:
            if replacement in context.relations_for(fact):
                context.log_skip(
                    fact,
                    "negation_discourse",
                    "global_negative_relation_not_verified",
                    candidate_question=spatial_existence_question(subject, replacement, object_name),
                    metadata={"relation": replacement},
                )
                return None
            return _make_pair(
                fact,
                failure_type="negation_discourse",
                operator="absent_spatial_relation_negation",
                changed_factor={
                    "slot": "polarity",
                    "from": "affirmative_absent",
                    "to": "negated_absent",
                },
                q1=spatial_existence_question(subject, replacement, object_name),
                q2=negated_spatial_existence_question(subject, replacement, object_name),
                a1="No",
                a2="Yes",
                metadata={
                    **_negation_metadata(fact, subject, original_subject),
                    "canonical_object": object_name,
                    "original_object": original_object,
                    "spatial_frame": "image_plane_viewer_perspective",
                    "spatial": {
                        **margin,
                        "relation_confidence": fact.confidence,
                        "coordinate_frame": "image_plane",
                        "global_negative_relation_verified": True,
                    },
                    "ambiguity": _ambiguity_metadata(context, fact, subject, object_name),
                    "negated_question_answer": "Yes",
                },
            )
        return _make_pair(
            fact,
            failure_type="negation_discourse",
            operator="spatial_relation_negation",
            changed_factor={"slot": "polarity", "from": "positive", "to": "negative"},
            q1=spatial_existence_question(subject, fact.relation, object_name),
            q2=negated_spatial_existence_question(subject, fact.relation, object_name),
            metadata={
                **_negation_metadata(fact, subject, original_subject),
                "canonical_object": object_name,
                "original_object": original_object,
                "spatial_frame": "image_plane_viewer_perspective",
                "spatial": {
                    **margin,
                    "relation_confidence": fact.confidence,
                    "coordinate_frame": "image_plane",
                    "global_negative_relation_verified": True,
                },
                "ambiguity": _ambiguity_metadata(context, fact, subject, object_name),
                "negated_question_answer": "No",
            },
        )
    return None


OPERATOR_REGISTRY = {
    "object_existence": generate_object_existence_pair,
    "attribute_swap": generate_attribute_swap_pair,
    "spatial_relation": generate_spatial_relation_pair,
    "counting_comparison": generate_counting_comparison_pair,
    "negation_discourse": generate_negation_discourse_pair,
}


def _make_pair(
    fact: UniversalFact,
    failure_type: str,
    operator: str,
    changed_factor: Dict[str, Any],
    q1: str,
    q2: str,
    a1: str = "Yes",
    a2: str = "No",
    metadata: Optional[Dict[str, Any]] = None,
) -> GeneratedPair:
    digest_input = "\n".join([fact.source_dataset, fact.image_id, failure_type, q1, q2])
    digest = hashlib.sha1(digest_input.encode("utf-8")).hexdigest()[:16]
    pair = GeneratedPair(
        pair_id=f"week2_{failure_type}_{digest}",
        image_id=fact.image_id,
        image_path=fact.image_path,
        source_dataset=fact.source_dataset,
        failure_type=failure_type,
        changed_factor=changed_factor,
        q1=q1,
        a1=a1,
        q2=q2,
        a2=a2,
        source_fact_ids=[fact.fact_id],
        verification=dict(UNVERIFIED),
        metadata={
            "source": "typed_operator_generation",
            "operator": operator,
            "split_purpose": "failure_mining",
            "source_fact_type": fact.fact_type,
            "source_fact_confidence": fact.confidence,
            **(metadata or {}),
        },
    )
    pair.validate()
    return pair


def _subject_key(fact: UniversalFact) -> str:
    if fact.subject is None:
        return ""
    return canonicalize_object_name(fact.subject.get("name", ""))


def _semantic_group(name: str) -> Optional[str]:
    canonical = canonicalize_object_name(name)
    return SEMANTIC_GROUPS.get(canonical)


def _is_risky_object_pair(first: str, second: str) -> bool:
    return (
        frozenset((canonicalize_object_name(first), canonicalize_object_name(second))) in RISKY_OBJECT_PAIRS
    )


def _choose_object_distractor(
    object_name: str,
    image_objects: Set[str],
    context: GenerationContext,
    rng: random.Random,
) -> Optional[str]:
    safe_candidates = _safe_object_distractors(object_name, image_objects, context)
    return rng.choice(safe_candidates) if safe_candidates else None


def _safe_object_distractors(
    object_name: str,
    image_objects: Set[str],
    context: GenerationContext,
) -> List[str]:
    canonical_name = canonicalize_object_name(object_name)
    cached = context.object_distractor_cache.get(canonical_name)
    if cached is None:
        source_group = _semantic_group(canonical_name)
        if source_group is None:
            cached = ()
        else:
            cached = tuple(
                candidate
                for candidate in sorted(context.object_vocabulary)
                if candidate != canonical_name
                and candidate in SEMANTIC_GROUPS
                and _semantic_group(candidate) == source_group
                and not _is_risky_object_pair(canonical_name, candidate)
                and context.conditional_cooccurrence(canonical_name, candidate) <= MAX_DISTRACTOR_COOCCURRENCE
            )
        context.object_distractor_cache[canonical_name] = cached
    return [candidate for candidate in cached if candidate not in image_objects]


def _attribute_distractors(
    attribute: str,
    known_attributes: Set[str],
    fact: Optional[UniversalFact] = None,
    context: Optional[GenerationContext] = None,
    object_name: Optional[str] = None,
) -> List[str]:
    candidates = []
    normalized_known = {normalize_attribute(item) for item in known_attributes}
    for color in KNOWN_COLORS:
        if color == attribute:
            continue
        if frozenset((attribute, color)) in LOW_CONTRAST_COLOR_PAIRS:
            continue
        confusable = _confusable_attributes(color)
        present_confusables = sorted(confusable & normalized_known)
        if present_confusables:
            if fact is not None and context is not None and object_name is not None:
                context.log_skip(
                    fact,
                    "attribute_swap",
                    "confusable_attribute_present",
                    candidate_question=attribute_existence_question(object_name, color),
                    metadata={
                        "object": object_name,
                        "positive_attribute": attribute,
                        "negative_attribute": color,
                        "confusable_attributes_checked": sorted(confusable),
                        "confusable_attributes_present": present_confusables,
                    },
                )
            continue
        candidates.append(color)
    return candidates


def _confusable_attributes(attribute: str) -> Set[str]:
    normalized = normalize_attribute(attribute)
    raw_group = COLOR_CONFUSION_GROUPS.get(normalized, {normalized})
    return {normalize_attribute(item) for item in raw_group}


def _sample_false_count(true_count: int, rng: random.Random) -> Optional[int]:
    lower_bound = _count_delta_lower_bound(true_count)
    valid_deltas = [delta for delta in range(lower_bound, COUNT_DELTA_RANGE[1] + 1) if delta != 0]
    if not valid_deltas:
        return None
    return true_count + rng.choice(valid_deltas)


def _count_delta_lower_bound(true_count: int) -> int:
    return max(COUNT_DELTA_RANGE[0], -true_count)


def _count_source_captions(fact: UniversalFact) -> List[str]:
    captions = []
    for vote in fact.metadata.get("count_votes", []):
        caption = vote.get("caption")
        if isinstance(caption, str) and caption not in captions:
            captions.append(caption)
    if captions:
        return captions
    for vote in fact.metadata.get("parsing", {}).get("caption_votes", []):
        caption = vote.get("caption")
        if isinstance(caption, str) and caption not in captions:
            captions.append(caption)
    return captions


def _prefer_absent_negation(fact: UniversalFact) -> bool:
    digest = hashlib.sha1(fact.fact_id.encode("utf-8")).hexdigest()
    return int(digest[:2], 16) % 2 == 0


def _front_behind_is_explicit(fact: UniversalFact) -> bool:
    relation_source = str(fact.metadata.get("relation_source", ""))
    if relation_source == "coco_bbox_heuristic":
        return False
    original = str(fact.metadata.get("original_relation", "")).lower()
    return bool(re_search_front_behind(original) or fact.relation in FRONT_BEHIND_RELATIONS)


def re_search_front_behind(text: str) -> bool:
    return any(phrase in text for phrase in ("in front of", "behind", "in back of"))


def _spatial_margin_status(fact: UniversalFact) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "relation_confidence": fact.confidence,
        "dx_norm": None,
        "dy_norm": None,
        "margin_passed": True,
        "skip_reason": None,
    }
    if fact.metadata.get("relation_source") != "coco_bbox_heuristic":
        return result

    metadata = fact.metadata.get("source_relation_metadata", {})
    subject_bbox = metadata.get("subject_bbox")
    object_bbox = metadata.get("object_bbox")
    width = metadata.get("image_width") or fact.metadata.get("image_width")
    height = metadata.get("image_height") or fact.metadata.get("image_height")
    if not (
        _valid_bbox(subject_bbox)
        and _valid_bbox(object_bbox)
        and isinstance(width, (int, float))
        and isinstance(height, (int, float))
        and width > 0
        and height > 0
    ):
        result.update(
            {
                "margin_passed": False,
                "skip_reason": "unsupported_coordinate_metadata",
            }
        )
        return result

    subject_center = _bbox_center(subject_bbox)
    object_center = _bbox_center(object_bbox)
    dx_norm = (object_center[0] - subject_center[0]) / float(width)
    dy_norm = (object_center[1] - subject_center[1]) / float(height)
    result["dx_norm"] = round(dx_norm, 4)
    result["dy_norm"] = round(dy_norm, 4)
    if fact.relation in {"left_of", "right_of"} and abs(dx_norm) < HORIZONTAL_MARGIN_THRESHOLD:
        result.update({"margin_passed": False, "skip_reason": "low_horizontal_margin"})
    elif fact.relation in {"above", "below"} and abs(dy_norm) < VERTICAL_MARGIN_THRESHOLD:
        result.update({"margin_passed": False, "skip_reason": "low_vertical_margin"})
    return result


def _valid_bbox(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 4
        and all(isinstance(item, (int, float)) for item in value)
        and value[2] > 0
        and value[3] > 0
    )


def _bbox_center(bbox: List[float]) -> Tuple[float, float]:
    return bbox[0] + bbox[2] / 2.0, bbox[1] + bbox[3] / 2.0


def _ambiguity_metadata(
    context: GenerationContext,
    fact: UniversalFact,
    subject: str,
    object_name: str,
) -> Dict[str, Any]:
    return {
        "multiple_same_subject": context.object_count(fact, subject) > 1,
        "multiple_same_object": context.object_count(fact, object_name) > 1,
        "uses_existential_form": True,
    }


def _source_reliability(fact: UniversalFact) -> str:
    if fact.metadata.get("count_reliability"):
        return str(fact.metadata["count_reliability"])
    if fact.metadata.get("relation_source") == "coco_bbox_heuristic":
        return "weak_bbox_derived"
    if is_coco_instance_source(fact.source_dataset) and fact.confidence == 1.0:
        return "high_instance_annotation"
    if is_coco_caption_source(fact.source_dataset):
        return "human_caption_derived"
    if is_gqa_source(fact.source_dataset):
        return "heuristic_scene_graph_derived"
    return "unknown_requires_audit"


def _negation_metadata(fact: UniversalFact, canonical_subject: str, original_subject: str) -> Dict[str, Any]:
    return {
        "source_reliability": _source_reliability(fact),
        "generation_risk": "medium_negation_requires_audit",
        "canonical_subject": canonical_subject,
        "original_subject": original_subject,
        "canonical_object": None,
        "original_object": None,
        "distractor_strategy": "polarity_negation",
        "used_alias_closure": True,
        "skipped_reason": None,
    }


def _require_string(value: Any, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
