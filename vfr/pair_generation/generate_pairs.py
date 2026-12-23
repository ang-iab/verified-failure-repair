"""Generate and select typed minimal pairs from universal facts."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import random
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from vfr.annotation_converters.normalize import (
    canonicalize_object_name,
    normalize_attribute,
)
from vfr.fact_extraction.schema import UniversalFact
from vfr.pair_generation.operators import (
    ALLOWED_FAILURE_TYPES,
    GeneratedPair,
    GenerationContext,
    OPERATOR_REGISTRY,
)
from vfr.source_datasets import COCO_VAL2017_INSTANCES_FILENAME


DEFAULT_FAILURE_TYPE_ORDER = (
    "object_existence",
    "attribute_swap",
    "spatial_relation",
    "counting_comparison",
    "negation_discourse",
)


def generate_pairs(
    facts: Iterable[UniversalFact],
    failure_types: Optional[Sequence[str]] = None,
    max_candidates: Optional[int] = None,
    max_per_type: Optional[int] = None,
    balance_by_type: bool = False,
    seed: int = 42,
    allowed_failure_types_by_fact: Optional[Mapping[Tuple[str, str], Set[str]]] = None,
    source_roles_by_fact: Optional[Mapping[Tuple[str, str], str]] = None,
    skip_records: Optional[List[Dict[str, Any]]] = None,
    coco_instance_counts: Optional[Mapping[str, Mapping[str, int]]] = None,
    coco_categories: Optional[Mapping[str, str]] = None,
    coco_instance_verifier: str = COCO_VAL2017_INSTANCES_FILENAME,
    target_counts: Optional[Mapping[str, int]] = None,
    excluded_pair_ids: Optional[Set[str]] = None,
    variants_per_fact: Optional[Mapping[str, int]] = None,
    default_source_role: Optional[str] = None,
) -> List[GeneratedPair]:
    fact_list = list(facts)
    for fact in fact_list:
        fact.validate()
    selected_types = list(failure_types or DEFAULT_FAILURE_TYPE_ORDER)
    _validate_options(
        selected_types,
        max_candidates,
        max_per_type,
        target_counts,
        variants_per_fact,
    )

    context = build_generation_context(
        fact_list,
        coco_instance_counts=coco_instance_counts,
        coco_categories=coco_categories,
        coco_instance_verifier=coco_instance_verifier,
    )
    rng = random.Random(seed)
    shuffled_facts = list(fact_list)
    rng.shuffle(shuffled_facts)
    pools: Dict[str, List[GeneratedPair]] = {name: [] for name in selected_types}
    pool_limits = {
        failure_type: _effective_type_limit(failure_type, max_per_type, target_counts)
        for failure_type in selected_types
    }
    dedupe: Dict[Tuple[str, str, str, str, str, str], GeneratedPair] = {}

    for fact in shuffled_facts:
        identity = fact_identity(fact)
        allowed_types = (
            allowed_failure_types_by_fact.get(identity, set())
            if allowed_failure_types_by_fact is not None
            else None
        )
        for failure_type in selected_types:
            type_limit = pool_limits[failure_type]
            if type_limit is not None and len(pools[failure_type]) >= type_limit:
                continue
            if allowed_types is not None and failure_type not in allowed_types:
                continue
            variant_limit = variants_per_fact.get(failure_type, 1) if variants_per_fact is not None else 1
            fact_signatures = set()
            for candidate_rng in _candidate_rngs(rng, variant_limit):
                if type_limit is not None and len(pools[failure_type]) >= type_limit:
                    break
                pair = OPERATOR_REGISTRY[failure_type](fact, context, candidate_rng)
                if pair is None:
                    break
                signature = candidate_signature(pair)
                if signature in fact_signatures:
                    continue
                fact_signatures.add(signature)
                if excluded_pair_ids is not None and pair.pair_id in excluded_pair_ids:
                    continue
                source_role = (
                    source_roles_by_fact.get(identity, "unassigned")
                    if source_roles_by_fact is not None
                    else default_source_role
                )
                if source_role is not None:
                    pair.metadata["generation_source_role"] = source_role
                    pair.metadata["source_policy_enforced"] = True
                existing = dedupe.get(signature)
                if existing is not None:
                    for source_fact_id in pair.source_fact_ids:
                        if source_fact_id not in existing.source_fact_ids:
                            existing.source_fact_ids.append(source_fact_id)
                    continue
                dedupe[signature] = pair
                pools[failure_type].append(pair)
                if len(fact_signatures) >= variant_limit:
                    break

    for failure_type in selected_types:
        rng.shuffle(pools[failure_type])

    if balance_by_type:
        selected = _round_robin(pools, selected_types, max_candidates)
    else:
        selected = [pair for name in selected_types for pair in pools[name]]
        rng.shuffle(selected)
        if max_candidates is not None:
            selected = selected[:max_candidates]

    for pair in selected:
        pair.source_fact_ids.sort()
        pair.validate()
    if skip_records is not None:
        skip_records.extend(context.skipped_candidates)
    return selected


def fact_identity(fact: UniversalFact) -> Tuple[str, str]:
    """Return the stable key used to route a fact to generation operators."""
    return fact.source_dataset, fact.fact_id


def build_generation_context(
    facts: Iterable[UniversalFact],
    coco_instance_counts: Optional[Mapping[str, Mapping[str, int]]] = None,
    coco_categories: Optional[Mapping[str, str]] = None,
    coco_instance_verifier: str = COCO_VAL2017_INSTANCES_FILENAME,
) -> GenerationContext:
    image_objects = defaultdict(set)
    image_object_counts = defaultdict(Counter)
    entity_attributes = defaultdict(set)
    entity_relations = defaultdict(set)
    mirror_images = set()
    for fact in facts:
        image_key = (fact.source_dataset, fact.image_id)
        if fact.fact_type == "object_existence" and fact.subject is not None:
            canonical = canonicalize_object_name(fact.subject["name"])
            image_objects[image_key].add(canonical)
            image_object_counts[image_key][canonical] += 1
        if fact.fact_type == "attribute" and fact.subject is not None and fact.attribute:
            subject_key = canonicalize_object_name(fact.subject["name"])
            entity_attributes[(fact.source_dataset, fact.image_id, subject_key)].add(
                normalize_attribute(fact.attribute)
            )
        if (
            fact.fact_type == "spatial_relation"
            and fact.subject is not None
            and fact.object is not None
            and fact.relation is not None
        ):
            relation_key = (
                fact.source_dataset,
                fact.image_id,
                canonicalize_object_name(fact.subject["name"]),
                canonicalize_object_name(fact.object["name"]),
            )
            entity_relations[relation_key].add(fact.relation)
        if fact.metadata.get("mirror_or_reflection_present") or (
            fact.fact_type == "caption"
            and re.search(
                r"\b(?:mirror|reflection|reflected|reflecting)\b",
                str(fact.metadata.get("caption", "")),
                re.IGNORECASE,
            )
        ):
            mirror_images.add(image_key)

    object_image_counts = Counter()
    object_cooccurrence = Counter()
    for objects in image_objects.values():
        for name in objects:
            object_image_counts[name] += 1
        for first, second in combinations(sorted(objects), 2):
            object_cooccurrence[(first, second)] += 1

    return GenerationContext(
        image_objects=dict(image_objects),
        image_object_counts={key: dict(counts) for key, counts in image_object_counts.items()},
        entity_attributes=dict(entity_attributes),
        entity_relations=dict(entity_relations),
        object_vocabulary=set(object_image_counts),
        object_image_counts=dict(object_image_counts),
        object_cooccurrence=dict(object_cooccurrence),
        mirror_images=mirror_images,
        coco_instance_counts={
            str(image_id): {canonicalize_object_name(name): int(count) for name, count in counts.items()}
            for image_id, counts in (coco_instance_counts or {}).items()
        },
        coco_categories={
            canonicalize_object_name(name): str(category)
            for name, category in (coco_categories or {}).items()
        },
        coco_instance_verifier=coco_instance_verifier,
    )


def candidate_signature(
    pair: GeneratedPair,
) -> Tuple[str, str, str, str, str, str]:
    canonical_subject = str(pair.metadata.get("canonical_subject") or "")
    canonical_object = str(pair.metadata.get("canonical_object") or "")
    return (
        pair.source_dataset,
        pair.image_id,
        pair.failure_type,
        canonical_subject,
        canonical_object,
        pair.q1 + "\n" + pair.q2,
    )


def _round_robin(
    pools: Dict[str, List[GeneratedPair]],
    failure_types: Sequence[str],
    limit: Optional[int],
) -> List[GeneratedPair]:
    selected = []
    positions = {name: 0 for name in failure_types}
    while limit is None or len(selected) < limit:
        added = False
        for name in failure_types:
            position = positions[name]
            if position >= len(pools[name]):
                continue
            selected.append(pools[name][position])
            positions[name] += 1
            added = True
            if limit is not None and len(selected) >= limit:
                break
        if not added:
            break
    return selected


def _validate_options(
    failure_types: Sequence[str],
    max_candidates: Optional[int],
    max_per_type: Optional[int],
    target_counts: Optional[Mapping[str, int]],
    variants_per_fact: Optional[Mapping[str, int]],
) -> None:
    if not failure_types:
        raise ValueError("at least one failure type is required")
    unknown = sorted(set(failure_types) - ALLOWED_FAILURE_TYPES)
    if unknown:
        raise ValueError(f"unsupported failure types: {unknown}")
    if len(set(failure_types)) != len(failure_types):
        raise ValueError("failure types must not contain duplicates")
    for name, value in (
        ("max_candidates", max_candidates),
        ("max_per_type", max_per_type),
    ):
        if value is not None and value < 0:
            raise ValueError(f"{name} must be non-negative")
    if target_counts is not None:
        unknown_targets = sorted(set(target_counts) - set(failure_types))
        if unknown_targets:
            raise ValueError(f"target counts specified for unselected failure types: {unknown_targets}")
        for failure_type, target in target_counts.items():
            if isinstance(target, bool) or not isinstance(target, int) or target < 0:
                raise ValueError(f"target count for {failure_type} must be a non-negative int")
    if variants_per_fact is not None:
        unknown_variant_types = sorted(set(variants_per_fact) - set(failure_types))
        if unknown_variant_types:
            raise ValueError(
                f"variant counts specified for unselected failure types: {unknown_variant_types}"
            )
        for failure_type, count in variants_per_fact.items():
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                raise ValueError(f"variant count for {failure_type} must be a positive int")


class _IndexedChoice:
    """Duck-typed RNG used to enumerate each operator choice deterministically."""

    def __init__(self, index: int):
        self.index = index

    def choice(self, values):
        return values[self.index % len(values)]


def _candidate_rngs(rng: random.Random, variant_limit: int):
    if variant_limit == 1:
        return (rng,)
    return (rng, *(_IndexedChoice(index) for index in range(variant_limit)))


def _effective_type_limit(
    failure_type: str,
    max_per_type: Optional[int],
    target_counts: Optional[Mapping[str, int]],
) -> Optional[int]:
    limits = []
    if max_per_type is not None:
        limits.append(max_per_type)
    if target_counts is not None and failure_type in target_counts:
        limits.append(target_counts[failure_type])
    return min(limits) if limits else None
