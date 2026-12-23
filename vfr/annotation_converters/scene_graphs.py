from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


MAX_RELATION_SENTENCES = 8
COLLAPSE_MIRRORS = False

LEFT_RELATION = "to the left of"
RIGHT_RELATION = "to the right of"

# Used only to prioritize subjects with semantic relations before subjects that
# contain exclusively spatial edges. Spatial edges are never dropped for type.
SPATIAL_RELATIONS = {
    LEFT_RELATION,
    RIGHT_RELATION,
    "above",
    "below",
    "behind",
    "in front of",
    "inside",
    "near",
    "next to",
    "on",
    "on the side of",
    "on top of",
    "under",
}

# These predicates already behave like finite verbs and should not receive an
# additional "is" prefix. Most GQA predicates read naturally as "is <predicate>".
DIRECT_VERB_RELATIONS = {"contains", "has"}

KNOWN_PLURAL_NOUNS = {
    "children",
    "feet",
    "glasses",
    "men",
    "people",
    "shorts",
    "socks",
    "teeth",
    "women",
}

KNOWN_UNCOUNTABLE_NOUNS = {
    "air",
    "food",
    "furniture",
    "grass",
    "snow",
    "water",
}


def clean_text(value: Any) -> str:
    """Normalize whitespace while preserving the original words."""
    return " ".join(str(value or "").strip().split())


def object_phrase(obj: Dict[str, Any]) -> str:
    """Join non-empty attributes and the object name into one phrase."""
    parts = [clean_text(item) for item in obj.get("attributes", [])]
    parts.append(clean_text(obj.get("name", "")))
    return " ".join(part for part in parts if part).strip()


def object_sort_key(object_id: str) -> Tuple[int, Any]:
    """Sort numeric GQA IDs numerically and fall back to lexical ordering."""
    try:
        return (0, int(object_id))
    except (TypeError, ValueError):
        return (1, str(object_id))


def unique_preserving_order(values: Iterable[str]) -> List[str]:
    seen: Set[str] = set()
    result: List[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def indefinite_phrase(phrase: str) -> str:
    """Add simple a/an handling for inventory entries."""
    lowered = phrase.lower()
    if lowered.startswith(("a ", "an ", "the ")):
        return phrase
    head_noun = lowered.rsplit(" ", 1)[-1]
    if is_plural_phrase(phrase) or head_noun in KNOWN_UNCOUNTABLE_NOUNS:
        return phrase
    article = "an" if phrase[:1].lower() in "aeiou" else "a"
    return f"{article} {phrase}"


def definite_phrase(phrase: str) -> str:
    lowered = phrase.lower()
    if lowered.startswith("the "):
        return phrase
    return f"the {phrase}"


def natural_list(items: Sequence[str]) -> str:
    """Format a deterministic English list with a final conjunction."""
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def is_plural_phrase(phrase: str) -> bool:
    head_noun = phrase.lower().rsplit(" ", 1)[-1]
    return head_noun in KNOWN_PLURAL_NOUNS or (
        head_noun.endswith("s") and not head_noun.endswith(("ss", "us", "is"))
    )


def inventory_sentence(phrases: Sequence[str]) -> str:
    if not phrases:
        return "The scene contains no annotated objects."
    entries = [indefinite_phrase(phrase) for phrase in phrases]
    return f"The scene contains {natural_list(entries)}."


def mirror_key(subject_id: str, predicate: str, target_id: str) -> Optional[Tuple[str, str]]:
    """Return a canonical left-object/right-object key for mirror edges."""
    if predicate == LEFT_RELATION:
        return (subject_id, target_id)
    if predicate == RIGHT_RELATION:
        return (target_id, subject_id)
    return None


def collect_relations(
    objects: Dict[str, Dict[str, Any]], collapse_mirrors: bool
) -> Dict[str, List[Tuple[str, str]]]:
    """Resolve target IDs and optionally collapse reciprocal left/right facts."""
    resolved: Dict[str, List[Tuple[str, str]]] = {}
    emitted_mirrors: Set[Tuple[str, str]] = set()

    for subject_id in sorted(objects, key=object_sort_key):
        subject = objects[subject_id]
        subject_edges: List[Tuple[str, str]] = []
        seen_edges: Set[Tuple[str, str]] = set()

        relations = subject.get("relations", [])
        if not isinstance(relations, list):
            continue

        for relation in relations:
            if not isinstance(relation, dict):
                continue
            predicate = clean_text(relation.get("name", ""))
            target_id = str(relation.get("object", ""))
            target = objects.get(target_id)
            if not predicate or target is None:
                continue

            target_phrase = object_phrase(target)
            if not target_phrase:
                continue

            if collapse_mirrors:
                key = mirror_key(subject_id, predicate, target_id)
                if key is not None:
                    if key in emitted_mirrors:
                        continue
                    emitted_mirrors.add(key)

            edge = (predicate, target_phrase)
            if edge not in seen_edges:
                seen_edges.add(edge)
                subject_edges.append(edge)

        if subject_edges:
            resolved[subject_id] = subject_edges

    return resolved


def group_by_predicate(edges: Sequence[Tuple[str, str]]) -> List[Tuple[str, List[str]]]:
    """Group all targets of a predicate while preserving first-seen order."""
    grouped: "OrderedDict[str, List[str]]" = OrderedDict()
    for predicate, target_phrase in edges:
        targets = grouped.setdefault(predicate, [])
        if target_phrase not in targets:
            targets.append(target_phrase)
    return list(grouped.items())


def relation_clause(predicate: str, targets: Sequence[str], plural_subject: bool) -> str:
    target_text = natural_list([definite_phrase(target) for target in targets])
    if predicate in DIRECT_VERB_RELATIONS:
        if plural_subject:
            predicate = {"has": "have", "contains": "contain"}.get(predicate, predicate)
        return f"{predicate} {target_text}"
    copula = "are" if plural_subject else "is"
    return f"{copula} {predicate} {target_text}"


def subject_sentence(subject_phrase: str, edges: Sequence[Tuple[str, str]]) -> str:
    plural_subject = is_plural_phrase(subject_phrase)
    clauses = [
        relation_clause(predicate, targets, plural_subject)
        for predicate, targets in group_by_predicate(edges)
    ]
    subject_text = definite_phrase(subject_phrase)
    subject_text = subject_text[:1].upper() + subject_text[1:]
    return f"{subject_text} {natural_list(clauses)}."


def relation_subject_order(
    objects: Dict[str, Dict[str, Any]],
    relations_by_subject: Dict[str, List[Tuple[str, str]]],
) -> List[str]:
    """Prefer semantic subjects, then subjects with more relation edges."""
    source_order = {object_id: index for index, object_id in enumerate(sorted(objects, key=object_sort_key))}

    def rank(subject_id: str) -> Tuple[int, int, int]:
        edges = relations_by_subject[subject_id]
        has_semantic = any(predicate not in SPATIAL_RELATIONS for predicate, _ in edges)
        return (0 if has_semantic else 1, -len(edges), source_order[subject_id])

    return sorted(relations_by_subject, key=rank)


def caption_scene_graph(
    graph: Dict[str, Any],
    max_relation_sentences: Optional[int] = MAX_RELATION_SENTENCES,
    collapse_mirrors: bool = COLLAPSE_MIRRORS,
) -> Dict[str, Any]:
    """Create an inventory plus optionally capped relation-subject sentences."""
    objects = graph.get("objects", {})
    if not isinstance(objects, dict):
        objects = {}

    object_ids = sorted(objects, key=object_sort_key)
    phrase_by_id = {object_id: object_phrase(objects[object_id]) for object_id in object_ids}
    inventory = unique_preserving_order(phrase_by_id[object_id] for object_id in object_ids)

    sentences = [inventory_sentence(inventory)]
    if max_relation_sentences is None or max_relation_sentences > 0:
        relations_by_subject = collect_relations(objects, collapse_mirrors)
        seen_relation_sentences: Set[str] = set()
        for subject_id in relation_subject_order(objects, relations_by_subject):
            subject_phrase = phrase_by_id.get(subject_id, "")
            if subject_phrase:
                sentence = subject_sentence(subject_phrase, relations_by_subject[subject_id])
                if sentence not in seen_relation_sentences:
                    seen_relation_sentences.add(sentence)
                    sentences.append(sentence)
                    if (
                        max_relation_sentences is not None
                        and len(seen_relation_sentences) >= max_relation_sentences
                    ):
                        break

    return {
        "width": graph.get("width"),
        "height": graph.get("height"),
        "caption": " ".join(sentences),
        "objects": inventory,
    }


def convert_scene_graphs(
    scene_graphs: Dict[str, Dict[str, Any]],
    max_relation_sentences: Optional[int],
    collapse_mirrors: bool,
    image_paths: Optional[Dict[str, Path]] = None,
    limit: Optional[int] = None,
) -> Tuple[Dict[str, Dict[str, Any]], int]:
    output: Dict[str, Dict[str, Any]] = {}
    total_objects = 0
    image_ids = sorted(scene_graphs, key=object_sort_key)
    if image_paths is not None:
        image_ids = [image_id for image_id in image_ids if image_id in image_paths]
    if limit is not None:
        image_ids = image_ids[:limit]
    for image_id in image_ids:
        graph = scene_graphs[image_id]
        objects = graph.get("objects", {})
        if isinstance(objects, dict):
            total_objects += len(objects)
        output_entry = caption_scene_graph(
            graph,
            max_relation_sentences=max_relation_sentences,
            collapse_mirrors=collapse_mirrors,
        )
        if image_paths is not None:
            output_entry["image_path"] = str(image_paths[image_id])
        output[image_id] = output_entry
    return output, total_objects
