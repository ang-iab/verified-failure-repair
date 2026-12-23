"""Convert generated GQA scene captions into universal annotations."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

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
    GQA_SOURCES,
    GQA_VAL,
    require_source_family,
)


SOURCE_DATASET = GQA_VAL
SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})

# Only leading basic color words are extracted. Other modifiers remain in the
# object name rather than being guessed as attributes.
COLOR_ATTRIBUTES = {
    "black",
    "blue",
    "brown",
    "gray",
    "green",
    "orange",
    "pink",
    "purple",
    "red",
    "white",
    "yellow",
}

RELATION_CONFIDENCE = 0.6
SPATIAL_RELATION_PREFIXES = tuple(
    sorted(
        {
            "to the left of",
            "to the right of",
            "in front of",
            "on top of",
            "next to",
            "beneath",
            "beside",
            "behind",
            "inside",
            "above",
            "below",
            "under",
            "near",
            "on",
            "in",
        },
        key=len,
        reverse=True,
    )
)
COPULA_PATTERN = re.compile(r"\b(?:is|are)\s+", re.IGNORECASE)


@dataclass(frozen=True)
class GqaConversionStats:
    input_images: int
    available_image_files: int
    selected_images: int
    skipped_missing_images: int
    skipped_by_limit: int

    def to_dict(self) -> Dict[str, int]:
        return {
            "input_images": self.input_images,
            "available_image_files": self.available_image_files,
            "selected_images": self.selected_images,
            "skipped_missing_images": self.skipped_missing_images,
            "skipped_by_limit": self.skipped_by_limit,
        }


def scan_gqa_image_paths(image_root: Path) -> Dict[str, Path]:
    """Index supported image files by stem while preserving their real paths."""
    root = Path(image_root)
    if not root.is_dir():
        raise ValueError(f"GQA image root is not a directory: {root}")
    image_paths: Dict[str, Path] = {}
    for path in sorted(root.iterdir(), key=lambda item: item.name):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        image_id = path.stem
        previous = image_paths.get(image_id)
        if previous is not None:
            raise ValueError(
                f"multiple GQA image files resolve to image ID {image_id!r}: {previous} and {path}"
            )
        image_paths[image_id] = path
    return image_paths


def split_gqa_object_phrase(phrase: str) -> Tuple[str, List[str]]:
    original = normalize_object_name(phrase)
    tokens = original.split()
    if len(tokens) > 1 and tokens[0] in COLOR_ATTRIBUTES:
        return " ".join(tokens[1:]), [normalize_attribute(tokens[0])]
    return original, []


def extract_gqa_caption_relations(caption: str, objects: List[UniversalObject]) -> List[UniversalRelation]:
    """Extract conservative spatial relations from grouped GQA caption clauses.

    Generated captions group several targets under one predicate. Each sentence is
    split at ``is``/``are`` boundaries, then recognized spatial clauses are resolved
    against the known object phrases. Exact duplicate and self-relations are omitted.
    """
    phrase_objects = _object_phrase_index(objects)
    relations: List[UniversalRelation] = []
    seen = set()

    for sentence in re.split(r"(?<=[.!?])\s+", caption):
        sentence = sentence.strip()
        if not sentence or sentence.lower().startswith("the scene contains"):
            continue
        copulas = list(COPULA_PATTERN.finditer(sentence))
        if not copulas:
            continue

        subject_phrase = re.sub(r"^the\s+", "", sentence[: copulas[0].start()], flags=re.I).strip()
        subject = phrase_objects.get(normalize_object_name(subject_phrase))
        if subject is None:
            continue

        for clause_index, copula in enumerate(copulas):
            clause_end = (
                copulas[clause_index + 1].start() if clause_index + 1 < len(copulas) else len(sentence)
            )
            clause = sentence[copula.end() : clause_end].strip(" ,.")
            relation_text, target_text = _split_spatial_clause(clause)
            if relation_text is None:
                continue

            relation_name = normalize_relation(relation_text)
            for target_phrase, target in _resolve_target_objects(target_text, phrase_objects):
                key = (subject.object_id, target.object_id, relation_name)
                if subject.object_id == target.object_id or key in seen:
                    continue
                seen.add(key)
                relation = UniversalRelation(
                    subject_id=subject.object_id,
                    object_id=target.object_id,
                    subject_name=subject.name,
                    object_name=target.name,
                    relation=relation_name,
                    source="gqa_caption_regex",
                    confidence=RELATION_CONFIDENCE,
                    metadata={
                        "relation_source": "gqa_caption_regex",
                        "subject_phrase": subject_phrase,
                        "object_phrase": target_phrase,
                        "source_clause": clause,
                    },
                )
                relation.validate()
                relations.append(relation)

    return relations


def convert_gqa_entry(
    image_id: str,
    entry: Dict[str, Any],
    image_root: Optional[Path] = None,
    source_dataset: str = SOURCE_DATASET,
    image_path: Optional[Path] = None,
) -> UniversalAnnotation:
    require_source_family(source_dataset, GQA_SOURCES, "GQA")
    resolved_image_path = _resolve_image_path(image_id, entry, image_root=image_root, image_path=image_path)
    raw_caption = str(entry.get("caption", ""))
    caption = " ".join(raw_caption.strip().split())
    raw_objects = entry.get("objects", [])
    if not isinstance(raw_objects, list):
        raise ValueError(f"GQA image {image_id}: objects must be a list")

    objects = []
    for index, raw_phrase in enumerate(raw_objects):
        original_name = " ".join(str(raw_phrase).strip().split())
        if not original_name:
            continue
        name, attributes = split_gqa_object_phrase(original_name)
        obj = UniversalObject(
            object_id=f"gqa_{image_id}_obj_{index:04d}",
            name=name,
            bbox=None,
            attributes=attributes,
            source="gqa_caption_objects",
            confidence=None,
            metadata={"original_name": original_name},
        )
        obj.validate()
        objects.append(obj)

    relations = extract_gqa_caption_relations(caption, objects)

    annotation = UniversalAnnotation(
        image_id=str(image_id),
        image_path=str(resolved_image_path) if resolved_image_path is not None else None,
        width=_optional_int(entry.get("width")),
        height=_optional_int(entry.get("height")),
        source_dataset=source_dataset,
        captions=[caption] if caption else [],
        objects=objects,
        relations=relations,
        qa_pairs=[],
        metadata={
            "original_caption": raw_caption,
            "original_objects": raw_objects,
            "attribute_extraction": "leading_basic_color_only",
            "relation_extraction": "conservative_caption_regex",
            "relation_count": len(relations),
            "resolved_image_extension": (
                resolved_image_path.suffix.lower() if resolved_image_path is not None else None
            ),
        },
    )
    annotation.validate()
    return annotation


def convert_gqa_entries(
    entries: Dict[str, Dict[str, Any]],
    image_root: Optional[Path] = None,
    limit: Optional[int] = None,
    source_dataset: str = SOURCE_DATASET,
) -> List[UniversalAnnotation]:
    annotations, _ = convert_gqa_entries_with_stats(
        entries,
        image_root=image_root,
        limit=limit,
        source_dataset=source_dataset,
    )
    return annotations


def convert_gqa_entries_with_stats(
    entries: Dict[str, Dict[str, Any]],
    image_root: Optional[Path] = None,
    limit: Optional[int] = None,
    source_dataset: str = SOURCE_DATASET,
) -> Tuple[List[UniversalAnnotation], GqaConversionStats]:
    require_source_family(source_dataset, GQA_SOURCES, "GQA")
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")

    image_paths = scan_gqa_image_paths(image_root) if image_root is not None else None
    selected: List[Tuple[str, Dict[str, Any], Optional[Path]]] = []
    skipped_missing = 0
    for raw_image_id, entry in entries.items():
        image_id = str(raw_image_id)
        if image_paths is not None:
            resolved_path = image_paths.get(image_id)
            if resolved_path is None:
                skipped_missing += 1
                continue
        else:
            resolved_path = _entry_image_path(entry)
            if resolved_path is not None and not resolved_path.is_file():
                skipped_missing += 1
                continue
        selected.append((image_id, entry, resolved_path))

    selected_before_limit = len(selected)
    if limit is not None:
        selected = selected[:limit]
    annotations = [
        convert_gqa_entry(
            image_id,
            entry,
            source_dataset=source_dataset,
            image_path=resolved_path,
        )
        for image_id, entry, resolved_path in selected
    ]
    stats = GqaConversionStats(
        input_images=len(entries),
        available_image_files=len(image_paths) if image_paths is not None else 0,
        selected_images=len(annotations),
        skipped_missing_images=skipped_missing,
        skipped_by_limit=selected_before_limit - len(annotations),
    )
    return annotations, stats


def load_gqa_captions_with_stats(
    input_path: Path,
    image_root: Optional[Path] = None,
    limit: Optional[int] = None,
    source_dataset: str = SOURCE_DATASET,
) -> Tuple[List[UniversalAnnotation], GqaConversionStats]:
    with input_path.open("r", encoding="utf-8") as handle:
        entries = json.load(handle)
    if not isinstance(entries, dict):
        raise ValueError("Clean GQA caption input must be a JSON object keyed by image ID")
    return convert_gqa_entries_with_stats(
        entries,
        image_root=image_root,
        limit=limit,
        source_dataset=source_dataset,
    )


def _optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"expected int or null, got {value!r}")
    return value


def _resolve_image_path(
    image_id: str,
    entry: Dict[str, Any],
    image_root: Optional[Path],
    image_path: Optional[Path],
) -> Optional[Path]:
    if image_path is not None:
        resolved = Path(image_path)
    elif image_root is not None:
        resolved = scan_gqa_image_paths(image_root).get(str(image_id))
        if resolved is None:
            raise ValueError(f"GQA image {image_id}: no .jpg, .jpeg, or .png file exists under {image_root}")
    else:
        resolved = _entry_image_path(entry)
    if resolved is not None and not resolved.is_file():
        raise ValueError(f"GQA image {image_id}: image path does not exist: {resolved}")
    return resolved


def _entry_image_path(entry: Dict[str, Any]) -> Optional[Path]:
    raw_path = entry.get("image_path")
    if raw_path is None:
        return None
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("GQA entry image_path must be a non-empty string or null")
    return Path(raw_path)


def _object_phrase_index(
    objects: List[UniversalObject],
) -> Dict[str, UniversalObject]:
    index: Dict[str, UniversalObject] = {}
    for obj in objects:
        original_name = obj.metadata.get("original_name", obj.name)
        phrase = normalize_object_name(str(original_name))
        if phrase:
            index.setdefault(phrase, obj)
    return index


def _split_spatial_clause(clause: str) -> Tuple[Optional[str], str]:
    normalized = normalize_object_name(clause)
    for prefix in SPATIAL_RELATION_PREFIXES:
        if normalized == prefix:
            return prefix, ""
        if normalized.startswith(prefix + " "):
            return prefix, normalized[len(prefix) + 1 :]
    return None, ""


def _resolve_target_objects(
    target_text: str,
    phrase_objects: Dict[str, UniversalObject],
) -> List[Tuple[str, UniversalObject]]:
    matches = []
    for phrase, obj in phrase_objects.items():
        pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")
        for match in pattern.finditer(target_text):
            matches.append((match.start(), match.end(), phrase, obj))

    # Prefer the longest phrase at a given position so "silver car" does not also
    # resolve to the more general "car" object.
    matches.sort(key=lambda item: (item[0], -(item[1] - item[0]), item[2]))
    selected = []
    occupied = []
    seen_ids = set()
    for start, end, phrase, obj in matches:
        if obj.object_id in seen_ids:
            continue
        if any(start < used_end and end > used_start for used_start, used_end in occupied):
            continue
        occupied.append((start, end))
        seen_ids.add(obj.object_id)
        selected.append((start, phrase, obj))
    selected.sort(key=lambda item: item[0])
    return [(phrase, obj) for _, phrase, obj in selected]
