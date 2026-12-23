"""Deterministic fact-slot joining and corrective-target rendering.

This module deliberately has no model or network dependency.  Every content
slot in a rendered target comes from a frozen candidate or universal-fact
record, and every output is validated against the selected frozen template.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from string import Formatter
from typing import Any, Mapping, Sequence

import yaml

from vfr.repair.serialization import write_jsonl
from vfr.repair.source import committee_image_sha256, failure_pattern
from prompts.questions import (
    attribute_existence_question,
    exact_count_question,
    existence_question,
    negated_existence_question,
    negated_spatial_existence_question,
    relation_phrase,
    spatial_existence_question,
)
from vfr.replay.image_registry import (
    canonical_image_key,
    inspect_image,
    repository_path,
    resolve_repo_path,
)


FAILURE_TYPES = (
    "attribute_swap",
    "counting_comparison",
    "negation_discourse",
    "object_existence",
    "spatial_relation",
)
CELL_IDS = ("q1", "q2")
CANONICAL_ANSWERS = {"Yes", "No"}
ABSENT_NEGATION_OPERATORS = {
    "absent_object_existence_negation",
    "absent_spatial_relation_negation",
    "absent_attribute_negation",
}
NEGATION_OPERATORS = {
    "object_existence_negation",
    "absent_object_existence_negation",
    "spatial_relation_negation",
    "absent_spatial_relation_negation",
    "attribute_negation",
    "absent_attribute_negation",
}
NEGATION_POLARITY_SPECS = {
    "object_existence_negation": {
        "changed_from": "positive",
        "changed_to": "negative",
        "resolved_fact_polarity": "present",
        "asked_fact_basis": "stored_positive_universal_fact",
    },
    "spatial_relation_negation": {
        "changed_from": "positive",
        "changed_to": "negative",
        "resolved_fact_polarity": "positive",
        "asked_fact_basis": "stored_positive_universal_fact",
    },
    "attribute_negation": {
        "changed_from": "positive",
        "changed_to": "negative",
        "resolved_fact_polarity": "positive",
        "asked_fact_basis": "stored_positive_universal_fact",
    },
    "absent_object_existence_negation": {
        "changed_from": "affirmative_absent",
        "changed_to": "negated_absent",
        "resolved_fact_polarity": "absent",
        "asked_fact_basis": "stored_candidate_absent_distractor",
    },
    "absent_spatial_relation_negation": {
        "changed_from": "affirmative_absent",
        "changed_to": "negated_absent",
        "resolved_fact_polarity": "positive",
        "asked_fact_basis": "stored_candidate_globally_verified_negative_relation",
    },
    "absent_attribute_negation": {
        "changed_from": "affirmative_absent",
        "changed_to": "negated_absent",
        "resolved_fact_polarity": "positive",
        "asked_fact_basis": "stored_candidate_absent_high_contrast_attribute",
    },
}
EXPECTED_OPERATOR = {
    "object_existence": "object_existence_distractor",
    "attribute_swap": "color_attribute_swap",
    "spatial_relation": "spatial_relation_swap",
    "counting_comparison": "exact_count_change",
}
RELATION_KEYS = {"right_of", "left_of", "above", "below"}
NEGATION_RELATION_KEYS = RELATION_KEYS | {
    "on",
    "under",
    "inside",
    "in_front_of",
    "behind",
    "overlapping",
}


class UnrenderablePairError(ValueError):
    """A pair lacks an unambiguous required fact slot and must be reported."""


@dataclass(frozen=True)
class SourcePaths:
    verified_failures: Path
    raw_candidates: Path
    gqa_facts: Path
    coco_relation_facts: Path
    coco_caption_facts: Path


def load_yaml_mapping(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return value


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def stable_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_answer(value: object, *, context: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{context}: answer must be a string")
    if value == "yes" or value == "Yes":
        return "Yes"
    if value == "no" or value == "No":
        return "No"
    raise ValueError(f"{context}: expected exact yes/no or Yes/No, got {value!r}")


def validate_instruction_wrappers(repo_root: Path, wrapper_path: Path) -> dict[str, str]:
    config = load_yaml_mapping(wrapper_path)
    wrappers = config.get("wrappers")
    if not isinstance(wrappers, dict) or set(wrappers) != {
        "mining_v1",
        "pilot_v1",
        "terse_v2",
        "corrective_v1",
    }:
        raise ValueError("instruction wrapper YAML must define exactly four wrappers")
    values = {key: str(value) for key, value in wrappers.items()}
    expected = values["terse_v2"].replace(
        "Answer Yes or No.",
        "Answer Yes or No, then briefly explain in one sentence.",
    )
    if expected != values["corrective_v1"]:
        raise AssertionError("corrective_v1 is not the required single-clause delta")
    if hashlib.sha256(values["mining_v1"].encode()).hexdigest() != (
        "46e566d2dfc74d47dd20507c1f1090b16ae33486d4463e5f3d9ed4203c75631a"
    ):
        raise AssertionError("unexpected mining_v1 UTF-8 hash")
    if hashlib.sha256(values["pilot_v1"].encode()).hexdigest() != (
        "283af32519c0f1ba824f0c50b921196e724db9c92ef08e12d6d5c367431eaab0"
    ):
        raise AssertionError("unexpected pilot_v1 UTF-8 hash")
    for wrapper_id, template in values.items():
        if template.count("{question}") != 1:
            raise ValueError(f"{wrapper_id}: wrapper must contain one question slot")
    return values


def _stream_compact_verified(
    path: Path, *, schema_version: str = "resolved_slots_v2"
) -> tuple[list[dict[str, Any]], str, set[str], Counter[str]]:
    rows: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    reduced_ids: set[str] = set()
    projection_counts: Counter[str] = Counter()
    seen: set[str] = set()
    with path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            digest.update(raw_line)
            if not raw_line.strip():
                raise ValueError(f"{path}:{line_number}: blank JSONL line")
            record = json.loads(raw_line)
            pair_id = record.get("pair_id")
            if not isinstance(pair_id, str) or not pair_id:
                raise ValueError(f"{path}:{line_number}: invalid pair_id")
            if pair_id in seen:
                raise ValueError(f"duplicate verified pair_id: {pair_id}")
            seen.add(pair_id)
            failure_type = record.get("failure_type")
            if failure_type not in FAILURE_TYPES:
                raise ValueError(f"{pair_id}: unexpected failure type {failure_type!r}")
            if record.get("committee", {}).get("decision") != "keep_valid_failure":
                raise ValueError(f"{pair_id}: record is not committee-kept")
            candidate = record.get("source_candidate")
            if not isinstance(candidate, dict):
                raise ValueError(f"{pair_id}: missing source_candidate")
            full_projection = _candidate_has_slots(candidate)
            projection = "verified_embedded_full" if full_projection else "raw_candidate_join"
            projection_counts[f"{failure_type}:{projection}"] += 1
            if not full_projection:
                reduced_ids.add(pair_id)
            answers = {
                cell: canonical_answer(
                    record.get("stored_answers", {}).get(cell),
                    context=f"{pair_id}/{cell}",
                )
                for cell in CELL_IDS
            }
            questions = record.get("questions")
            if not isinstance(questions, dict) or set(questions) != set(CELL_IDS):
                raise ValueError(f"{pair_id}: invalid questions")
            target = record.get("target_failure")
            if not isinstance(target, dict) or target.get("pair_failed") is not True:
                raise ValueError(f"{pair_id}: invalid target failure record")
            committee = record["committee"]
            rows.append(
                {
                    "schema_version": schema_version,
                    "pair_id": pair_id,
                    "image_id": str(record["image_id"]),
                    "image_path": str(record["image_path"]),
                    "source_dataset": str(record["source_dataset"]),
                    "failure_type": failure_type,
                    "questions": {cell: str(questions[cell]) for cell in CELL_IDS},
                    "stored_answers": dict(record["stored_answers"]),
                    "answers": answers,
                    "image_sha256": committee_image_sha256(record),
                    "target_results": _compact_target(target),
                    "committee": {
                        "decision": committee.get("decision"),
                        "record_schema_version": committee.get("schema_version"),
                        "prompt_version": committee.get("prompt_version"),
                        "q1_majority": canonical_answer(
                            committee["question_votes"]["q1"].get("majority_answer"),
                            context=f"{pair_id}/committee/q1",
                        ),
                        "q2_majority": canonical_answer(
                            committee["question_votes"]["q2"].get("majority_answer"),
                            context=f"{pair_id}/committee/q2",
                        ),
                    },
                    "candidate_projection": projection,
                    "_candidate": candidate if full_projection else None,
                }
            )
    return rows, digest.hexdigest(), reduced_ids, projection_counts


def _compact_target(target: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "model": target.get("model"),
        "model_id": target.get("model_id"),
        "model_revision": target.get("model_revision"),
        "processor_revision": target.get("processor_revision"),
        "inference_method": target.get("inference_method"),
        "prompt_version": target.get("prompt_version"),
        "prompt_sha256": target.get("prompt_sha256"),
        "pair_failed": target.get("pair_failed"),
        "pair_correct": target.get("pair_correct"),
        "failure_pattern": failure_pattern(target),
        **{
            f"{cell}_{field}": target[cell].get(field)
            for cell in CELL_IDS
            for field in (
                "correct",
                "predicted_answer",
                "yes_logprob",
                "no_logprob",
                "yes_minus_no_logprob",
                "prediction_margin",
            )
        },
    }


def _candidate_has_slots(candidate: Mapping[str, Any]) -> bool:
    metadata = candidate.get("metadata")
    return (
        isinstance(candidate.get("changed_factor"), Mapping)
        and isinstance(metadata, Mapping)
        and isinstance(metadata.get("operator"), str)
    )


_PAIR_ID_BYTES = re.compile(rb'"pair_id"\s*:\s*"([^"]+)"')
_FACT_ID_BYTES = re.compile(rb'"fact_id"\s*:\s*"([^"]+)"')


def _join_reduced_candidates(
    path: Path,
    rows_by_id: Mapping[str, dict[str, Any]],
    reduced_ids: set[str],
) -> tuple[str, int]:
    digest = hashlib.sha256()
    found: set[str] = set()
    with path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            digest.update(raw_line)
            match = _PAIR_ID_BYTES.search(raw_line)
            if match is None:
                raise ValueError(f"{path}:{line_number}: missing pair_id")
            pair_id = match.group(1).decode("utf-8")
            if pair_id not in reduced_ids:
                continue
            if pair_id in found:
                raise ValueError(f"raw candidate duplicate for {pair_id}")
            candidate = json.loads(raw_line)
            _validate_candidate_identity(rows_by_id[pair_id], candidate)
            if not _candidate_has_slots(candidate):
                raise ValueError(f"{pair_id}: joined raw candidate lacks fact slots")
            rows_by_id[pair_id]["_candidate"] = candidate
            found.add(pair_id)
    missing = sorted(reduced_ids - found)
    if missing:
        raise ValueError(f"raw candidate join missed {len(missing)} pairs: {missing[:5]}")
    return digest.hexdigest(), len(found)


def _validate_candidate_identity(resolved: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
    pair_id = str(resolved["pair_id"])
    checks = {
        "pair_id": pair_id,
        "image_id": str(resolved["image_id"]),
        "image_path": resolved["image_path"],
        "failure_type": resolved["failure_type"],
        "source_dataset": resolved["source_dataset"],
        "q1": resolved["questions"]["q1"],
        "q2": resolved["questions"]["q2"],
        "a1": resolved["answers"]["q1"],
        "a2": resolved["answers"]["q2"],
    }
    mismatches = []
    for key, expected in checks.items():
        actual: Any = candidate.get(key)
        if key == "image_id":
            actual = str(actual)
        if actual != expected:
            mismatches.append(f"{key}: {actual!r} != {expected!r}")
    if mismatches:
        raise ValueError(f"{pair_id}: candidate join mismatch: {'; '.join(mismatches)}")


def _load_required_facts_and_hashes(
    paths: Sequence[tuple[str, Path]], required_ids: set[str]
) -> tuple[dict[str, dict[str, Any]], dict[str, str], Counter[str]]:
    facts: dict[str, dict[str, Any]] = {}
    hashes: dict[str, str] = {}
    source_counts: Counter[str] = Counter()
    for source_name, path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for line_number, raw_line in enumerate(handle, 1):
                digest.update(raw_line)
                match = _FACT_ID_BYTES.search(raw_line)
                if match is None:
                    raise ValueError(f"{path}:{line_number}: missing fact_id")
                fact_id = match.group(1).decode("utf-8")
                if fact_id not in required_ids:
                    continue
                if fact_id in facts:
                    raise ValueError(f"duplicate required universal fact {fact_id}")
                fact = json.loads(raw_line)
                fact["_source_name"] = source_name
                fact["_source_path"] = path.as_posix()
                facts[fact_id] = fact
                source_counts[source_name] += 1
        hashes[source_name] = digest.hexdigest()
    missing = sorted(required_ids - set(facts))
    if missing:
        raise ValueError(f"universal-fact join missed {len(missing)} IDs: {missing[:5]}")
    return facts, hashes, source_counts


def _slot_source(source_file: str, record_id: str, json_pointer: str) -> dict[str, str]:
    return {
        "source_file": source_file,
        "record_id": record_id,
        "json_pointer": json_pointer,
    }


def _candidate_source_path(row: Mapping[str, Any], sources: SourcePaths, repo_root: Path) -> tuple[str, str]:
    if row["candidate_projection"] == "verified_embedded_full":
        return (
            repository_path(repo_root, sources.verified_failures),
            "/source_candidate",
        )
    return repository_path(repo_root, sources.raw_candidates), ""


def _entity_name(value: Any, *, context: str) -> str:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context}: missing entity")
    name = value.get("canonical_name") or value.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{context}: entity has no name")
    return name.strip()


def _compatible_facts(
    row: Mapping[str, Any], candidate: Mapping[str, Any], facts: Mapping[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    fact_ids = candidate.get("source_fact_ids")
    if not isinstance(fact_ids, list) or not fact_ids:
        raise ValueError(f"{row['pair_id']}: negation candidate has no source_fact_ids")
    selected = [facts[str(fact_id)] for fact_id in fact_ids]
    for fact in selected:
        if str(fact["image_id"]) != str(row["image_id"]):
            raise ValueError(f"{row['pair_id']}: fact image_id mismatch")
        if fact["image_path"] != row["image_path"]:
            raise ValueError(f"{row['pair_id']}: fact image_path mismatch")
        if fact["source_dataset"] != row["source_dataset"]:
            raise ValueError(f"{row['pair_id']}: fact source_dataset mismatch")
    return selected


def _fact_semantics(fact: Mapping[str, Any]) -> tuple[Any, ...]:
    fact_type = fact.get("fact_type")
    if fact_type == "object_existence":
        return (fact_type, _entity_name(fact.get("subject"), context=str(fact.get("fact_id"))))
    if fact_type == "attribute":
        return (
            fact_type,
            _entity_name(fact.get("subject"), context=str(fact.get("fact_id"))),
            fact.get("attribute"),
        )
    if fact_type == "spatial_relation":
        return (
            fact_type,
            _entity_name(fact.get("subject"), context=str(fact.get("fact_id"))),
            fact.get("relation"),
            _entity_name(fact.get("object"), context=str(fact.get("fact_id"))),
        )
    raise ValueError(f"unsupported negation source fact type {fact_type!r}")


def resolve_pair_slots(
    row: dict[str, Any],
    facts: Mapping[str, dict[str, Any]],
    sources: SourcePaths,
    repo_root: Path,
    *,
    article_grammar: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    candidate = row.pop("_candidate")
    if not isinstance(candidate, Mapping):
        raise ValueError(f"{row['pair_id']}: candidate was not resolved")
    _validate_candidate_identity(row, candidate)
    metadata = candidate["metadata"]
    operator = metadata.get("operator")
    if row["failure_type"] == "negation_discourse":
        if operator not in NEGATION_OPERATORS:
            raise ValueError(f"{row['pair_id']}: unsupported negation operator {operator!r}")
    elif operator != EXPECTED_OPERATOR[row["failure_type"]]:
        raise ValueError(f"{row['pair_id']}: unexpected operator {operator!r}")
    expected_orientation = (
        {"q1": "No", "q2": "Yes"} if operator in ABSENT_NEGATION_OPERATORS else {"q1": "Yes", "q2": "No"}
    )
    if row["answers"] != expected_orientation:
        raise ValueError(f"{row['pair_id']}: {operator} has answer orientation {row['answers']}")
    candidate_file, candidate_prefix = _candidate_source_path(row, sources, repo_root)
    pair_id = str(row["pair_id"])
    provenance: dict[str, Any] = {
        "operator": _slot_source(candidate_file, pair_id, f"{candidate_prefix}/metadata/operator")
    }
    slots: dict[str, Any]
    changed = candidate.get("changed_factor")
    if not isinstance(changed, Mapping):
        raise ValueError(f"{pair_id}: missing changed_factor")
    negated_answer: str | None = None
    if operator in NEGATION_OPERATORS:
        spec = NEGATION_POLARITY_SPECS[operator]
        if (
            changed.get("slot") != "polarity"
            or changed.get("from") != spec["changed_from"]
            or changed.get("to") != spec["changed_to"]
        ):
            raise ValueError(f"{pair_id}: negation changed_factor disagrees with {operator}")
        negated_answer = canonical_answer(
            metadata.get("negated_question_answer"),
            context=f"{pair_id}/metadata/negated_question_answer",
        )
        if negated_answer != row["answers"]["q2"]:
            raise ValueError(f"{pair_id}: candidate negated_question_answer disagrees with q2")
    if operator == "object_existence_distractor":
        slots = {
            "present_obj": _required_string(changed.get("from"), pair_id, "present_obj"),
            "absent_obj": _required_string(changed.get("to"), pair_id, "absent_obj"),
        }
        canonical = _required_string(metadata.get("canonical_subject"), pair_id, "canonical_subject")
        if canonical != slots["present_obj"]:
            raise ValueError(f"{pair_id}: canonical subject disagrees with present object")
        provenance.update(
            {
                "present_obj": _slot_source(
                    candidate_file, pair_id, f"{candidate_prefix}/changed_factor/from"
                ),
                "absent_obj": _slot_source(candidate_file, pair_id, f"{candidate_prefix}/changed_factor/to"),
            }
        )
    elif operator == "color_attribute_swap":
        slots = {
            "obj": _required_string(metadata.get("canonical_subject"), pair_id, "obj"),
            "true_color": _required_string(changed.get("from"), pair_id, "true_color"),
            "asked_color": _required_string(changed.get("to"), pair_id, "asked_color"),
        }
        provenance.update(_candidate_provenance(candidate_file, candidate_prefix, pair_id, slots))
    elif operator == "spatial_relation_swap":
        true_rel = _required_relation(changed.get("from"), pair_id, "true_rel")
        asked_rel = _required_relation(changed.get("to"), pair_id, "asked_rel")
        if true_rel not in RELATION_KEYS or asked_rel not in RELATION_KEYS:
            raise ValueError(f"{pair_id}: spatial swap uses a relation outside the frozen four")
        slots = {
            "obj1": _required_string(metadata.get("canonical_subject"), pair_id, "obj1"),
            "obj2": _required_string(metadata.get("canonical_object"), pair_id, "obj2"),
            "true_rel": true_rel,
            "asked_rel": asked_rel,
        }
        provenance.update(_candidate_provenance(candidate_file, candidate_prefix, pair_id, slots))
    elif operator == "exact_count_change":
        true_count = _required_int(changed.get("from"), pair_id, "true_count")
        asked_count = _required_int(changed.get("to"), pair_id, "asked_count")
        counting = metadata.get("counting")
        if not isinstance(counting, Mapping):
            raise ValueError(f"{pair_id}: missing metadata.counting")
        if counting.get("true_count") != true_count or counting.get("false_count") != asked_count:
            raise ValueError(f"{pair_id}: counting slots disagree with changed_factor")
        slots = {
            "obj": _required_string(metadata.get("canonical_subject"), pair_id, "obj"),
            "true_count": true_count,
            "asked_count": asked_count,
        }
        provenance.update(_candidate_provenance(candidate_file, candidate_prefix, pair_id, slots))
        provenance["true_count_cross_check"] = _slot_source(
            candidate_file, pair_id, f"{candidate_prefix}/metadata/counting/true_count"
        )
        provenance["asked_count_cross_check"] = _slot_source(
            candidate_file, pair_id, f"{candidate_prefix}/metadata/counting/false_count"
        )
    else:
        joined_facts = _compatible_facts(row, candidate, facts)
        semantics = {_fact_semantics(value) for value in joined_facts}
        if operator != "absent_object_existence_negation" and len(semantics) != 1:
            raise UnrenderablePairError(f"{pair_id}: source facts disagree semantically: {sorted(semantics)}")
        fact = min(joined_facts, key=lambda value: str(value["fact_id"]))
        fact_file = repository_path(repo_root, Path(fact["_source_path"]))
        fact_id = str(fact["fact_id"])
        candidate_subject = _required_string(metadata.get("canonical_subject"), pair_id, "candidate_subject")
        source_fact_type = str(fact["fact_type"])
        if operator in {"object_existence_negation", "absent_object_existence_negation"}:
            if source_fact_type != "object_existence":
                raise ValueError(f"{pair_id}: object negation has {source_fact_type} fact")
            source_present_objects = sorted(
                {_entity_name(value.get("subject"), context=str(value["fact_id"])) for value in joined_facts}
            )
            source_present_obj = source_present_objects[0]
            if operator == "object_existence_negation" and candidate_subject != source_present_obj:
                raise ValueError(f"{pair_id}: present-object subject disagrees with source fact")
            if operator == "absent_object_existence_negation" and candidate_subject in source_present_objects:
                raise ValueError(f"{pair_id}: absent distractor was replaced by present source object")
            slots = {
                "obj": candidate_subject,
                "source_present_objects": source_present_objects,
                "fact_polarity": "absent" if operator.startswith("absent_") else "present",
            }
            provenance["obj"] = _slot_source(
                candidate_file, pair_id, f"{candidate_prefix}/metadata/canonical_subject"
            )
            provenance["source_present_objects"] = [
                _slot_source(
                    repository_path(repo_root, Path(value["_source_path"])),
                    str(value["fact_id"]),
                    "/subject/name",
                )
                for value in sorted(joined_facts, key=lambda item: str(item["fact_id"]))
            ]
        elif operator in {"attribute_negation", "absent_attribute_negation"}:
            if source_fact_type != "attribute":
                raise ValueError(f"{pair_id}: attribute negation has {source_fact_type} fact")
            fact_subject = _entity_name(fact.get("subject"), context=fact_id)
            if candidate_subject != fact_subject:
                raise ValueError(f"{pair_id}: candidate subject disagrees with attribute fact")
            slots = {
                "obj": candidate_subject,
                "true_color": _required_string(fact.get("attribute"), pair_id, "true_color"),
                "fact_polarity": "positive",
            }
            provenance["obj"] = _slot_source(
                candidate_file, pair_id, f"{candidate_prefix}/metadata/canonical_subject"
            )
            provenance["true_color"] = _slot_source(fact_file, fact_id, "/attribute")
        elif operator in {"spatial_relation_negation", "absent_spatial_relation_negation"}:
            if source_fact_type != "spatial_relation":
                raise ValueError(f"{pair_id}: spatial negation has {source_fact_type} fact")
            fact_subject = _entity_name(fact.get("subject"), context=fact_id)
            fact_object = _entity_name(fact.get("object"), context=fact_id)
            candidate_object = _required_string(metadata.get("canonical_object"), pair_id, "candidate_object")
            if candidate_subject != fact_subject or candidate_object != fact_object:
                raise ValueError(f"{pair_id}: candidate entities disagree with spatial fact")
            slots = {
                "obj1": candidate_subject,
                "obj2": candidate_object,
                "true_rel": _required_relation(fact.get("relation"), pair_id, "true_rel"),
                "fact_polarity": "positive",
            }
            provenance["obj1"] = _slot_source(
                candidate_file, pair_id, f"{candidate_prefix}/metadata/canonical_subject"
            )
            provenance["obj2"] = _slot_source(
                candidate_file, pair_id, f"{candidate_prefix}/metadata/canonical_object"
            )
            provenance["true_rel"] = _slot_source(fact_file, fact_id, "/relation")
        else:
            raise AssertionError(operator)
        row["source_fact_ids"] = sorted(str(value) for value in candidate["source_fact_ids"])
        row["source_fact_type"] = source_fact_type
        row["selected_source_fact_id"] = fact_id
    if operator in NEGATION_OPERATORS:
        assert negated_answer is not None
        asked_fact = _materialize_candidate_asked_fact({**row, "operator": operator}, slots)
        affirmative_truth = _affirmative_asked_fact_truth(pair_id=pair_id, slots=slots, asked_fact=asked_fact)
        question_polarity = _candidate_question_polarities(changed, pair_id=pair_id)
        expected_q2 = "Yes" if not affirmative_truth else "No"
        if negated_answer != expected_q2:
            raise ValueError(
                f"{pair_id}: stored negated answer {negated_answer} disagrees "
                "with the resolved fact and asked value"
            )
        asked_slot = {
            "object_existence": "asked_obj",
            "attribute": "asked_color",
            "spatial_relation": "asked_rel",
        }[str(asked_fact["kind"])]
        asked_value_key = {
            "object_existence": "obj",
            "attribute": "asked_color",
            "spatial_relation": "asked_rel",
        }[str(asked_fact["kind"])]
        slots[asked_slot] = asked_fact[asked_value_key]
        provenance[asked_slot] = _slot_source(candidate_file, pair_id, f"{candidate_prefix}/q1")
        row["negation_semantics"] = {
            "validation_version": "negation_polarity_v2",
            "question_polarity": question_polarity,
            "asked_fact": asked_fact,
            "affirmative_asked_proposition_truth": affirmative_truth,
            "asked_fact_basis": NEGATION_POLARITY_SPECS[operator]["asked_fact_basis"],
            "changed_factor": {
                "slot": changed["slot"],
                "from": changed["from"],
                "to": changed["to"],
            },
            "negated_question_answer": negated_answer,
            "polarity_source": "operator_and_stored_candidate_metadata",
            "polarity_provenance": {
                "operator": _slot_source(
                    candidate_file,
                    pair_id,
                    f"{candidate_prefix}/metadata/operator",
                ),
                "changed_factor": _slot_source(
                    candidate_file,
                    pair_id,
                    f"{candidate_prefix}/changed_factor",
                ),
                "negated_question_answer": _slot_source(
                    candidate_file,
                    pair_id,
                    f"{candidate_prefix}/metadata/negated_question_answer",
                ),
                "asked_fact": _slot_source(candidate_file, pair_id, f"{candidate_prefix}/q1"),
            },
        }
    row["operator"] = operator
    row["resolved_slots"] = slots
    row["slot_provenance"] = provenance
    row.setdefault("source_fact_ids", sorted(str(value) for value in candidate.get("source_fact_ids", [])))
    row["question_template_family"] = question_template_family(row)
    row["article_family"] = article_family(row)
    if row.get("schema_version") in {"resolved_slots_v3", "resolved_slots_v4"}:
        entity_articles, article_provenance = materialize_entity_articles(
            row,
            candidate_file=candidate_file,
            candidate_prefix=candidate_prefix,
            grammar=(article_grammar if row.get("schema_version") == "resolved_slots_v4" else None),
        )
        row["resolved_slots"]["entity_articles"] = entity_articles
        row["slot_provenance"]["entity_articles"] = article_provenance
    return row


def _candidate_provenance(
    source_file: str, prefix: str, pair_id: str, slots: Mapping[str, Any]
) -> dict[str, dict[str, str]]:
    pointers = {
        "obj": "/metadata/canonical_subject",
        "obj1": "/metadata/canonical_subject",
        "obj2": "/metadata/canonical_object",
        "true_color": "/changed_factor/from",
        "asked_color": "/changed_factor/to",
        "true_rel": "/changed_factor/from",
        "asked_rel": "/changed_factor/to",
        "true_count": "/changed_factor/from",
        "asked_count": "/changed_factor/to",
    }
    return {
        slot: _slot_source(source_file, pair_id, f"{prefix}{pointers[slot]}")
        for slot in slots
        if slot in pointers
    }


def _required_string(value: Any, pair_id: str, slot: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise UnrenderablePairError(f"{pair_id}: missing required slot {slot}")
    return value.strip()


def _required_int(value: Any, pair_id: str, slot: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise UnrenderablePairError(f"{pair_id}: invalid integer slot {slot}={value!r}")
    return value


def _required_relation(value: Any, pair_id: str, slot: str) -> str:
    relation = _required_string(value, pair_id, slot)
    if relation not in NEGATION_RELATION_KEYS:
        raise UnrenderablePairError(f"{pair_id}: unsupported relation {relation!r}")
    return relation


def _candidate_question_polarities(changed: Mapping[str, Any], *, pair_id: str) -> dict[str, str]:
    """Map the stored operator transition to cell polarity.

    This deliberately does not inspect either question string.  In the pair
    schema, q1 is the proposition named by ``changed_factor.from`` and q2 is
    the proposition named by ``changed_factor.to``.
    """

    polarity_by_value = {
        "positive": "affirmative",
        "affirmative_absent": "affirmative",
        "negative": "negated",
        "negated_absent": "negated",
    }
    try:
        polarities = {
            "q1": polarity_by_value[str(changed["from"])],
            "q2": polarity_by_value[str(changed["to"])],
        }
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{pair_id}: changed_factor cannot define question polarity") from exc
    if polarities != {"q1": "affirmative", "q2": "negated"}:
        raise ValueError(f"{pair_id}: unexpected question polarity order {polarities}")
    return polarities


def _materialize_candidate_asked_fact(row: Mapping[str, Any], slots: Mapping[str, Any]) -> dict[str, str]:
    """Materialize the candidate's asked proposition into resolved-slots v2.

    The candidate schema stores the asked value in its generated q1/q2 rather
    than as a separate slot. Resolution therefore matches both candidate
    strings byte-for-byte against the known generator frames and writes the
    recovered value plus candidate provenance into v2. The renderer never
    repeats this operation and never infers polarity from question wording.
    """

    pair_id = str(row["pair_id"])
    operator = str(row["operator"])
    questions = row.get("questions")
    if not isinstance(questions, Mapping):
        raise ValueError(f"{pair_id}: missing stored questions")
    q1 = str(questions.get("q1", ""))
    q2 = str(questions.get("q2", ""))
    if "object_existence_negation" in operator:
        obj = str(slots["obj"])
        expected_q1 = existence_question(obj)
        expected_q2 = negated_existence_question(obj)
        asked_fact = {"kind": "object_existence", "obj": obj}
    elif "attribute_negation" in operator:
        obj = str(slots["obj"])
        asked_color = _parse_attribute_from_affirmative_question(q1, obj)
        expected_q1 = attribute_existence_question(obj, asked_color)
        expected_q2 = negated_existence_question(f"{asked_color} {obj}")
        asked_fact = {
            "kind": "attribute",
            "obj": obj,
            "asked_color": asked_color,
        }
    elif "spatial_relation_negation" in operator:
        obj1 = str(slots["obj1"])
        obj2 = str(slots["obj2"])
        matching_relations = [
            relation
            for relation in sorted(NEGATION_RELATION_KEYS)
            if q1 == spatial_existence_question(obj1, relation, obj2)
        ]
        if len(matching_relations) != 1:
            raise ValueError(
                f"{pair_id}: affirmative spatial question does not identify "
                f"one frozen asked relation: {matching_relations}"
            )
        asked_rel = matching_relations[0]
        expected_q1 = spatial_existence_question(obj1, asked_rel, obj2)
        expected_q2 = negated_spatial_existence_question(obj1, asked_rel, obj2)
        asked_fact = {
            "kind": "spatial_relation",
            "obj1": obj1,
            "asked_rel": asked_rel,
            "obj2": obj2,
        }
    else:
        raise ValueError(f"{pair_id}: unsupported negation operator {operator!r}")
    if q1 != expected_q1 or q2 != expected_q2:
        raise ValueError(f"{pair_id}: stored questions drifted from the exact operator frames")
    return asked_fact


def _parse_attribute_from_affirmative_question(question: str, obj: str) -> str:
    prefix = "Is there "
    suffix = f" {obj} in the image?"
    if not question.startswith(prefix) or not question.endswith(suffix):
        raise ValueError("affirmative attribute question has an unknown frame")
    article_and_attribute = question[len(prefix) : -len(suffix)]
    article, separator, asked_color = article_and_attribute.partition(" ")
    if separator != " " or article not in {"a", "an"} or not asked_color:
        raise ValueError("affirmative attribute question has no attribute slot")
    return asked_color


def _affirmative_asked_fact_truth(
    *, pair_id: str, slots: Mapping[str, Any], asked_fact: Mapping[str, Any]
) -> bool:
    """Evaluate the stored affirmative proposition against resolved facts."""

    kind = asked_fact.get("kind")
    if kind == "object_existence":
        if asked_fact.get("obj") != slots.get("obj"):
            raise ValueError(f"{pair_id}: asked object disagrees with resolved subject")
        polarity = slots.get("fact_polarity")
        if polarity not in {"present", "absent"}:
            raise ValueError(f"{pair_id}: invalid object fact polarity {polarity!r}")
        return polarity == "present"
    if kind == "attribute":
        if asked_fact.get("obj") != slots.get("obj"):
            raise ValueError(f"{pair_id}: asked attribute subject disagrees with fact")
        if slots.get("fact_polarity") != "positive":
            raise ValueError(f"{pair_id}: attribute fact is not positive")
        return asked_fact.get("asked_color") == slots.get("true_color")
    if kind == "spatial_relation":
        if asked_fact.get("obj1") != slots.get("obj1") or asked_fact.get("obj2") != slots.get("obj2"):
            raise ValueError(f"{pair_id}: asked spatial entities disagree with fact")
        if slots.get("fact_polarity") != "positive":
            raise ValueError(f"{pair_id}: spatial fact is not positive")
        return asked_fact.get("asked_rel") == slots.get("true_rel")
    raise ValueError(f"{pair_id}: unknown asked-fact kind {kind!r}")


def question_template_family(row: Mapping[str, Any]) -> str:
    """Return the v1-compatible stored family label.

    Resolved-slots v2 is an additive schema extension, so this legacy field is
    preserved byte-for-byte. Split stratification uses ``article_family``
    instead; no family is exclusive to a split.
    """

    operator = str(row.get("operator") or row.get("_candidate", {}).get("metadata", {}).get("operator"))
    questions = row["questions"]
    if operator == "exact_count_change":
        styles = [
            "one" if str(questions[cell]).startswith("Is there exactly one ") else "many" for cell in CELL_IDS
        ]
        return f"{operator}/{'_'.join(styles)}"
    if operator in NEGATION_OPERATORS:
        return operator
    return f"{operator}/{article_family(row)}"


def article_family(row: Mapping[str, Any]) -> str:
    """Describe a/an surface realization without defining a holdout."""

    questions = row["questions"]
    articles = []
    for cell in CELL_IDS:
        matches = re.findall(r"\b(a|an)\b", str(questions[cell]).lower())
        articles.append("-".join(matches) if matches else "none")
    return f"articles_{articles[0]}__{articles[1]}"


def _question_entity_reference(
    *,
    question: str,
    match: re.Match[str],
    group_name: str,
    entity_lexeme: str,
    modified_entity_text: str,
    cell_id: str,
) -> dict[str, Any]:
    determiner = str(match.group(group_name))
    if determiner not in {"a", "an", "the", "no", "none"}:
        raise ValueError(f"unsupported stored entity determiner {determiner!r}")
    start, end = match.span(group_name)
    article = determiner if determiner in {"a", "an", "the"} else ""
    return {
        "question_determiner": determiner,
        "question_article": article,
        "entity_lexeme": entity_lexeme,
        "modified_entity_text": modified_entity_text,
        "source_question_cell": cell_id,
        "determiner_span": {
            "start": start,
            "end": end,
            "text": question[start:end],
        },
    }


def _match_question(question: str, pattern: str, *, pair_id: str, cell_id: str) -> re.Match[str]:
    match = re.fullmatch(pattern, question)
    if match is None:
        raise ValueError(
            f"{pair_id}/{cell_id}: question does not match its frozen entity frame: {question!r}"
        )
    return match


def materialize_entity_articles(
    row: Mapping[str, Any],
    *,
    candidate_file: str,
    candidate_prefix: str,
    grammar: Mapping[str, Any] | None = None,
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, Any]]:
    """Extract each entity's exact question-side determiner.

    This parser is tied to the frozen deterministic question frames. It never
    chooses ``a`` versus ``an`` from a lexeme. The legacy ``article_family``
    value is recomputed from these extracted tokens and asserted below.
    """

    pair_id = str(row["pair_id"])
    operator = str(row["operator"])
    slots = row["resolved_slots"]
    questions = row["questions"]
    result: dict[str, dict[str, dict[str, Any]]] = {}
    provenance: dict[str, Any] = {}
    for cell_id in CELL_IDS:
        question = str(questions[cell_id])
        cell: dict[str, dict[str, Any]] = {}
        if operator == "object_existence_distractor":
            obj = str(slots["present_obj" if cell_id == "q1" else "absent_obj"])
            pattern = rf"Is there (?P<obj_det>a|an|the|no) {re.escape(obj)} in the image\?"
            match = _match_question(question, pattern, pair_id=pair_id, cell_id=cell_id)
            cell["obj"] = _question_entity_reference(
                question=question,
                match=match,
                group_name="obj_det",
                entity_lexeme=obj,
                modified_entity_text=obj,
                cell_id=cell_id,
            )
        elif operator in {"color_attribute_swap", "attribute_negation", "absent_attribute_negation"}:
            obj = str(slots["obj"])
            if operator == "color_attribute_swap":
                color = str(slots["true_color" if cell_id == "q1" else "asked_color"])
            else:
                color = str(slots["asked_color"])
            pattern = rf"Is there (?P<obj_det>a|an|the|no) {re.escape(color)} {re.escape(obj)} in the image\?"
            match = _match_question(question, pattern, pair_id=pair_id, cell_id=cell_id)
            cell["obj"] = _question_entity_reference(
                question=question,
                match=match,
                group_name="obj_det",
                entity_lexeme=obj,
                modified_entity_text=f"{color} {obj}",
                cell_id=cell_id,
            )
        elif operator in {
            "spatial_relation_swap",
            "spatial_relation_negation",
            "absent_spatial_relation_negation",
        }:
            obj1 = str(slots["obj1"])
            obj2 = str(slots["obj2"])
            relation = str(
                slots["true_rel" if operator == "spatial_relation_swap" and cell_id == "q1" else "asked_rel"]
            )
            phrase = relation_phrase(relation)
            pattern = (
                rf"In the image, is there (?P<obj1_det>a|an|the|no) "
                rf"{re.escape(obj1)} {re.escape(phrase)} "
                rf"(?P<obj2_det>a|an|the|no) {re.escape(obj2)}\?"
            )
            match = _match_question(question, pattern, pair_id=pair_id, cell_id=cell_id)
            for entity_slot in ("obj1", "obj2"):
                lexeme = obj1 if entity_slot == "obj1" else obj2
                cell[entity_slot] = _question_entity_reference(
                    question=question,
                    match=match,
                    group_name=f"{entity_slot}_det",
                    entity_lexeme=lexeme,
                    modified_entity_text=lexeme,
                    cell_id=cell_id,
                )
        elif operator in {"object_existence_negation", "absent_object_existence_negation"}:
            obj = str(slots["obj"])
            pattern = rf"Is there (?P<obj_det>a|an|the|no) {re.escape(obj)} in the image\?"
            match = _match_question(question, pattern, pair_id=pair_id, cell_id=cell_id)
            cell["obj"] = _question_entity_reference(
                question=question,
                match=match,
                group_name="obj_det",
                entity_lexeme=obj,
                modified_entity_text=obj,
                cell_id=cell_id,
            )
        elif operator == "exact_count_change":
            obj = str(slots["obj"])
            count = int(slots["true_count" if cell_id == "q1" else "asked_count"])
            expected = exact_count_question(obj, count)
            if question != expected:
                raise ValueError(f"{pair_id}/{cell_id}: exact-count question drifted from its frozen frame")
            cell["obj"] = {
                "question_determiner": "exact_count",
                "question_article": "",
                "entity_lexeme": obj,
                "modified_entity_text": obj,
                "source_question_cell": cell_id,
                "determiner_span": None,
            }
        else:
            raise ValueError(f"{pair_id}: unsupported article operator {operator!r}")
        result[cell_id] = cell
        provenance[cell_id] = {
            entity_slot: _slot_source(candidate_file, pair_id, f"{candidate_prefix}/{cell_id}")
            for entity_slot in cell
        }

    if grammar is not None:
        _resolve_target_entity_articles(
            result,
            operator=operator,
            pair_id=pair_id,
            grammar=grammar,
        )

    extracted = []
    for cell_id in CELL_IDS:
        articles = [
            value["question_article"]
            for value in result[cell_id].values()
            if value["question_article"] in {"a", "an"}
        ]
        extracted.append("-".join(articles) if articles else "none")
    extracted_family = f"articles_{extracted[0]}__{extracted[1]}"
    if extracted_family != row["article_family"]:
        raise ValueError(
            f"{pair_id}: per-entity articles disagree with article_family: "
            f"{extracted_family} != {row['article_family']}"
        )
    return result, provenance


def entity_noun_class(obj: str, grammar: Mapping[str, Any]) -> str:
    """Classify the frozen entity lexeme for determiner validation."""

    normalized = obj.strip().lower()
    final_word = normalized.rsplit(" ", 1)[-1]
    plural_lexemes = {str(value).lower() for value in grammar["plural_lexemes"]}
    mass_lexemes = {str(value).lower() for value in grammar["mass_lexemes"]}
    singular_exceptions = {str(value).lower() for value in grammar["singular_s_exceptions"]}
    plural = normalized in plural_lexemes or (
        final_word.endswith(tuple(grammar["plural_suffixes"])) and final_word not in singular_exceptions
    )
    if plural:
        return "plural"
    if normalized in mass_lexemes:
        return "mass"
    return "singular_countable"


def _resolve_target_entity_articles(
    entity_articles: dict[str, dict[str, dict[str, Any]]],
    *,
    operator: str,
    pair_id: str,
    grammar: Mapping[str, Any],
) -> None:
    """Materialize the target article without conflating ``no`` and zero.

    The parser has already identified the frozen question frame and entity
    position. Therefore a q2 ``no`` is interpreted structurally from the
    negation operator/cell, never by searching question text.
    """

    for cell_id in CELL_IDS:
        for entity_slot, reference in entity_articles[cell_id].items():
            determiner = str(reference["question_determiner"])
            noun_class = entity_noun_class(str(reference["entity_lexeme"]), grammar)
            reference["noun_class"] = noun_class
            if determiner in {"a", "an", "the"}:
                resolved = determiner
                rule = "direct_question_entity_determiner"
                source_cell = cell_id
            elif determiner == "exact_count":
                resolved = ""
                rule = "explicit_count_quantifier"
                source_cell = cell_id
            elif determiner == "none":
                if noun_class == "singular_countable":
                    raise ValueError(
                        f"{pair_id}/{cell_id}/{entity_slot}: singular countable "
                        "entity has a genuine zero determiner"
                    )
                resolved = ""
                rule = "genuine_bare_plural_or_mass"
                source_cell = cell_id
            elif determiner == "no":
                if operator not in NEGATION_OPERATORS or cell_id != "q2":
                    raise ValueError(
                        f"{pair_id}/{cell_id}/{entity_slot}: no determiner occurs "
                        "outside a structurally negated cell"
                    )
                affirmative = entity_articles["q1"].get(entity_slot)
                if not isinstance(affirmative, Mapping):
                    raise ValueError(
                        f"{pair_id}/{cell_id}/{entity_slot}: no affirmative-cell entity reference to inherit"
                    )
                if affirmative.get("entity_lexeme") != reference.get("entity_lexeme"):
                    raise ValueError(
                        f"{pair_id}/{cell_id}/{entity_slot}: affirmative and negated entity lexemes disagree"
                    )
                resolved = str(affirmative.get("resolved_article", ""))
                rule = "negation_determiner_inherits_affirmative_cell"
                source_cell = "q1"
            else:
                raise ValueError(f"{pair_id}/{cell_id}/{entity_slot}: unsupported determiner {determiner!r}")
            if resolved not in {"", "a", "an", "the"}:
                raise ValueError(f"{pair_id}/{cell_id}/{entity_slot}: invalid resolved article {resolved!r}")
            reference["resolved_article"] = resolved
            reference["article_resolution_rule"] = rule
            reference["article_source_cell"] = source_cell


def _inspect_unique_images(
    repo_root: Path, rows: Sequence[Mapping[str, Any]], *, workers: int
) -> dict[str, dict[str, Any]]:
    paths = sorted({str(row["image_path"]) for row in rows})

    def inspect(raw_path: str) -> tuple[str, dict[str, Any]]:
        return raw_path, inspect_image(resolve_repo_path(repo_root, raw_path))

    result: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for raw_path, info in executor.map(inspect, paths):
            result[raw_path] = info
    return result


def build_resolved_slots(
    *,
    repo_root: Path,
    sources: SourcePaths,
    output_path: Path,
    image_workers: int = 8,
) -> dict[str, Any]:
    """Join frozen sources and atomically materialize all resolved slots."""

    schema_version = "resolved_slots_v4"
    rows, verified_hash, reduced_ids, projection_counts = _stream_compact_verified(
        sources.verified_failures, schema_version=schema_version
    )
    rows_by_id = {str(row["pair_id"]): row for row in rows}
    raw_hash, joined_count = _join_reduced_candidates(sources.raw_candidates, rows_by_id, reduced_ids)
    for row in rows:
        if row["_candidate"] is None:
            raise AssertionError(f"{row['pair_id']}: unresolved candidate")
        _validate_candidate_identity(row, row["_candidate"])

    required_fact_ids = {
        str(fact_id)
        for row in rows
        if row["failure_type"] == "negation_discourse"
        for fact_id in row["_candidate"].get("source_fact_ids", [])
    }
    fact_sources = (
        ("gqa_facts", sources.gqa_facts),
        ("coco_relation_facts", sources.coco_relation_facts),
    )
    facts, fact_hashes, fact_source_counts = _load_required_facts_and_hashes(fact_sources, required_fact_ids)
    article_template_path = Path(__file__).resolve().parents[1] / "prompts/corrective_templates.yaml"
    article_grammar = load_yaml_mapping(article_template_path)["grammar"]
    resolved = []
    unresolved = []
    for row in rows:
        try:
            resolved.append(
                resolve_pair_slots(
                    row,
                    facts,
                    sources,
                    repo_root,
                    article_grammar=article_grammar,
                )
            )
        except UnrenderablePairError as exc:
            unresolved.append(
                {
                    "pair_id": row.get("pair_id"),
                    "failure_type": row.get("failure_type"),
                    "reason": str(exc),
                }
            )
    resolved.sort(key=lambda item: str(item["pair_id"]))
    counts = Counter(str(row["failure_type"]) for row in resolved)
    if any(counts[failure_type] > 3000 for failure_type in FAILURE_TYPES):
        raise ValueError(f"unexpected resolved counts: {dict(counts)}")

    image_info = _inspect_unique_images(repo_root, resolved, workers=image_workers)
    for row in resolved:
        info = image_info[str(row["image_path"])]
        committee_hash = row.get("image_sha256")
        if committee_hash is not None and committee_hash != info["sha256"]:
            raise ValueError(f"{row['pair_id']}: committee/local image SHA mismatch")
        row["image_sha256"] = info["sha256"]
        row["image_phash"] = info["phash"]
        row["image_dimensions"] = {
            "width": info["width"],
            "height": info["height"],
            "format": info.get("format"),
        }
        row["canonical_image_key"] = canonical_image_key(str(row["source_dataset"]), str(row["image_id"]))
    write_jsonl(output_path, resolved)
    write_jsonl(output_path.with_name("unresolved.jsonl"), unresolved)
    return {"resolved": len(resolved), "unresolved": len(unresolved)}


class CorrectiveRenderer:
    def __init__(
        self,
        *,
        repo_root: Path,
        template_path: Path,
        wrapper_path: Path,
        count_plurals_path: Path | None = None,
        count_words_path: Path | None = None,
        verified_path: Path,
    ) -> None:
        self.verified_path = verified_path
        self.repo_root = repo_root
        self.template_path = template_path
        self.wrapper_path = wrapper_path
        self.count_plurals_path = count_plurals_path or (
            Path(__file__).resolve().parents[1] / "prompts/count_plurals.yaml"
        )
        self.count_words_path = count_words_path or (
            Path(__file__).resolve().parents[1] / "prompts/count_words.yaml"
        )
        self.templates = load_yaml_mapping(template_path)
        self.wrappers = validate_instruction_wrappers(repo_root, wrapper_path)
        self.template_version = str(self.templates.get("version"))
        if self.template_version != "corrective_templates_v3":
            raise ValueError("unexpected corrective-template version")
        if self.templates.get("separator") != ",":
            raise ValueError("corrective separator must be a comma")
        if self.templates.get("count_rendering") != "word_numerals_explicit_maps_v1":
            raise ValueError("count rendering must use the frozen explicit maps")
        if (
            self.template_version == "corrective_templates_v3"
            and self.templates.get("article_rendering") != "resolved_question_entity_determiners_v2"
        ):
            raise ValueError("article rendering must use resolved entity determiners")
        if (
            self.template_version == "corrective_templates_v2"
            and self.templates.get("article_rendering") != "question_entity_determiners_v1"
        ):
            raise ValueError("archived v2 article policy drifted")
        plural_config = load_yaml_mapping(self.count_plurals_path)
        word_config = load_yaml_mapping(self.count_words_path)
        if plural_config.get("version") != "count_plurals_v1":
            raise ValueError("unexpected count plural-map version")
        if word_config.get("version") != "count_words_v1":
            raise ValueError("unexpected count word-map version")
        raw_forms = plural_config.get("forms")
        raw_words = word_config.get("words")
        if not isinstance(raw_forms, Mapping) or not isinstance(raw_words, Mapping):
            raise ValueError("count maps must contain mapping-valued forms/words")
        self.count_forms: dict[str, dict[str, str]] = {}
        for source_lexeme, raw_form in raw_forms.items():
            if not isinstance(raw_form, Mapping) or set(raw_form) != {
                "singular",
                "plural",
            }:
                raise ValueError(f"count plural entry {source_lexeme!r} must define singular/plural")
            forms = {key: str(raw_form[key]).strip() for key in ("singular", "plural")}
            if not all(forms.values()):
                raise ValueError(f"count plural entry {source_lexeme!r} is blank")
            self.count_forms[str(source_lexeme)] = forms
        self.count_words: dict[int, str] = {}
        for raw_count, raw_word in raw_words.items():
            if isinstance(raw_count, bool) or not isinstance(raw_count, int):
                raise ValueError(f"count word key must be an integer: {raw_count!r}")
            word = str(raw_word).strip()
            if not word:
                raise ValueError(f"count word {raw_count} is blank")
            self.count_words[raw_count] = word
        self.patterns = self.templates["fact_patterns"]
        self.operator_cells = self.templates["operator_cells"]
        raw_overrides = self.templates.get("relation_frame_overrides", {})
        if not isinstance(raw_overrides, Mapping):
            raise ValueError("relation_frame_overrides must be a mapping")
        self.relation_frame_overrides: dict[str, dict[str, str]] = {}
        for relation, raw_mapping in raw_overrides.items():
            if not isinstance(raw_mapping, Mapping):
                raise ValueError(f"relation override {relation!r} must map base patterns")
            mapping = {
                str(base_pattern): str(override_pattern)
                for base_pattern, override_pattern in raw_mapping.items()
            }
            for base_pattern, override_pattern in mapping.items():
                if base_pattern not in self.patterns:
                    raise ValueError(f"relation override has unknown base pattern {base_pattern!r}")
                if override_pattern not in self.patterns:
                    raise ValueError(f"relation override has unknown pattern {override_pattern!r}")
                declared_relation = self.patterns[override_pattern].get("relation")
                if declared_relation != relation:
                    raise ValueError(
                        f"{override_pattern}: declared relation {declared_relation!r} "
                        f"does not match override key {relation!r}"
                    )
            self.relation_frame_overrides[str(relation)] = mapping
        if set(self.operator_cells) != (set(EXPECTED_OPERATOR.values()) | NEGATION_OPERATORS):
            raise ValueError("corrective template operator coverage drifted")
        for pattern_id, pattern in self.patterns.items():
            variants = pattern.get("variants")
            if not isinstance(variants, list) or not 3 <= len(variants) <= 4:
                raise ValueError(f"{pattern_id}: three or four variants are required")
            if len({item["id"] for item in variants}) != len(variants):
                raise ValueError(f"{pattern_id}: duplicate template IDs")
        if self.template_version == "corrective_templates_v3":
            self._validate_contrast_template_schema()

    def _validate_contrast_template_schema(self) -> None:
        """Prove asked/false slots occur only in an explicit suffix."""

        for pattern_id, pattern in self.patterns.items():
            declared = {str(value) for value in pattern.get("contrast_slots", [])}
            for variant in pattern["variants"]:
                text = str(variant["text"])
                asked_fields = {field for field in _format_fields(text) if field.startswith("asked_")}
                if asked_fields != declared:
                    raise ValueError(
                        f"{pattern_id}/{variant['id']}: asked fields {sorted(asked_fields)} "
                        f"do not equal declared contrast slots {sorted(declared)}"
                    )
                clause = variant.get("contrast_clause")
                if not declared:
                    if clause is not None:
                        raise ValueError(
                            f"{pattern_id}/{variant['id']}: non-contrast frame declares a contrast clause"
                        )
                    continue
                if not isinstance(clause, str) or not clause:
                    raise ValueError(f"{pattern_id}/{variant['id']}: missing contrast-clause suffix")
                if not text.endswith(clause):
                    raise ValueError(
                        f"{pattern_id}/{variant['id']}: contrast clause is not an exact frame suffix"
                    )
                clause_fields = set(_format_fields(clause))
                if clause_fields != declared:
                    raise ValueError(
                        f"{pattern_id}/{variant['id']}: contrast suffix fields "
                        f"{sorted(clause_fields)} do not equal {sorted(declared)}"
                    )
                for slot in declared:
                    if text.count("{" + slot + "}") != clause.count("{" + slot + "}"):
                        raise ValueError(
                            f"{pattern_id}/{variant['id']}: {slot} occurs outside the contrast clause"
                        )

    def _pattern_id_for(self, row: Mapping[str, Any], cell_id: str) -> tuple[str, str | None]:
        operator = str(row["operator"])
        mapping = self.operator_cells[operator][cell_id]
        base_pattern = str(mapping["pattern"])
        relation = row.get("resolved_slots", {}).get("true_rel")
        override = self.relation_frame_overrides.get(str(relation), {}).get(base_pattern)
        return override or base_pattern, str(relation) if override else None

    def _with_negation_semantics(self, source: Mapping[str, Any]) -> dict[str, Any]:
        """Return a copy with a complete fact/asked-value/polarity record."""

        row = dict(source)
        pair_id = str(row["pair_id"])
        operator = str(row["operator"])
        spec = NEGATION_POLARITY_SPECS[operator]
        slots = dict(row["resolved_slots"])
        provenance = dict(row["slot_provenance"])
        stored = row.get("negation_semantics")
        if not isinstance(stored, Mapping):
            raise ValueError(
                f"{pair_id}: resolved negation_semantics is required; "
                "the renderer no longer supports the v1 compatibility path"
            )
        asked_fact_value = stored.get("asked_fact")
        if not isinstance(asked_fact_value, Mapping):
            raise ValueError(f"{pair_id}: negation_semantics has no asked_fact")
        asked_fact = dict(asked_fact_value)
        changed_value = stored.get("changed_factor")
        if not isinstance(changed_value, Mapping):
            raise ValueError(f"{pair_id}: negation_semantics has no changed_factor")
        changed = dict(changed_value)
        question_polarity = _candidate_question_polarities(changed, pair_id=pair_id)
        polarity_source = str(stored.get("polarity_source") or "operator_and_stored_candidate_metadata")
        negated_answer = str(stored.get("negated_question_answer", ""))
        if (
            changed.get("slot") != "polarity"
            or changed.get("from") != spec["changed_from"]
            or changed.get("to") != spec["changed_to"]
        ):
            raise ValueError(f"{pair_id}: stored negation polarity metadata drifted")
        affirmative_truth = _affirmative_asked_fact_truth(pair_id=pair_id, slots=slots, asked_fact=asked_fact)
        expected_q2 = "No" if affirmative_truth else "Yes"
        if negated_answer != expected_q2:
            raise ValueError(f"{pair_id}: negated-question answer disagrees with fact truth")
        asked_slot, asked_value_key = {
            "object_existence": ("asked_obj", "obj"),
            "attribute": ("asked_color", "asked_color"),
            "spatial_relation": ("asked_rel", "asked_rel"),
        }[str(asked_fact.get("kind"))]
        asked_value = asked_fact[asked_value_key]
        if asked_slot in slots and slots[asked_slot] != asked_value:
            raise ValueError(f"{pair_id}: resolved {asked_slot} disagrees with asked_fact")
        slots[asked_slot] = asked_value
        provenance.setdefault(
            asked_slot,
            _slot_source(
                repository_path(
                    self.repo_root,
                    self.verified_path,
                ),
                pair_id,
                "/questions/q1",
            ),
        )
        materialized = dict(stored) if isinstance(stored, Mapping) else {}
        materialized.update(
            {
                "validation_version": "negation_polarity_v2",
                "question_polarity": question_polarity,
                "asked_fact": asked_fact,
                "affirmative_asked_proposition_truth": affirmative_truth,
                "asked_fact_basis": spec["asked_fact_basis"],
                "changed_factor": changed,
                "negated_question_answer": negated_answer,
                "polarity_source": polarity_source,
            }
        )
        row["resolved_slots"] = slots
        row["slot_provenance"] = provenance
        row["negation_semantics"] = materialized
        return row

    def render_pair(self, row: Mapping[str, Any]) -> dict[str, Any]:
        pair_id = str(row["pair_id"])
        operator = str(row["operator"])
        if operator not in self.operator_cells:
            raise ValueError(f"{pair_id}: unsupported operator {operator}")
        if operator in NEGATION_OPERATORS:
            row = self._with_negation_semantics(row)
        result = dict(row)
        result["schema_version"] = "corrective_pair_v1"
        targets: dict[str, dict[str, Any]] = {}
        for cell_id in CELL_IDS:
            canonical = str(row["answers"][cell_id])
            mapping = self.operator_cells[operator][cell_id]
            if mapping["answer"] != canonical:
                raise ValueError(f"{pair_id}/{cell_id}: canonical answer conflicts with operator template")
            pattern_id, override_relation = self._pattern_id_for(row, cell_id)
            pattern = self.patterns[pattern_id]
            variants = pattern["variants"]
            index = int(stable_digest(pair_id + cell_id), 16) % len(variants)
            variant = variants[index]
            values, content_slots, rendered_articles = self._render_values(row, mapping, cell_id=cell_id)
            content_slots &= set(_format_fields(str(variant["text"])))
            body, body_spans = render_format_with_spans(
                str(variant["text"]), values, content_slots=content_slots
            )
            contrast_validation = self._validate_asked_value_placement(
                row=row,
                cell_id=cell_id,
                pattern=pattern,
                variant=variant,
                values=values,
                body=body,
                body_spans=body_spans,
            )
            determiner_validation = self._validate_entity_determiners(
                row=row,
                cell_id=cell_id,
                mapping=mapping,
                pattern_id=pattern_id,
                template=str(variant["text"]),
                values=values,
                body=body,
                body_spans=body_spans,
                rendered_articles=rendered_articles,
            )
            corrective = f"{canonical}, {body}"
            terse = canonical
            wrappers = {
                wrapper_id: template.format(question=row["questions"][cell_id])
                for wrapper_id, template in self.wrappers.items()
            }
            offset = len(canonical) + 2
            corrective_spans = {
                "decision": [{"start": 0, "end": len(canonical), "text": canonical}],
                **{
                    slot: [
                        {
                            "start": span["start"] + offset,
                            "end": span["end"] + offset,
                            "text": span["text"],
                        }
                        for span in spans
                    ]
                    for slot, spans in body_spans.items()
                },
            }
            if contrast_validation.get("body_span") is not None:
                body_span = contrast_validation["body_span"]
                corrective_spans["contrast_clause"] = [
                    {
                        "start": int(body_span["start"]) + offset,
                        "end": int(body_span["end"]) + offset,
                        "text": str(body_span["text"]),
                    }
                ]
            cell = {
                "terse": terse,
                "corrective": corrective,
                "justification_template_id": variant["id"],
                "justification_pattern_id": pattern_id,
                "relation_frame_override": override_relation,
                "wrappers": wrappers,
                "slot_provenance": self._cell_slot_provenance(row, mapping, content_slots),
                "rendered_slot_values": {slot: values[slot] for slot in sorted(content_slots)},
                "entity_articles": rendered_articles,
                "slot_spans": {
                    "terse": {"decision": [{"start": 0, "end": len(canonical), "text": canonical}]},
                    "corrective": corrective_spans,
                },
            }
            validate_training_target(terse, canonical, style="terse")
            validate_training_target(corrective, canonical, style="corrective")
            cell["semantic_validation"] = self._validate_rendered_fact(
                row=row,
                cell_id=cell_id,
                template=str(variant["text"]),
                values=values,
                body=body,
                content_slots=content_slots,
                pattern_id=pattern_id,
                override_relation=override_relation,
            )
            cell["semantic_validation"]["asked_value_contrast"] = contrast_validation
            cell["semantic_validation"]["entity_determiners"] = determiner_validation
            targets[cell_id] = cell
        result["training_targets"] = targets
        return result

    def _validate_asked_value_placement(
        self,
        *,
        row: Mapping[str, Any],
        cell_id: str,
        pattern: Mapping[str, Any],
        variant: Mapping[str, Any],
        values: Mapping[str, str],
        body: str,
        body_spans: Mapping[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        """Require every asked/false value occurrence to lie in its suffix."""

        if self.template_version != "corrective_templates_v3":
            return {"validation_version": "historical_audit_not_applied"}
        asked_slots = {str(value) for value in pattern.get("contrast_slots", [])}
        if not asked_slots:
            return {
                "validation_version": "asked_value_contrast_v1",
                "status": "not_applicable",
                "checked_slots": [],
                "body_span": None,
            }
        clause_template = str(variant["contrast_clause"])
        clause = clause_template.format(**values)
        if not body.endswith(clause):
            raise ValueError(f"{row['pair_id']}/{cell_id}: rendered contrast is not a suffix")
        start = len(body) - len(clause)
        end = len(body)
        for slot in asked_slots:
            spans = body_spans.get(slot, [])
            if not spans or any(int(span["start"]) < start or int(span["end"]) > end for span in spans):
                raise ValueError(
                    f"{row['pair_id']}/{cell_id}: {slot} occurs outside its contrast-clause span"
                )
            rendered_value = str(values[slot])
            occurrence = re.compile(rf"(?<![A-Za-z0-9]){re.escape(rendered_value)}(?![A-Za-z0-9])")
            if any(match.start() < start or match.end() > end for match in occurrence.finditer(body)):
                raise ValueError(
                    f"{row['pair_id']}/{cell_id}: rendered {slot} value appears outside its contrast clause"
                )
        return {
            "validation_version": "asked_value_contrast_v1",
            "status": "pass",
            "checked_slots": sorted(asked_slots),
            "body_span": {"start": start, "end": end, "text": clause},
        }

    def _validate_entity_determiners(
        self,
        *,
        row: Mapping[str, Any],
        cell_id: str,
        mapping: Mapping[str, Any],
        pattern_id: str,
        template: str,
        values: Mapping[str, str],
        body: str,
        body_spans: Mapping[str, list[dict[str, Any]]],
        rendered_articles: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Reject a bare singular countable entity in any fixed v3 frame."""

        if self.template_version != "corrective_templates_v3":
            return {"validation_version": "historical_audit_not_applied"}
        checks: list[dict[str, str]] = []
        raw_article_mapping = mapping.get("article_values", {})
        article_by_entity = {
            str(entity_slot): str(placeholder) for placeholder, entity_slot in raw_article_mapping.items()
        }
        object_slot = mapping.get("object_slot")
        entity_fields = [field for field in ("obj", "obj1", "obj2") if field in body_spans]
        for field in entity_fields:
            source_slot = str(object_slot) if field == "obj" and object_slot else field
            raw_lexeme = str(row["resolved_slots"][source_slot])
            noun_class = entity_noun_class(raw_lexeme, self.templates["grammar"])
            placeholder = article_by_entity.get(field)
            status = "pass"
            if placeholder is not None:
                article_info = rendered_articles.get(placeholder)
                if not isinstance(article_info, Mapping):
                    raise ValueError(f"{row['pair_id']}/{cell_id}: missing rendered article for {field}")
                article = str(article_info.get("rendered_article", ""))
                if noun_class == "singular_countable" and article not in {
                    "a",
                    "an",
                    "the",
                }:
                    raise ValueError(
                        f"{row['pair_id']}/{cell_id}: singular countable noun "
                        f"{raw_lexeme!r} has no determiner"
                    )
                if article_info.get("question_determiner") == "no" and (
                    article_info.get("article_resolution_rule")
                    != "negation_determiner_inherits_affirmative_cell"
                ):
                    raise ValueError(
                        f"{row['pair_id']}/{cell_id}: negation determiner was not resolved structurally"
                    )
            elif pattern_id == "object_absent":
                if "no {obj}" not in template:
                    raise ValueError(
                        f"{row['pair_id']}/{cell_id}: absence frame lacks its explicit no determiner"
                    )
            elif row.get("operator") == "exact_count_change":
                if "true_count" not in body_spans:
                    raise ValueError(f"{row['pair_id']}/{cell_id}: count frame lacks a quantifier")
            elif noun_class == "singular_countable":
                raise ValueError(
                    f"{row['pair_id']}/{cell_id}: singular countable noun "
                    f"{raw_lexeme!r} has no determiner mechanism"
                )
            checks.append(
                {
                    "entity_slot": field,
                    "source_slot": source_slot,
                    "noun_class": noun_class,
                    "status": status,
                }
            )
        return {
            "validation_version": "entity_determiner_v1",
            "status": "pass",
            "checks": checks,
        }

    def _cell_slot_provenance(
        self,
        row: Mapping[str, Any],
        mapping: Mapping[str, Any],
        content_slots: set[str],
    ) -> dict[str, Any]:
        provenance = row["slot_provenance"]
        object_slot = mapping.get("object_slot")
        result = {}
        for slot in sorted(content_slots):
            source_slot = str(object_slot) if slot == "obj" and object_slot else slot
            if source_slot not in provenance:
                raise ValueError(f"{row['pair_id']}: no provenance for rendered slot {source_slot}")
            entry = dict(provenance[source_slot])
            if row.get("operator") == "exact_count_change":
                if slot == "obj":
                    entry["surface_mapping"] = {
                        "source_file": repository_path(self.repo_root, self.count_plurals_path),
                        "json_pointer": f"/forms/{row['resolved_slots']['obj']}",
                    }
                elif slot in {"true_count", "asked_count"}:
                    raw_count = int(row["resolved_slots"][slot])
                    entry["surface_mapping"] = {
                        "source_file": repository_path(self.repo_root, self.count_words_path),
                        "json_pointer": f"/words/{raw_count}",
                    }
            result[slot] = entry
        return result

    def _render_values(
        self,
        row: Mapping[str, Any],
        mapping: Mapping[str, Any],
        *,
        cell_id: str,
    ) -> tuple[dict[str, str], set[str], dict[str, Any]]:
        slots = row["resolved_slots"]
        relations = self.templates["canonical_lexemes"]["relations"]
        if row.get("operator") == "exact_count_change":
            source_lexeme = str(slots["obj"])
            try:
                forms = self.count_forms[source_lexeme]
            except KeyError as exc:
                raise UnrenderablePairError(
                    f"{row['pair_id']}: counted lexeme {source_lexeme!r} is absent from the frozen plural map"
                ) from exc
            true_count = int(slots["true_count"])
            asked_count = int(slots["asked_count"])
            try:
                true_word = self.count_words[true_count]
                asked_word = self.count_words[asked_count]
            except KeyError as exc:
                raise UnrenderablePairError(
                    f"{row['pair_id']}: count {exc.args[0]!r} is absent from the frozen word map"
                ) from exc
            return (
                {
                    "obj": (forms["singular"] if true_count == 1 else forms["plural"]),
                    "true_count": "no" if true_count == 0 else true_word,
                    "asked_count": asked_word,
                    "count_be": "is" if true_count == 1 else "are",
                },
                {"obj", "true_count", "asked_count"},
                {},
            )
        values: dict[str, str] = {}
        content_slots: set[str] = set()
        for key, raw_value in slots.items():
            if key == "fact_polarity" or key == "entity_articles" or key.startswith("source_"):
                continue
            value = (
                relations.get(str(raw_value), str(raw_value))
                if key in {"true_rel", "asked_rel"}
                else str(raw_value)
            )
            values[key] = value
            content_slots.add(key)
        object_slot = mapping.get("object_slot")
        if object_slot:
            values["obj"] = str(slots[object_slot])
            content_slots = {"obj"}
        if "obj" in values:
            grammar_values = object_grammar(values["obj"], self.templates["grammar"])
            if self.template_version == "corrective_templates_v1":
                grammar_values.update(legacy_object_article(values["obj"], self.templates["grammar"]))
            values.update(grammar_values)
        if "obj1" in values:
            grammar = object_grammar(values["obj1"], self.templates["grammar"])
            values["obj1_be"] = grammar["obj_be"]
            values["obj1_appear"] = grammar["obj_appear"]
        raw_article_mapping = mapping.get("article_values", {})
        if not isinstance(raw_article_mapping, Mapping):
            raise ValueError(f"{row['pair_id']}/{cell_id}: invalid article_values")
        if self.template_version == "corrective_templates_v1":
            return values, content_slots, {}
        entity_articles = slots.get("entity_articles")
        if not isinstance(entity_articles, Mapping):
            raise ValueError(f"{row['pair_id']}: resolved entity_articles is required")
        cell_articles = entity_articles.get(cell_id)
        if not isinstance(cell_articles, Mapping):
            raise ValueError(f"{row['pair_id']}/{cell_id}: missing entity articles")
        article_provenance = row.get("slot_provenance", {}).get("entity_articles", {})
        rendered_articles: dict[str, Any] = {}
        for placeholder, raw_entity_slot in raw_article_mapping.items():
            entity_slot = str(raw_entity_slot)
            reference = cell_articles.get(entity_slot)
            if not isinstance(reference, Mapping):
                raise ValueError(f"{row['pair_id']}/{cell_id}: no stored article for {entity_slot}")
            article_key = (
                "resolved_article"
                if self.template_version == "corrective_templates_v3"
                else "question_article"
            )
            if article_key not in reference:
                raise ValueError(f"{row['pair_id']}/{cell_id}: missing {article_key} for {entity_slot}")
            article = str(reference[article_key])
            if article not in {"", "a", "an", "the"}:
                raise ValueError(f"{row['pair_id']}/{cell_id}: invalid stored article {article!r}")
            values[str(placeholder)] = f"{article} " if article else ""
            source = (
                article_provenance.get(cell_id, {}).get(entity_slot)
                if isinstance(article_provenance, Mapping)
                else None
            )
            rendered_articles[str(placeholder)] = {
                **dict(reference),
                "rendered_article": article,
                "rendered_prefix": values[str(placeholder)],
                "entity_slot": entity_slot,
                "provenance": source,
            }
        required_article_fields = {
            field
            for pattern in self.patterns.values()
            for variant in pattern["variants"]
            for field in _format_fields(str(variant["text"]))
            if field.endswith("_article")
        }
        unknown = set(raw_article_mapping) - required_article_fields
        if unknown:
            raise ValueError(f"{row['pair_id']}/{cell_id}: unknown article placeholders {sorted(unknown)}")
        return values, content_slots, rendered_articles

    def _validate_rendered_fact(
        self,
        *,
        row: Mapping[str, Any],
        cell_id: str,
        template: str,
        values: Mapping[str, str],
        body: str,
        content_slots: set[str],
        pattern_id: str,
        override_relation: str | None,
    ) -> dict[str, Any]:
        # This is a structural parse, not an NLP heuristic: the renderer knows
        # the exact frozen frame and exact slot substitutions.  Reconstructing
        # the body from those values must recover it byte for byte.
        if template.format(**values) != body:
            raise ValueError(f"{row['pair_id']}/{cell_id}: rendered fact did not round-trip")
        parsed = parse_rendered_template_with_values(template, body, values)
        mismatched_slots = {
            slot: {"parsed": parsed.get(slot), "expected": values[slot]}
            for slot in content_slots
            if parsed.get(slot) != values[slot]
        }
        if mismatched_slots:
            raise ValueError(f"{row['pair_id']}/{cell_id}: parsed fact slots disagree: {mismatched_slots}")
        literal_words = set(content_words(template.format(**{key: "" for key in _format_fields(template)})))
        slot_words = {word for slot in content_slots for word in content_words(str(values[slot]))}
        grammar_words = {
            word
            for slot, value in values.items()
            if slot not in content_slots
            for word in content_words(value)
        }
        unexplained = set(content_words(body)) - literal_words - slot_words - grammar_words
        if unexplained:
            raise ValueError(
                f"{row['pair_id']}/{cell_id}: target has untraceable words {sorted(unexplained)}"
            )
        true_relation = row.get("resolved_slots", {}).get("true_rel")
        asked_relation = row.get("resolved_slots", {}).get("asked_rel")
        canonical_relations = self.templates["canonical_lexemes"]["relations"]
        if true_relation is not None and true_relation not in canonical_relations:
            if override_relation != true_relation:
                raise ValueError(
                    f"{row['pair_id']}/{cell_id}: relation {true_relation!r} has no selected frame override"
                )
            declared = self.patterns[pattern_id].get("relation")
            if declared != true_relation:
                raise ValueError(f"{row['pair_id']}/{cell_id}: override pattern relation drifted")
        if (
            asked_relation is not None
            and "asked_rel" in content_slots
            and asked_relation not in canonical_relations
        ):
            if asked_relation != true_relation or override_relation != true_relation:
                raise ValueError(
                    f"{row['pair_id']}/{cell_id}: asked relation {asked_relation!r} has no canonical lexeme"
                )
        if row.get("operator") in NEGATION_OPERATORS:
            result = self._validate_negation_polarity(row=row, cell_id=cell_id)
            result["relation_frame_override"] = override_relation
            return result
        return {
            "validation_version": "fact_round_trip_v2",
            "fact_matches_stored_slots": True,
            "canonical_answer": row["answers"][cell_id],
            "answer_consistent": True,
            "relation_frame_override": override_relation,
        }

    @staticmethod
    def _validate_negation_polarity(*, row: Mapping[str, Any], cell_id: str) -> dict[str, Any]:
        """Validate negation truth from stored structure, never question text."""
        pair_id = str(row["pair_id"])
        operator = str(row["operator"])
        spec = NEGATION_POLARITY_SPECS[operator]
        stored = row.get("negation_semantics")
        if not isinstance(stored, Mapping):
            raise ValueError(f"{pair_id}: negation_semantics must be materialized")
        changed = stored.get("changed_factor")
        if not isinstance(changed, Mapping) or (
            changed.get("slot") != "polarity"
            or changed.get("from") != spec["changed_from"]
            or changed.get("to") != spec["changed_to"]
        ):
            raise ValueError(f"{pair_id}: stored negation polarity metadata drifted")
        expected_polarities = _candidate_question_polarities(changed, pair_id=pair_id)
        if stored.get("question_polarity") != expected_polarities:
            raise ValueError(f"{pair_id}: invalid stored cell polarity metadata")
        asked_fact = stored.get("asked_fact")
        if not isinstance(asked_fact, Mapping):
            raise ValueError(f"{pair_id}: stored asked_fact is missing")
        affirmative_truth = _affirmative_asked_fact_truth(
            pair_id=pair_id,
            slots=row["resolved_slots"],
            asked_fact=asked_fact,
        )
        if stored.get("affirmative_asked_proposition_truth") is not affirmative_truth:
            raise ValueError(f"{pair_id}: stored proposition truth drifted")
        expected_q2 = "No" if affirmative_truth else "Yes"
        if stored.get("negated_question_answer") != expected_q2:
            raise ValueError(f"{pair_id}: stored negated-question answer is inconsistent")
        polarity_source = str(stored.get("polarity_source"))
        actual_fact_polarity = row.get("resolved_slots", {}).get("fact_polarity")
        if actual_fact_polarity != spec["resolved_fact_polarity"]:
            raise ValueError(
                f"{pair_id}: resolved fact polarity {actual_fact_polarity!r} does not match {operator}"
            )
        question_polarity = str(expected_polarities[cell_id])
        expected_truth = affirmative_truth if question_polarity == "affirmative" else not affirmative_truth
        expected_answer = "Yes" if expected_truth else "No"
        canonical = str(row["answers"][cell_id])
        if expected_answer != canonical:
            raise ValueError(
                f"{pair_id}/{cell_id}: polarity-derived answer {expected_answer} "
                f"does not match canonical {canonical}"
            )
        return {
            "validation_version": "negation_polarity_aware_v2",
            "fact_matches_stored_slots": True,
            "asked_fact_basis": spec["asked_fact_basis"],
            "affirmative_asked_proposition_truth": affirmative_truth,
            "question_polarity": question_polarity,
            "expected_answer": expected_answer,
            "canonical_answer": canonical,
            "answer_consistent": True,
            "polarity_source": polarity_source,
            "agreement_metric_definition": (
                "fact correctness; decision-token correctness is reported separately for negation"
            ),
        }


def validate_training_target(target: str, canonical: str, *, style: str) -> None:
    if canonical not in CANONICAL_ANSWERS:
        raise ValueError(f"non-canonical answer {canonical!r}")
    if not target or target[0].isspace() or target != target.lstrip():
        raise ValueError("training target must not have leading whitespace")
    if target.startswith("yes") or target.startswith("no"):
        raise ValueError("lowercase answer reached a training target")
    if style == "terse" and target != canonical:
        raise ValueError("terse target must equal its canonical answer")
    if style == "corrective" and not target.startswith(f"{canonical}, "):
        raise ValueError("corrective target must begin with canonical answer and comma")


def _format_fields(template: str) -> list[str]:
    return [field for _, field, _, _ in Formatter().parse(template) if field]


def render_format_with_spans(
    template: str, values: Mapping[str, str], *, content_slots: set[str]
) -> tuple[str, dict[str, list[dict[str, Any]]]]:
    output = ""
    spans: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for literal, field, format_spec, conversion in Formatter().parse(template):
        if format_spec or conversion:
            raise ValueError("format specs and conversions are forbidden in frozen templates")
        output += literal
        if field is None:
            continue
        if field not in values:
            raise ValueError(f"template requires unavailable slot {field!r}")
        rendered = str(values[field])
        start = len(output)
        output += rendered
        if field in content_slots:
            spans[field].append({"start": start, "end": len(output), "text": rendered})
    return output, dict(spans)


def parse_rendered_template_with_values(
    template: str, rendered: str, expected_values: Mapping[str, str]
) -> dict[str, str]:
    """Parse an exact frozen frame using its known, unambiguous slot values."""
    parts: list[str] = []
    seen: set[str] = set()
    for literal, field, format_spec, conversion in Formatter().parse(template):
        if format_spec or conversion:
            raise ValueError("unsupported template formatting")
        parts.append(re.escape(literal))
        if field is None:
            continue
        if field not in expected_values:
            raise ValueError(f"missing expected template value {field!r}")
        if field in seen:
            parts.append(f"(?P={field})")
        else:
            parts.append(f"(?P<{field}>{re.escape(str(expected_values[field]))})")
            seen.add(field)
    match = re.fullmatch("".join(parts), rendered)
    if match is None:
        raise ValueError(f"rendered fact does not match stored slot values: {rendered!r}")
    return match.groupdict()


def object_grammar(obj: str, grammar: Mapping[str, Any]) -> dict[str, str]:
    noun_class = entity_noun_class(obj, grammar)
    if noun_class == "plural":
        return {"obj_be": "are", "obj_appear": "appear"}
    if noun_class == "mass":
        return {"obj_be": "is", "obj_appear": "appears"}
    return {"obj_be": "is", "obj_appear": "appears"}


def legacy_object_article(obj: str, grammar: Mapping[str, Any]) -> dict[str, str]:
    """Reproduce v1's inferred article for the before/after audit only."""

    normalized = obj.strip().lower()
    grammar_values = object_grammar(obj, grammar)
    if grammar_values["obj_be"] == "are" or normalized in {
        str(value).lower() for value in grammar["mass_lexemes"]
    }:
        return {"obj_article": ""}
    article = "an" if normalized[:1] in str(grammar["vowel_initials"]) else "a"
    return {"obj_article": f"{article} "}


def content_words(value: str) -> list[str]:
    return [word.lower() for word in re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", value)]
