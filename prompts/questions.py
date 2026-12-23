"""Deterministic natural-language templates for typed minimal pairs."""

from __future__ import annotations


IRREGULAR_PLURALS = {
    "person": "people",
    "man": "men",
    "woman": "women",
    "child": "children",
    "mouse": "mice",
}

NUMBER_WORDS = {
    0: "zero",
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}

RELATION_PHRASES = {
    "left_of": "to the left of",
    "right_of": "to the right of",
    "above": "above",
    "below": "below",
    "on": "on",
    "under": "under",
    "near": "near",
    "far_from": "far from",
    "inside": "inside",
    "in_front_of": "in front of",
    "behind": "behind",
    "overlapping": "overlapping",
}


def existence_question(object_name: str) -> str:
    return f"Is there {indefinite_article(object_name)} {object_name} in the image?"


def negated_existence_question(object_name: str) -> str:
    return f"Is there no {object_name} in the image?"


def attribute_question(object_name: str, attribute: str) -> str:
    return f"Is the {object_name} {attribute}?"


def attribute_existence_question(object_name: str, attribute: str) -> str:
    return f"Is there {indefinite_article(attribute)} {attribute} {object_name} in the image?"


def negated_attribute_question(object_name: str, attribute: str) -> str:
    return f"Is the {object_name} not {attribute}?"


def spatial_question(subject: str, relation: str, object_name: str) -> str:
    phrase = relation_phrase(relation)
    return f"In the image, is the {subject} {phrase} the {object_name}?"


def negated_spatial_question(subject: str, relation: str, object_name: str) -> str:
    phrase = relation_phrase(relation)
    return f"In the image, is the {subject} not {phrase} the {object_name}?"


def spatial_existence_question(subject: str, relation: str, object_name: str) -> str:
    phrase = relation_phrase(relation)
    return (
        f"In the image, is there {indefinite_article(subject)} {subject} "
        f"{phrase} {indefinite_article(object_name)} {object_name}?"
    )


def negated_spatial_existence_question(subject: str, relation: str, object_name: str) -> str:
    phrase = relation_phrase(relation)
    return f"In the image, is there no {subject} {phrase} {indefinite_article(object_name)} {object_name}?"


def exact_count_question(object_name: str, count: int) -> str:
    noun = object_name if count == 1 else pluralize(object_name)
    count_text = NUMBER_WORDS.get(count, str(count))
    if count == 1:
        return f"Is there exactly one {noun} in the image?"
    return f"Are there exactly {count_text} {noun} in the image?"


def relation_phrase(relation: str) -> str:
    try:
        return RELATION_PHRASES[relation]
    except KeyError as exc:
        raise ValueError(f"unsupported relation {relation!r}") from exc


def pluralize(noun: str) -> str:
    normalized = noun.strip()
    lower = normalized.lower()
    if lower in IRREGULAR_PLURALS:
        plural = IRREGULAR_PLURALS[lower]
        return plural if normalized.islower() else plural.capitalize()
    if lower.endswith(("s", "x", "z", "ch", "sh")):
        return normalized + "es"
    if lower.endswith("y") and len(lower) > 1 and lower[-2] not in "aeiou":
        return normalized[:-1] + "ies"
    return normalized + "s"


def indefinite_article(noun: str) -> str:
    return "an" if noun.strip().lower()[:1] in "aeiou" else "a"
