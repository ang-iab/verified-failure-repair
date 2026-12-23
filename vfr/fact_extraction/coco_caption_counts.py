"""Conservative noun-phrase count extraction from COCO human captions."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from vfr.annotation_converters.normalize import canonicalize_object_name


NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

VAGUE_QUANTITIES = {
    "many",
    "several",
    "some",
    "group",
    "bunch",
    "crowd",
    "lots",
    "multiple",
    "various",
    "couple",
}

MASS_OR_UNSAFE_NOUNS = {
    "air",
    "background",
    "broccoli",
    "cheese",
    "chicken",
    "floor",
    "food",
    "grass",
    "guacamole",
    "meat",
    "rice",
    "sand",
    "sauce",
    "sky",
    "snow",
    "traffic",
    "wall",
    "water",
}

COMPOUND_OBJECT_MODIFIERS = {
    "baseball",
    "bike",
    "bicycle",
    "broccoli",
    "cheese",
    "coffee",
    "tennis",
}

SAFE_COUNTABLE_HEADS = {
    "airplane",
    "apple",
    "backpack",
    "banana",
    "baseball bat",
    "baseball glove",
    "bed",
    "bench",
    "bicycle",
    "bird",
    "boat",
    "book",
    "bottle",
    "bowl",
    "bus",
    "cake",
    "car",
    "carrot",
    "cat",
    "chair",
    "clock",
    "couch",
    "cow",
    "cup",
    "dog",
    "donut",
    "elephant",
    "field",
    "fire hydrant",
    "fork",
    "frisbee",
    "giraffe",
    "handbag",
    "horse",
    "hot dog",
    "keyboard",
    "kite",
    "knife",
    "lane",
    "laptop",
    "microwave",
    "motorcycle",
    "oven",
    "parking meter",
    "path",
    "person",
    "pizza",
    "plate",
    "refrigerator",
    "remote",
    "sandwich",
    "sheep",
    "sign",
    "sink",
    "skateboard",
    "skis",
    "snowboard",
    "spoon",
    "sports ball",
    "street",
    "suitcase",
    "surfboard",
    "table",
    "television",
    "tennis racket",
    "toaster",
    "toilet",
    "toothbrush",
    "traffic light",
    "train",
    "truck",
    "umbrella",
    "vase",
    "zebra",
}

MULTIWORD_HEADS = {
    "baseball bat",
    "baseball glove",
    "dining table",
    "fire hydrant",
    "hot dog",
    "parking meter",
    "sports ball",
    "stop sign",
    "teddy bear",
    "tennis racket",
    "traffic light",
    "wine glass",
}

STOP_WORDS = {
    "at",
    "beside",
    "by",
    "for",
    "from",
    "in",
    "inside",
    "into",
    "near",
    "next",
    "of",
    "on",
    "onto",
    "outside",
    "over",
    "through",
    "to",
    "under",
    "with",
    "without",
}

VERB_STOPS = {
    "are",
    "appears",
    "covered",
    "has",
    "is",
    "laying",
    "lined",
    "looking",
    "playing",
    "ride",
    "rides",
    "riding",
    "running",
    "sitting",
    "stand",
    "standing",
    "stands",
    "topped",
    "walking",
    "wearing",
}


@dataclass(frozen=True)
class NounPhrase:
    surface: str
    head: str
    modifiers: List[str]
    count: Optional[int]
    count_source: Optional[str]
    is_countable: bool
    is_safe_for_counting: bool
    skip_reason: Optional[str]
    caption_index: int
    source_caption: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "surface": self.surface,
            "head": self.head,
            "modifiers": list(self.modifiers),
            "count": self.count,
            "count_source": self.count_source,
            "is_countable": self.is_countable,
            "is_safe_for_counting": self.is_safe_for_counting,
            "skip_reason": self.skip_reason,
            "caption_index": self.caption_index,
        }


def extract_consensus_counts_with_skips(
    captions: Iterable[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return safe count facts plus phrase-level skip records.

    The extractor first creates noun phrases and uses the phrase head for
    counting. Object-looking words inside modifiers are never counted directly.
    """
    exact_votes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    ambiguous: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    skip_records: List[Dict[str, Any]] = []

    for caption_index, caption in enumerate(captions):
        phrases = extract_noun_phrases(str(caption), caption_index)
        per_caption_counts: Dict[str, int] = defaultdict(int)
        per_caption_votes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for phrase in phrases:
            canonical = canonicalize_object_name(phrase.head)
            if phrase.skip_reason:
                skip_records.append(_skip_record(canonical, phrase, phrase.skip_reason))
                ambiguous[canonical].append(
                    {
                        "reason": phrase.skip_reason,
                        "caption_index": caption_index,
                        "caption": str(caption),
                        "noun_phrase": phrase.to_dict(),
                    }
                )
                continue
            if phrase.count is None:
                continue
            per_caption_counts[canonical] += phrase.count
            per_caption_votes[canonical].append(
                {
                    "source_phrase": phrase.surface,
                    "noun_phrase": phrase.to_dict(),
                    "count_source": phrase.count_source,
                }
            )
        for canonical, count in per_caption_counts.items():
            phrase_votes = per_caption_votes[canonical]
            exact_votes[canonical].append(
                {
                    "count": count,
                    "caption_index": caption_index,
                    "caption": str(caption),
                    "source_phrase": " + ".join(item["source_phrase"] for item in phrase_votes),
                    "noun_phrase": phrase_votes[0]["noun_phrase"],
                    "count_source": phrase_votes[0]["count_source"],
                    "phrase_votes": phrase_votes,
                }
            )

    results = []
    for canonical in sorted(exact_votes):
        votes = exact_votes[canonical]
        counts = {vote["count"] for vote in votes}
        if len(counts) != 1:
            skip_records.extend(_aggregate_skip_records(canonical, votes, "conflicting_caption_counts"))
            continue
        if canonical in ambiguous:
            reason = ambiguous[canonical][0]["reason"]
            skip_records.extend(_aggregate_skip_records(canonical, votes, reason))
            continue
        count = next(iter(counts))
        if count < 1:
            continue
        representative = votes[0]["noun_phrase"]
        results.append(
            {
                "name": canonical,
                "count": count,
                "count_source": "coco_human_captions",
                "count_reliability": "high_under_project_policy",
                "votes": [
                    {
                        "count": vote["count"],
                        "caption_index": vote["caption_index"],
                        "caption": vote["caption"],
                        "source_phrase": vote["source_phrase"],
                        "count_source": vote["count_source"],
                        "noun_phrase": vote["noun_phrase"],
                    }
                    for vote in votes
                ],
                "parsing": {
                    "source_phrase": representative["surface"],
                    "head_noun": canonical,
                    "modifiers": representative["modifiers"],
                    "count_source": votes[0]["count_source"],
                    "count_confidence": "caption_consensus",
                    "caption_votes": votes,
                    "skip_reason": None,
                },
            }
        )
    return results, skip_records


def extract_noun_phrases(caption: str, caption_index: int = 0) -> List[NounPhrase]:
    tokens = _tokenize(caption)
    phrases: List[NounPhrase] = []
    occupied: set[int] = set()

    for index, token in enumerate(tokens):
        count = None
        count_source = None
        is_vague = False
        if token in {"a", "an"}:
            count = 1
            count_source = "article_a"
        elif token.isdigit() and 1 <= int(token) <= 10:
            count = int(token)
            count_source = "explicit_number"
        elif token in NUMBER_WORDS:
            count = NUMBER_WORDS[token]
            count_source = "one" if token == "one" else "explicit_number"
        elif token in VAGUE_QUANTITIES:
            is_vague = True
        else:
            continue

        phrase_tokens, used = _collect_phrase_tokens(tokens, index + 1)
        if not phrase_tokens:
            continue
        occupied.update(used)
        phrase = _build_phrase(
            token,
            phrase_tokens,
            count=None if is_vague else count,
            count_source=None if is_vague else count_source,
            caption_index=caption_index,
            source_caption=caption,
            forced_skip_reason="vague_quantity" if is_vague else None,
        )
        phrases.append(phrase)

    phrases.extend(_unquantified_plural_phrases(tokens, occupied, caption, caption_index))
    return phrases


def _collect_phrase_tokens(
    tokens: List[str], start_index: int, max_length: int = 6
) -> Tuple[List[str], List[int]]:
    phrase: List[str] = []
    used: List[int] = []
    index = start_index
    while index < len(tokens) and len(phrase) < max_length:
        token = tokens[index]
        if token in {"a", "an"} or token in NUMBER_WORDS or token.isdigit():
            break
        if token in VAGUE_QUANTITIES:
            break
        if token in VERB_STOPS and not (phrase[-1:] == ["and"] and token == "walking"):
            break
        if token in STOP_WORDS and token != "of":
            break
        if token == "and":
            next_token = tokens[index + 1] if index + 1 < len(tokens) else ""
            if next_token != "walking":
                break
            phrase.append(token)
            used.append(index)
            index += 1
            continue
        phrase.append(token)
        used.append(index)
        if token == "of":
            index += 1
            while index < len(tokens) and len(phrase) < max_length:
                if tokens[index] in STOP_WORDS or tokens[index] in VERB_STOPS:
                    break
                phrase.append(tokens[index])
                used.append(index)
                index += 1
            break
        index += 1
    return phrase, used


def _build_phrase(
    quantity_token: str,
    phrase_tokens: List[str],
    count: Optional[int],
    count_source: Optional[str],
    caption_index: int,
    source_caption: str,
    forced_skip_reason: Optional[str] = None,
) -> NounPhrase:
    surface = " ".join([quantity_token] + phrase_tokens)
    head_tokens = list(phrase_tokens)
    if "of" in head_tokens:
        head_tokens = head_tokens[: head_tokens.index("of")]
    head_tokens = [token for token in head_tokens if token != "and"]
    if not head_tokens:
        head = ""
        modifiers: List[str] = []
    else:
        multiword_head = _match_multiword_head(head_tokens)
        if multiword_head:
            head = multiword_head
            modifiers = head_tokens[: -len(multiword_head.split())]
        else:
            head = _singularize(head_tokens[-1])
            modifiers = head_tokens[:-1]
    canonical_head = canonicalize_object_name(head)
    canonical_modifiers = {
        canonicalize_object_name(_singularize(modifier)) for modifier in modifiers if modifier != "and"
    }
    is_countable = canonical_head in SAFE_COUNTABLE_HEADS
    skip_reason = forced_skip_reason
    if skip_reason is None and canonical_head in MASS_OR_UNSAFE_NOUNS:
        skip_reason = "mass_or_food_substance"
    if skip_reason is None and not is_countable:
        skip_reason = "unsafe_count_source"
    if skip_reason is None and canonical_modifiers & COMPOUND_OBJECT_MODIFIERS:
        skip_reason = "compound_modifier_contains_object_word"
    return NounPhrase(
        surface=surface,
        head=canonical_head,
        modifiers=[modifier for modifier in modifiers if modifier != "and"],
        count=count,
        count_source=count_source,
        is_countable=is_countable,
        is_safe_for_counting=skip_reason is None,
        skip_reason=skip_reason,
        caption_index=caption_index,
        source_caption=source_caption,
    )


def _unquantified_plural_phrases(
    tokens: List[str], occupied: set[int], caption: str, caption_index: int
) -> List[NounPhrase]:
    phrases = []
    for index, token in enumerate(tokens):
        if index in occupied:
            continue
        singular = _singularize(token)
        canonical = canonicalize_object_name(singular)
        if singular == token:
            continue
        if canonical not in SAFE_COUNTABLE_HEADS:
            continue
        phrases.append(
            NounPhrase(
                surface=token,
                head=canonical,
                modifiers=[],
                count=None,
                count_source=None,
                is_countable=True,
                is_safe_for_counting=False,
                skip_reason="unquantified_plural",
                caption_index=caption_index,
                source_caption=caption,
            )
        )
    return phrases


def _match_multiword_head(tokens: List[str]) -> Optional[str]:
    for size in (3, 2):
        if len(tokens) < size:
            continue
        candidate = " ".join(_singularize(token) for token in tokens[-size:])
        canonical = canonicalize_object_name(candidate)
        if canonical in MULTIWORD_HEADS or canonical in SAFE_COUNTABLE_HEADS:
            return canonical
    return None


def _skip_record(canonical: str, phrase: NounPhrase, reason: str) -> Dict[str, Any]:
    return {
        "failure_type": "counting_comparison",
        "candidate_question": _candidate_count_question(canonical, phrase.count),
        "skip_reason": reason,
        "source_caption": phrase.source_caption,
        "metadata": {
            "caption_index": phrase.caption_index,
            "canonical_name": canonical,
            "noun_phrase": phrase.to_dict(),
        },
    }


def _aggregate_skip_records(canonical: str, votes: List[Dict[str, Any]], reason: str) -> List[Dict[str, Any]]:
    return [
        {
            "failure_type": "counting_comparison",
            "candidate_question": _candidate_count_question(canonical, vote["count"]),
            "skip_reason": reason,
            "source_caption": vote["caption"],
            "metadata": {
                "caption_index": vote["caption_index"],
                "canonical_name": canonical,
                "noun_phrase": vote["noun_phrase"],
                "caption_votes": votes,
            },
        }
        for vote in votes
    ]


def _candidate_count_question(name: str, count: Optional[int]) -> Optional[str]:
    if count is None:
        return None
    if count == 1:
        return f"Is there exactly one {name} in the image?"
    return f"Are there exactly {count} {name}s in the image?"


def _tokenize(caption: str) -> List[str]:
    lowered = caption.lower().replace("-", " ")
    normalized = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return normalized.split()


def _singularize(term: str) -> str:
    irregular = {
        "bicycles": "bicycle",
        "children": "child",
        "geese": "goose",
        "men": "man",
        "mice": "mouse",
        "people": "person",
        "skis": "skis",
        "women": "woman",
    }
    if term in irregular:
        return irregular[term]
    if term.endswith("ies") and len(term) > 3:
        return term[:-3] + "y"
    if term.endswith(("ches", "shes", "xes", "zes")) and len(term) > 4:
        return term[:-2]
    if term.endswith("s") and not term.endswith("ss") and len(term) > 3:
        return term[:-1]
    return term
