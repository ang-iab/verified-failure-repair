"""Seeded VAL paraphrases with the amended count range 1 through 7."""

from copy import deepcopy
import hashlib
import json
import random
import yaml

from .corrective_targets import CorrectiveRenderer, EXPECTED_OPERATOR, FAILURE_TYPES as TYPES
from .question_only import counting_features
from .io import ROOT, records


def digest(seed, purpose, pair_id):
    return hashlib.sha256(f"{seed}|{purpose}|{pair_id}".encode()).hexdigest()


def false_count(pair_id, true_count, spec):
    support = spec["false_count_values"]
    if support != list(range(1, 8)) or type(true_count) is not int or true_count not in support:
        raise ValueError("Count outside the approved integer support")
    allowed = [n for n in support if n != true_count]
    rng = random.Random(int(digest(spec["seed"], "false_count", pair_id), 16))
    return rng.choice(allowed)


def surface_assignment(pairs, spec):
    result = {}
    for typ in TYPES:
        selected = [p for p in pairs if p["failure_type"] == typ]
        selected.sort(key=lambda p: (digest(spec["seed"], "surface", p["pair_id"]), str(p["pair_id"])))
        for i, pair in enumerate(selected):
            result[str(pair["pair_id"])] = i % len(spec["templates"][typ])
    return result


def entity(pair, cell, slot, lexeme, modifier="", negative=False):
    ref = pair["resolved_slots"]["entity_articles"][cell][slot]
    if ref["entity_lexeme"] != lexeme or ref["modified_entity_text"] != (modifier + lexeme):
        raise ValueError(f"{pair['pair_id']}/{cell}: entity binding drift")
    if ref["noun_class"] not in ("singular_countable", "mass", "plural"):
        raise ValueError("Unknown materialized noun class")
    span = ref.get("determiner_span")
    if span and pair["questions"][cell][span["start"] : span["end"]] != span["text"]:
        raise ValueError("Question-side determiner span changed")
    if negative:
        if ref["question_determiner"] != "no":
            raise ValueError("Negated cell lacks its stored no determiner")
        article = "no"
    else:
        article = ref["question_article"]
        if article not in ("", "a", "an", "the"):
            raise ValueError("Unsupported question-side article")
    if not article and ref["noun_class"] == "singular_countable":
        raise ValueError("Singular countable entity has no stored determiner")
    return (" ".join(x for x in (article, modifier + lexeme) if x), ref["noun_class"])


def validate_original(pair, cell, body, spatial=False):
    prefix = "In the image, is there " if spatial else "Is there "
    suffix = "?" if spatial else " in the image?"
    if pair["questions"][cell] != prefix + body + suffix:
        raise ValueError(f"{pair['pair_id']}/{cell}: stored slots do not reproduce original question")


def render_cell(pair, cell, surface, spec, plurals):
    typ = pair["failure_type"]
    slots = pair["resolved_slots"]
    if pair["answers"][cell] != pair["stored_answers"][cell].capitalize():
        raise ValueError("Canonical/stored answer disagreement")
    if typ != "negation_discourse" and pair["operator"] != EXPECTED_OPERATOR[typ]:
        raise ValueError("Wrong operator for type")
    frame = spec["templates"][typ][surface]
    details = {"source_cell": cell, "surface_index": surface}
    if typ == "counting_comparison":
        true = slots["true_count"]
        asked = false_count(pair["pair_id"], true, spec)
        number = true if cell == "q1" else asked
        old = counting_features(pair["questions"][cell])
        old_expected = true if cell == "q1" else slots["asked_count"]
        if int(old["asked_number"]) != old_expected or slots["asked_count"] == true:
            raise ValueError("Original counting slot/contrast disagreement")
        if slots["obj"] not in plurals:
            raise ValueError("No explicit counted-object plural")
        fields = {"plural_noun": plurals[slots["obj"]]["plural"], "n": number}
        expected = "Yes" if number == true else "No"
        details.update(
            original_asked_count=slots["asked_count"],
            probe_false_count=asked,
            asked_count=number,
            true_count=true,
            counted_lexeme=slots["obj"],
        )
    elif typ == "object_existence":
        obj = slots["present_obj"] if cell == "q1" else slots["absent_obj"]
        if slots["present_obj"] == slots["absent_obj"]:
            raise ValueError("Identical existence contrast")
        text, _ = entity(pair, cell, "obj", obj)
        validate_original(pair, cell, text)
        fields = {"entity": text}
        expected = "Yes" if cell == "q1" else "No"
    elif typ == "attribute_swap":
        color = slots["true_color"] if cell == "q1" else slots["asked_color"]
        if slots["true_color"] == slots["asked_color"]:
            raise ValueError("Identical color contrast")
        text, _ = entity(pair, cell, "obj", slots["obj"], modifier=color + " ")
        validate_original(pair, cell, text)
        article = slots["entity_articles"][cell]["obj"]["question_article"]
        fields = {"article": article + " " if article else "", "color": color, "object": slots["obj"]}
        expected = "Yes" if color == slots["true_color"] else "No"
    elif typ == "spatial_relation":
        relation = slots["true_rel"] if cell == "q1" else slots["asked_rel"]
        if slots["true_rel"] == slots["asked_rel"]:
            raise ValueError("Identical relation contrast")
        first, _ = entity(pair, cell, "obj1", slots["obj1"])
        second, _ = entity(pair, cell, "obj2", slots["obj2"])
        fields = {"entity1": first, "entity2": second, "relation": spec["relation_lexemes"][relation]}
        validate_original(pair, cell, f"{first} {fields['relation']} {second}", spatial=True)
        expected = "Yes" if relation == slots["true_rel"] else "No"
    elif typ == "negation_discourse":
        # Reuse the frozen polarity validator; do not infer truth from wording.
        CorrectiveRenderer._validate_negation_polarity(row=pair, cell_id=cell)
        semantics = pair["negation_semantics"]
        asked = semantics["asked_fact"]
        negative = semantics["question_polarity"][cell] == "negated"
        kind = asked["kind"]
        if kind == "spatial_relation":
            first, noun_class = entity(pair, cell, "obj1", asked["obj1"], negative=negative)
            second, _ = entity(pair, cell, "obj2", asked["obj2"])
            relation = asked["asked_rel"]
            overrides = (
                spec["plural_relation_relative_clause_overrides"]
                if noun_class == "plural"
                else spec["relation_relative_clause_overrides"]
            )
            phrase = overrides[relation] if relation in overrides else spec["relation_lexemes"][relation]
            body = f"{first} {phrase} {second}"
            original_phrase = "overlapping" if relation in overrides else phrase
            validate_original(pair, cell, f"{first} {original_phrase} {second}", spatial=True)
        else:
            modifier = asked["asked_color"] + " " if kind == "attribute" else ""
            body, noun_class = entity(pair, cell, "obj", asked["obj"], modifier, negative)
            validate_original(pair, cell, body)
        verb = "are" if noun_class == "plural" else "is"
        fields = {"proposition": f"there {verb} {body} in the image"}
        truth = semantics["affirmative_asked_proposition_truth"]
        expected = "Yes" if (not truth if negative else truth) else "No"
        details.update(polarity=semantics["question_polarity"][cell], asked_fact=deepcopy(asked))
    else:
        raise ValueError("Unknown failure type")
    if pair["answers"][cell] != expected:
        raise ValueError("Proposition-derived answer disagrees with frozen label")
    question = frame.format(**fields)
    if question != question.strip() or "\n" in question or question == pair["questions"][cell]:
        raise ValueError("Invalid or unchanged rephrased question")
    details["fields"] = fields
    return question, details


def build_pairs(original, train_questions, spec, plurals):
    assignments = surface_assignment(original, spec)
    results = []
    cells = []
    checked = 0
    for pair in original:
        surface = assignments[str(pair["pair_id"])]
        new = deepcopy(pair)
        new["questions"] = {}
        new["rephrasing"] = {
            "version": spec["version"],
            "surface_index": surface,
            "original_questions": deepcopy(pair["questions"]),
            "cells": {},
            "unchanged_resolved_slots_describe": "original frozen questions; probe asked counts are in cells",
        }
        for cell in ("q1", "q2"):
            for variant in range(len(spec["templates"][pair["failure_type"]])):
                question, info = render_cell(pair, cell, variant, spec, plurals)
                if question in train_questions:
                    raise ValueError(f"TRAIN question collision: {pair['pair_id']}/{cell}")
                checked += 1
                if variant == surface:
                    new["questions"][cell] = question
                    new["rephrasing"]["cells"][cell] = info
                    cells.append(
                        dict(
                            pair_id=pair["pair_id"],
                            cell_id=cell,
                            failure_type=pair["failure_type"],
                            operator=pair["operator"],
                            answer=pair["answers"][cell],
                            original=pair["questions"][cell],
                            rephrased=question,
                            **info,
                        )
                    )
        if any(new[k] != v for k, v in pair.items() if k != "questions"):
            raise ValueError("Frozen non-question field changed")
        results.append(new)
    return results, cells, checked


def rephrase(train, val):
    spec = json.loads((ROOT / "prompts/rephrased.json").read_text())
    plurals = yaml.safe_load((ROOT / "prompts/count_plurals.yaml").read_text())["forms"]
    seen = {q for r in records(train) for q in r["questions"].values()}
    return build_pairs(list(records(val)), seen, spec, plurals)[0]
