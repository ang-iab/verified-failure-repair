"""Blind categorical answers and the published two-of-three decision rule."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Mapping, Sequence


ALLOWED_ANSWERS = ("yes", "no", "uncertain")


class NormalizationError(ValueError):
    pass


@dataclass(frozen=True)
class JudgeResult:
    answer: str

    def __post_init__(self) -> None:
        if self.answer not in ALLOWED_ANSWERS:
            raise ValueError(f"invalid normalized answer: {self.answer!r}")

    def to_dict(self) -> dict[str, str]:
        return {"answer": self.answer}


def normalize_answer(value: Any) -> JudgeResult:
    if isinstance(value, Mapping):
        if set(value) != {"answer"}:
            raise NormalizationError("semantic JSON must contain only 'answer'")
        value = value["answer"]
    if not isinstance(value, str):
        raise NormalizationError("answer must be a string")
    answer = value.strip().lower()
    if answer not in ALLOWED_ANSWERS:
        raise NormalizationError("answer must be exactly yes, no, or uncertain")
    return JudgeResult(answer=answer)


FINAL_DECISIONS = {
    "keep_valid_failure",
    "drop_type_b_label_error",
    "drop_ambiguous",
    "route_human_review",
}
QUESTION_SLOTS = ("q1", "q2")
QUESTION_VOTE_STATUSES = {
    "definitive_majority",
    "uncertain_majority",
    "no_majority",
    "incomplete",
}


@dataclass(frozen=True)
class QuestionVote:
    vote_counts: Mapping[str, int]
    majority_answer: str | None
    status: str
    has_definitive_majority: bool
    voters: Mapping[str, tuple[str, ...]]
    missing_or_invalid_judges: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in QUESTION_VOTE_STATUSES:
            raise ValueError(f"invalid question vote status: {self.status}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "vote_counts": dict(self.vote_counts),
            "majority_answer": self.majority_answer,
            "status": self.status,
            "has_definitive_majority": self.has_definitive_majority,
            "voters": {answer: list(values) for answer, values in self.voters.items()},
            "missing_or_invalid_judges": list(self.missing_or_invalid_judges),
        }


@dataclass(frozen=True)
class GateDecision:
    decision: str
    question_votes: Mapping[str, QuestionVote]
    label_agreement: Mapping[str, bool | None]
    label_contradiction: str | None
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.decision not in FINAL_DECISIONS:
            raise ValueError(f"invalid committee decision: {self.decision}")


def vote_question(
    judge_results: Mapping[str, Any],
    active_judges: Sequence[str],
    question_slot: str,
    *,
    majority_threshold: int,
) -> QuestionVote:
    if question_slot not in QUESTION_SLOTS:
        raise ValueError(f"invalid question slot: {question_slot}")
    voters: dict[str, list[str]] = {answer: [] for answer in ALLOWED_ANSWERS}
    invalid = []
    for judge_id in active_judges:
        judge = judge_results.get(judge_id)
        if not isinstance(judge, Mapping):
            invalid.append(judge_id)
            continue
        answer, error = _cell_answer(judge.get(question_slot))
        if error or answer is None:
            invalid.append(judge_id)
            continue
        voters[answer].append(judge_id)

    counts = {answer: len(voters[answer]) for answer in ALLOWED_ANSWERS}
    frozen_voters = {answer: tuple(sorted(values)) for answer, values in voters.items()}
    if invalid:
        return QuestionVote(
            counts,
            None,
            "incomplete",
            False,
            frozen_voters,
            tuple(sorted(set(invalid))),
        )
    if sum(counts.values()) != len(active_judges):
        return QuestionVote(
            counts,
            None,
            "incomplete",
            False,
            frozen_voters,
            tuple(sorted(active_judges)),
        )

    winners = [answer for answer, count in counts.items() if count >= majority_threshold]
    if len(winners) > 1:
        raise ValueError("majority threshold permits multiple winners")
    if not winners:
        return QuestionVote(counts, None, "no_majority", False, frozen_voters)
    winner = winners[0]
    if winner == "uncertain":
        return QuestionVote(counts, "uncertain", "uncertain_majority", False, frozen_voters)
    return QuestionVote(counts, winner, "definitive_majority", True, frozen_voters)


def decide_pair(
    committee: Mapping[str, Any],
    stored_answers: Mapping[str, Any],
    *,
    active_judges: Sequence[str] | None = None,
    majority_threshold: int | None = None,
) -> GateDecision:
    active = tuple(active_judges or committee.get("active_judges") or ())
    results = committee.get("judge_results", committee)
    if not active or not isinstance(results, Mapping):
        return GateDecision(
            "route_human_review",
            {},
            {slot: None for slot in QUESTION_SLOTS},
            None,
            ("missing_active_committee_configuration",),
        )
    if len(active) != len(set(active)):
        return GateDecision(
            "route_human_review",
            {},
            {slot: None for slot in QUESTION_SLOTS},
            None,
            ("duplicate_active_judge_id",),
        )
    threshold = majority_threshold or (len(active) // 2 + 1)
    if threshold <= len(active) // 2 or threshold > len(active):
        raise ValueError("majority threshold must define a strict reachable majority")

    labels = {slot: _strict_binary(stored_answers.get(slot)) for slot in QUESTION_SLOTS}
    invalid_labels = [slot for slot, value in labels.items() if value is None]
    if invalid_labels:
        return GateDecision(
            "route_human_review",
            {},
            {slot: None for slot in QUESTION_SLOTS},
            None,
            tuple(f"invalid_stored_{slot}_label" for slot in invalid_labels),
        )

    votes = {
        slot: vote_question(
            results,
            active,
            slot,
            majority_threshold=threshold,
        )
        for slot in QUESTION_SLOTS
    }
    incomplete = [slot for slot, vote in votes.items() if vote.status == "incomplete"]
    if incomplete:
        reasons = []
        for slot in incomplete:
            vote = votes[slot]
            if vote.missing_or_invalid_judges:
                reasons.extend(
                    f"{slot}_missing_or_invalid_{judge_id}" for judge_id in vote.missing_or_invalid_judges
                )
            else:
                reasons.append(f"{slot}_incomplete")
        return GateDecision(
            "route_human_review",
            votes,
            {slot: None for slot in QUESTION_SLOTS},
            None,
            tuple(sorted(set(reasons))),
        )

    ambiguous = [slot for slot, vote in votes.items() if vote.status != "definitive_majority"]
    if ambiguous:
        return GateDecision(
            "drop_ambiguous",
            votes,
            {slot: None for slot in QUESTION_SLOTS},
            None,
            tuple(f"{slot}_{votes[slot].status}" for slot in ambiguous),
        )

    agreement = {slot: votes[slot].majority_answer == labels[slot] for slot in QUESTION_SLOTS}
    contradictions = [slot for slot in QUESTION_SLOTS if not agreement[slot]]
    if contradictions:
        contradiction = "both" if len(contradictions) == 2 else contradictions[0]
        return GateDecision(
            "drop_type_b_label_error",
            votes,
            agreement,
            contradiction,
            tuple(f"{slot}_label_contradiction" for slot in contradictions),
        )
    return GateDecision(
        "keep_valid_failure",
        votes,
        agreement,
        None,
        ("both_question_majorities_match_stored_labels",),
    )


def apply_decision(record: dict[str, Any]) -> GateDecision:
    committee = record["committee"]
    decision = decide_pair(
        committee,
        record["stored_answers"],
        majority_threshold=int(committee["question_level_majority_threshold"]),
    )
    committee["question_votes"] = {slot: vote.to_dict() for slot, vote in decision.question_votes.items()}
    committee["label_agreement"] = dict(decision.label_agreement)
    committee["label_contradiction"] = decision.label_contradiction
    committee["decision"] = decision.decision
    committee["decision_reasons"] = list(decision.reasons)
    return decision


def _strict_binary(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    return normalized if normalized in {"yes", "no"} else None


def _cell_answer(cell: Any) -> tuple[str | None, str | None]:
    if not isinstance(cell, Mapping):
        return None, "missing_result"
    operational = cell.get("operational")
    if not isinstance(operational, Mapping):
        return None, "missing_operational_metadata"
    status = operational.get("status")
    if status == "refused":
        return None, "provider_refusal"
    if status not in {"completed", "succeeded"}:
        return None, "missing_or_unavailable_result"
    result = cell.get("result")
    if not isinstance(result, Mapping) or set(result) != {"answer"}:
        return None, "invalid_normalized_answer"
    answer = result.get("answer")
    if answer not in ALLOWED_ANSWERS:
        return None, "invalid_normalized_answer"
    return str(answer), None


def from_votes(votes, answers):
    """Input has one pair of categorical strings per judge."""
    judges = {}
    for name, values in votes.items():
        judges[name] = {
            slot: {"result": normalize_answer(values[i]).to_dict(), "operational": {"status": "completed"}}
            for i, slot in enumerate(QUESTION_SLOTS)
            if values[i]
        }
    committee = {
        "active_judges": list(votes),
        "judge_results": judges,
        "prompt_version": "committee_gate_v3_prompt_v3",
        "question_level_majority_threshold": 2,
    }
    apply_decision({"committee": committee, "stored_answers": answers})
    return committee


def deterministic_score(pair_id: str, seed: str) -> int:
    digest = hashlib.sha256(f"{seed}\0{pair_id}".encode("utf-8")).digest()
    return int.from_bytes(digest, "big")
