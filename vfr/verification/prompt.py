"""Shared blind categorical prompt for every committee provider."""

from __future__ import annotations

import hashlib


PROMPT_VERSION = "committee_gate_v3_prompt_v3"
from pathlib import Path

JUDGE_INSTRUCTION = (Path(__file__).resolve().parents[2] / "prompts/committee.txt").read_text().rstrip()
PROMPT_TEMPLATE = JUDGE_INSTRUCTION + "\n\nQuestion:\n{question}"
PROMPT_TEMPLATE_SHA256 = hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest()


def normalize_question(question: str) -> str:
    normalized = " ".join(str(question).strip().split())
    if not normalized:
        raise ValueError("question must be a non-empty string")
    return normalized


def build_judge_prompt(question: str) -> str:
    return PROMPT_TEMPLATE.format(question=normalize_question(question))
