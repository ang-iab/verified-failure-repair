"""Deterministic binary extraction shared by all four model conditions."""

from __future__ import annotations

import re


def extract_yes_no(output: str) -> str:
    """Match VLMEvalKit's rule extractor without invoking an external judge."""
    words = re.findall(r"[a-z]+", str(output).lower())
    has_yes = "yes" in words
    has_no = "no" in words
    if has_yes and not has_no:
        return "Yes"
    if has_no and not has_yes:
        return "No"
    return "Unknown"


def score_yes_no_exact(output: str, reference: str) -> tuple[str, bool]:
    """Parse a binary response and count unresolved output as incorrect."""
    if reference not in {"Yes", "No"}:
        raise ValueError(f"expected canonical Yes/No reference, got {reference!r}")
    parsed = extract_yes_no(output)
    return parsed, parsed == reference
