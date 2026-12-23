"""Text normalization and low-risk replay quality checks."""

from __future__ import annotations

import re
import unicodedata


_SPACE_RE = re.compile(r"\s+")
_SURROUNDING_PUNCT_RE = re.compile(r"^[\W_]+|[\W_]+$")
_IMAGE_TOKEN_RE = re.compile(r"<\s*image\s*>", re.IGNORECASE)
_PAIR_ID_RE = re.compile(
    r"\b(?:week\d+_)?(?:pair|tuple|counterfactual|failure)[_-]?[a-z0-9_-]{4,}\b",
    re.IGNORECASE,
)


def clean_stored_text(value: object) -> str:
    """Preserve text content while making whitespace and Unicode well formed."""
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFC", value)
    value = value.replace("\x00", "")
    return _SPACE_RE.sub(" ", value).strip()


def strip_image_tokens(value: object) -> str:
    return clean_stored_text(_IMAGE_TOKEN_RE.sub(" ", value if isinstance(value, str) else ""))


def normalize_for_dedup(value: object) -> str:
    value = clean_stored_text(value)
    value = unicodedata.normalize("NFKC", value).lower()
    value = _SPACE_RE.sub(" ", value).strip()
    return _SURROUNDING_PUNCT_RE.sub("", value).strip()


def normalize_binary_answer(value: object) -> str | None:
    normalized = normalize_for_dedup(value)
    if normalized == "yes":
        return "Yes"
    if normalized == "no":
        return "No"
    return None
