"""Answer-token-only labels and token-normalized causal language-model loss."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from vfr.failure_mining.binary_answer_scorer import candidate_token_span
from vfr.training.per_example_ce import (
    IGNORE_INDEX,
)


@dataclass(frozen=True)
class AnswerTokenization:
    prompt: str
    answer: str
    token_ids: tuple[int, ...]

    @property
    def token_count(self) -> int:
        return len(self.token_ids)


def tokenize_answer_continuation(tokenizer: Any, prompt: str, answer: str) -> AnswerTokenization:
    """Tokenize ``answer`` exactly as the continuation of ``prompt``."""
    if not isinstance(answer, str) or not answer:
        raise ValueError("answer must be a non-empty string")
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    full_ids = tokenizer(prompt + answer, add_special_tokens=False).input_ids
    _, continuation = candidate_token_span(prompt_ids, full_ids)
    return AnswerTokenization(prompt, answer, tuple(int(x) for x in continuation))


def build_answer_only_labels(
    input_ids: Any,
    attention_mask: Any,
    answer_token_lengths: Sequence[int],
    *,
    ignore_index: int = IGNORE_INDEX,
) -> Any:
    """Mask every token except each row's final answer continuation.

    The collator encodes ``chat_generation_prompt + answer`` without a turn-end
    marker, so the answer is exactly the final ``answer_token_lengths[row]``
    non-padding tokens. This remains valid after left or right batch padding and
    after Qwen expands visual placeholder tokens.
    """
    import torch

    if input_ids.ndim != 2 or attention_mask.ndim != 2:
        raise ValueError("input_ids and attention_mask must both be rank 2")
    if input_ids.shape != attention_mask.shape:
        raise ValueError("input_ids and attention_mask shapes differ")
    if len(answer_token_lengths) != input_ids.shape[0]:
        raise ValueError("one answer length is required per batch row")

    labels = torch.full_like(input_ids, ignore_index)
    for row, raw_length in enumerate(answer_token_lengths):
        length = int(raw_length)
        if length <= 0:
            raise ValueError(f"row {row} has an empty answer span")
        positions = torch.nonzero(attention_mask[row].to(torch.bool), as_tuple=False)
        positions = positions.flatten()
        if length > int(positions.numel()):
            raise ValueError(
                f"row {row} answer length {length} exceeds non-padding length {int(positions.numel())}"
            )
        answer_positions = positions[-length:]
        labels[row, answer_positions] = input_ids[row, answer_positions]
    return labels
