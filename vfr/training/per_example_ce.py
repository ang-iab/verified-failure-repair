"""Unreduced shifted causal cross-entropy normalized within each example."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


IGNORE_INDEX = -100
YES_DECISION_TOKEN_ID = 9454
NO_DECISION_TOKEN_ID = 2753
DECISION_TOKEN_IDS = (YES_DECISION_TOKEN_ID, NO_DECISION_TOKEN_ID)


@dataclass(frozen=True)
class PerExampleCEResult:
    """Per-row loss after masking and answer-length normalization."""

    losses: Any
    token_loss_sums: Any
    supervised_token_counts: Any


def _shift_and_validate(logits: Any, labels: Any) -> tuple[Any, Any]:
    """Align a possible logits tail and return next-token tensors."""

    if logits.ndim != 3 or labels.ndim != 2:
        raise ValueError("expected logits [batch, sequence, vocab] and labels [batch, sequence]")
    if logits.shape[0] != labels.shape[0]:
        raise ValueError("logits and labels batch sizes differ")
    if logits.shape[1] > labels.shape[1]:
        raise ValueError("logits sequence is longer than the label sequence")
    if logits.shape[1] < labels.shape[1]:
        labels = labels[:, -logits.shape[1] :]
    if logits.shape[1] < 2:
        raise ValueError("causal CE requires at least two returned sequence positions")
    return logits[:, :-1, :].contiguous(), labels[:, 1:].contiguous()


def _supervision_mask_and_counts(shifted_labels: Any, *, ignore_index: int) -> tuple[Any, Any]:
    """Return the answer mask and fail on rows with no supervised token."""

    import torch

    supervised = shifted_labels.ne(ignore_index)
    counts = supervised.sum(dim=1)
    if torch.any(counts == 0):
        rows = torch.nonzero(counts == 0, as_tuple=False).flatten().tolist()
        raise ValueError(f"examples have zero supervised answer tokens: {rows}")
    return supervised, counts


def renormalized_decision_token_weights(
    shifted_labels: Any,
    *,
    decision_token_weight: float,
    ignore_index: int = IGNORE_INDEX,
    decision_token_ids: tuple[int, int] = DECISION_TOKEN_IDS,
) -> Any:
    """Build repair-cell token weights whose row sum equals the token count.

    ``shifted_labels`` is the next-token label tensor. The first supervised
    position is treated as the decision position; its label must be the frozen
    Qwen ``Yes`` or ``No`` token. Other supervised positions are fact tokens.
    """

    import torch

    weight = float(decision_token_weight)
    if not math.isfinite(weight) or weight < 1.0:
        raise ValueError("decision_token_weight must be finite and at least 1.0")
    if shifted_labels.ndim != 2:
        raise ValueError("shifted_labels must be rank 2")
    supervised, counts = _supervision_mask_and_counts(shifted_labels, ignore_index=ignore_index)
    first_positions = supervised.to(torch.long).argmax(dim=1)
    first_token_ids = shifted_labels.gather(1, first_positions[:, None]).squeeze(1)
    allowed = torch.tensor(
        tuple(int(value) for value in decision_token_ids),
        device=shifted_labels.device,
        dtype=shifted_labels.dtype,
    )
    valid = first_token_ids[:, None].eq(allowed[None, :]).any(dim=1)
    if not torch.all(valid):
        invalid_rows = torch.nonzero(~valid, as_tuple=False).flatten().tolist()
        observed = [int(first_token_ids[row].item()) for row in invalid_rows]
        raise ValueError(
            "repair cells must begin with decision token id "
            f"{tuple(int(value) for value in decision_token_ids)}; "
            f"rows={invalid_rows}, observed={observed}"
        )

    # n / (w + n - 1) keeps each row's total token weight equal to n.
    counts_float = counts.to(torch.float32)
    other_weight = counts_float / (weight + counts_float - 1.0)
    token_weights = supervised.to(torch.float32) * other_weight[:, None]
    decision_weight = weight * other_weight
    # Make the n=1 no-op exact rather than relying on floating-point w / w.
    decision_weight = torch.where(counts.eq(1), torch.ones_like(decision_weight), decision_weight)
    token_weights.scatter_(1, first_positions[:, None], decision_weight[:, None])
    observed_sums = token_weights.sum(dim=1)
    if not torch.allclose(observed_sums, counts_float, rtol=0.0, atol=1.0e-5):
        raise AssertionError("renormalized decision-token weights do not sum to supervised counts")
    return token_weights


def per_example_shifted_causal_ce(
    logits: Any,
    labels: Any,
    *,
    ignore_index: int = IGNORE_INDEX,
) -> PerExampleCEResult:
    """Compute unreduced next-token CE and normalize independently per row.

    ``labels`` must already mask every non-answer token with ``ignore_index``.
    Qwen3-VL may return only a sequence tail through ``logits_to_keep``; in that
    case the label tail is aligned to the returned logits before shifting.
    """
    import torch.nn.functional as F

    shifted_logits, shifted_labels = _shift_and_validate(logits, labels)
    supervised, counts = _supervision_mask_and_counts(shifted_labels, ignore_index=ignore_index)

    token_losses = F.cross_entropy(
        shifted_logits.float().reshape(-1, shifted_logits.shape[-1]),
        shifted_labels.reshape(-1),
        reduction="none",
        ignore_index=ignore_index,
        label_smoothing=0.0,
    ).reshape_as(shifted_labels)
    sums = (token_losses * supervised).sum(dim=1)
    return PerExampleCEResult(
        losses=sums / counts,
        token_loss_sums=sums,
        supervised_token_counts=counts,
    )


def decision_weighted_shifted_causal_ce(
    logits: Any,
    labels: Any,
    *,
    decision_token_weight: float = 1.0,
    ignore_index: int = IGNORE_INDEX,
    decision_token_ids: tuple[int, int] = DECISION_TOKEN_IDS,
) -> PerExampleCEResult:
    """Compute repair-only CE with renormalized first-answer-token weighting.

    The row loss remains a weighted mean with total token weight ``n``. At
    weight 1.0, and for every one-token target at any valid weight, the exact
    unweighted arithmetic path is used.
    """

    import torch
    import torch.nn.functional as F

    shifted_logits, shifted_labels = _shift_and_validate(logits, labels)
    supervised, counts = _supervision_mask_and_counts(shifted_labels, ignore_index=ignore_index)
    token_weights = renormalized_decision_token_weights(
        shifted_labels,
        decision_token_weight=decision_token_weight,
        ignore_index=ignore_index,
        decision_token_ids=decision_token_ids,
    )
    token_losses = F.cross_entropy(
        shifted_logits.float().reshape(-1, shifted_logits.shape[-1]),
        shifted_labels.reshape(-1),
        reduction="none",
        ignore_index=ignore_index,
        label_smoothing=0.0,
    ).reshape_as(shifted_labels)
    if float(decision_token_weight) == 1.0 or torch.all(counts.eq(1)):
        sums = (token_losses * supervised).sum(dim=1)
    else:
        sums = (token_losses * token_weights).sum(dim=1)
    return PerExampleCEResult(
        losses=sums / counts,
        token_loss_sums=sums,
        supervised_token_counts=counts,
    )
