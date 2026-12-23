"""Exact pair and replay loss reductions for the three LoRA conditions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ObjectiveLoss:
    total: Any
    repair: Any | None
    replay: Any | None
    repair_weight: float
    replay_weight: float


def mixed_objective(
    *,
    repair_pair_losses: Any | None,
    replay_example_losses: Any | None,
    repair_weight: float,
    replay_weight: float,
) -> ObjectiveLoss:
    """Combine independently normalized repair-pair and replay-example losses."""
    if repair_weight < 0 or replay_weight < 0:
        raise ValueError("objective weights must be non-negative")
    if abs((repair_weight + replay_weight) - 1.0) > 1e-9:
        raise ValueError("objective weights must sum to exactly 1")
    if repair_weight and repair_pair_losses is None:
        raise ValueError("positive repair weight requires repair pair losses")
    if replay_weight and replay_example_losses is None:
        raise ValueError("positive replay weight requires replay example losses")

    repair_mean = repair_pair_losses.mean() if repair_pair_losses is not None else None
    replay_mean = replay_example_losses.mean() if replay_example_losses is not None else None
    total = None
    if repair_weight:
        total = repair_mean * repair_weight
    if replay_weight:
        replay_term = replay_mean * replay_weight
        total = replay_term if total is None else total + replay_term
    if total is None:
        raise ValueError("at least one objective component must be active")
    return ObjectiveLoss(total, repair_mean, replay_mean, repair_weight, replay_weight)
