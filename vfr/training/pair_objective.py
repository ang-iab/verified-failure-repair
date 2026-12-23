"""Strict q1/q2 grouping and one-unit-per-repair-pair reduction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class PairObjectiveResult:
    repair_loss: Any
    pair_losses: Any
    q1_losses: Any
    q2_losses: Any
    ordered_pair_ids: tuple[str, ...]
    supervised_token_counts: Any


def reduce_repair_pair_objective(
    example_losses: Any,
    *,
    pair_ids: Sequence[str | None],
    cell_ids: Sequence[str | None],
    supervised_token_counts: Any,
) -> PairObjectiveResult:
    """Require exactly q1/q2 per pair, average cells, then average pairs."""
    import torch

    if example_losses.ndim != 1:
        raise ValueError("example_losses must be one-dimensional")
    row_count = int(example_losses.numel())
    if row_count == 0:
        raise ValueError("repair batch is empty")
    if len(pair_ids) != row_count or len(cell_ids) != row_count:
        raise ValueError("repair metadata length differs from example losses")
    if supervised_token_counts.ndim != 1 or int(supervised_token_counts.numel()) != row_count:
        raise ValueError("supervised token counts differ from example losses")

    positions: dict[str, dict[str, int]] = {}
    ordered_pair_ids = []
    for index, (raw_pair_id, raw_cell_id) in enumerate(zip(pair_ids, cell_ids)):
        if raw_pair_id is None or raw_cell_id is None:
            raise ValueError("repair rows require pair_id and cell_id metadata")
        pair_id = str(raw_pair_id)
        cell_id = str(raw_cell_id)
        if cell_id not in {"q1", "q2"}:
            raise ValueError(f"{pair_id}: invalid repair cell_id {cell_id!r}")
        if pair_id not in positions:
            positions[pair_id] = {}
            ordered_pair_ids.append(pair_id)
        if cell_id in positions[pair_id]:
            raise ValueError(f"{pair_id}: duplicate {cell_id}")
        positions[pair_id][cell_id] = index

    malformed = {pair_id: sorted(cells) for pair_id, cells in positions.items() if set(cells) != {"q1", "q2"}}
    if malformed:
        raise ValueError(f"repair pairs must contain exactly q1 and q2: {malformed}")

    q1_indices = torch.tensor(
        [positions[pair_id]["q1"] for pair_id in ordered_pair_ids],
        device=example_losses.device,
        dtype=torch.long,
    )
    q2_indices = torch.tensor(
        [positions[pair_id]["q2"] for pair_id in ordered_pair_ids],
        device=example_losses.device,
        dtype=torch.long,
    )
    q1 = example_losses.index_select(0, q1_indices)
    q2 = example_losses.index_select(0, q2_indices)
    pair_losses = (q1 + q2) / 2.0
    return PairObjectiveResult(
        repair_loss=pair_losses.mean(),
        pair_losses=pair_losses,
        q1_losses=q1,
        q2_losses=q2,
        ordered_pair_ids=tuple(ordered_pair_ids),
        supervised_token_counts=supervised_token_counts,
    )
