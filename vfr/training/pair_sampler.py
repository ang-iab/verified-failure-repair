"""Deterministic type-balanced pair and replay samplers."""

from __future__ import annotations

from collections import defaultdict

import random

from typing import Any, Iterable, Mapping, Sequence


class TypeBalancedPairSampler:
    """Draw repair pairs approximately uniformly across failure types."""

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        seed: int,
        failure_types: Sequence[str],
    ) -> None:
        if not records:
            raise ValueError("repair records are empty")
        self.records = records
        self.failure_types = tuple(failure_types)
        if not self.failure_types:
            raise ValueError("failure_types are empty")
        grouped: dict[str, list[int]] = defaultdict(list)
        for index, record in enumerate(records):
            grouped[str(record.get("failure_type"))].append(index)
        missing = [name for name in self.failure_types if not grouped[name]]
        unexpected = sorted(set(grouped) - set(self.failure_types))
        if missing or unexpected:
            raise ValueError(f"repair failure-type mismatch: missing={missing}, unexpected={unexpected}")
        self._rng = random.Random(seed)
        self._groups = {name: grouped[name] for name in self.failure_types}
        self._positions = {name: 0 for name in self.failure_types}
        self._type_cursor = 0
        for values in self._groups.values():
            self._rng.shuffle(values)

    def _next_index(self, failure_type: str) -> int:
        values = self._groups[failure_type]
        position = self._positions[failure_type]
        if position >= len(values):
            self._rng.shuffle(values)
            position = 0
        self._positions[failure_type] = position + 1
        return values[position]

    def sample_indices(self, count: int) -> list[int]:
        if count <= 0:
            raise ValueError("sample count must be positive")
        result = []
        for _ in range(count):
            failure_type = self.failure_types[self._type_cursor]
            self._type_cursor = (self._type_cursor + 1) % len(self.failure_types)
            result.append(self._next_index(failure_type))
        return result

    def sample(self, count: int) -> list[Mapping[str, Any]]:
        return [self.records[index] for index in self.sample_indices(count)]


class ShuffledRecordSampler:
    """Infinite deterministic shuffled traversal of arbitrary records."""

    def __init__(self, records: Sequence[Mapping[str, Any]], *, seed: int) -> None:
        if not records:
            raise ValueError("records are empty")
        self.records = records
        self._rng = random.Random(seed)
        self._indices = list(range(len(records)))
        self._rng.shuffle(self._indices)
        self._position = 0

    def sample_indices(self, count: int) -> list[int]:
        if count <= 0:
            raise ValueError("sample count must be positive")
        result = []
        while len(result) < count:
            if self._position >= len(self._indices):
                self._rng.shuffle(self._indices)
                self._position = 0
            result.append(self._indices[self._position])
            self._position += 1
        return result

    def sample(self, count: int) -> list[Mapping[str, Any]]:
        return [self.records[index] for index in self.sample_indices(count)]


def batches(values: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    if size <= 0:
        raise ValueError("batch size must be positive")
    for start in range(0, len(values), size):
        yield values[start : start + size]


def epoch_plan(replay_count, *, repair_count=12000, units_per_update=16):
    """Integer cumulative allocation; consume both populations exactly once.

    A repair pair is one objective unit, although it has two forward cells.
    At the registered VFR point this is exactly 1500 updates of 8 pairs + 8
    replay examples. The last update may be partial; it is never padded.
    """
    if min(replay_count, repair_count, units_per_update) <= 0:
        raise ValueError("epoch counts and update size must be positive")
    total = repair_count + replay_count
    result = []
    previous_repair = 0
    for begin in range(0, total, units_per_update):
        end = min(begin + units_per_update, total)
        cumulative_repair = end * repair_count // total
        repair = cumulative_repair - previous_repair
        replay = end - begin - repair
        result.append(
            {
                "repair_pairs": repair,
                "replay_examples": replay,
                "repair_weight": repair / (end - begin),
                "replay_weight": replay / (end - begin),
            }
        )
        previous_repair = cumulative_repair
    assert sum(r["repair_pairs"] for r in result) == repair_count
    assert sum(r["replay_examples"] for r in result) == replay_count
    return result
