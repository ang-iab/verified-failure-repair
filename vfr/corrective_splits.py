"""Global image-disjoint splitting for the corrective-target dataset."""

from __future__ import annotations

from collections import Counter
import hashlib
import random
from typing import Any, Mapping, Sequence

from vfr.corrective_targets import FAILURE_TYPES
from vfr.repair.split import build_image_groups


SPLITS = ("train", "val", "test")
TARGETS = {
    "train": {failure_type: 2400 for failure_type in FAILURE_TYPES},
    "val": {failure_type: 300 for failure_type in FAILURE_TYPES},
    "test": {failure_type: 300 for failure_type in FAILURE_TYPES},
}
SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}


def make_image_groups(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    prepared = []
    for source in rows:
        row = dict(source)
        row["image_info"] = {
            "sha256": row["image_sha256"],
            "phash": row["image_phash"],
        }
        prepared.append(row)
    return build_image_groups(prepared)


def multi_type_image_count(groups: Mapping[str, Sequence[Mapping[str, Any]]]) -> int:
    return sum(len({str(row["failure_type"]) for row in group}) > 1 for group in groups.values())


def assign_global_splits(
    groups: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    seed: int,
    attempts: int = 8,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Assign indivisible image groups to exact 2400/300/300 type quotas.

    No question family is exclusive to a split. The objective balances the
    approved marginal strata while exact type totals are enforced as hard
    capacities. Mixed-type image groups are assigned first; remaining
    single-type groups then fill the per-type capacities exactly.
    """

    features = {group_id: _group_features(group) for group_id, group in groups.items()}
    totals: Counter[str] = Counter()
    for values in features.values():
        totals.update(values)
    targets = {split: {} for split in SPLITS}
    for feature, total in totals.items():
        allocation = _proportional_allocation(total)
        for split in SPLITS:
            targets[split][feature] = allocation[split]

    best: tuple[float, dict[str, str], dict[str, Counter[str]]] | None = None
    failed_attempts: Counter[str] = Counter()
    for attempt in range(attempts):
        try:
            assignments, current = _assign_exact_once(
                groups=groups,
                features=features,
                targets=targets,
                totals=totals,
                seed=seed + attempt * 1009,
            )
        except RuntimeError as exc:
            failed_attempts[str(exc)] += 1
            continue
        objective = _global_objective(current, targets)
        missing = _missing_strata(current, totals)
        rank = objective + 1_000_000.0 * len(missing)
        if best is None or rank < best[0]:
            best = (rank, assignments, current)
    if best is None:
        raise RuntimeError(
            f"no exact global image-disjoint split assignment was found: {dict(failed_attempts)}"
        )
    _, assignments, current = best
    accepted_swaps = _improve_unit_group_swaps(
        groups=groups,
        features=features,
        assignments=assignments,
        current=current,
        targets=targets,
        totals=totals,
        seed=seed + attempts * 1009,
        proposals=750_000,
    )
    actual = {
        split: {failure_type: current[split].get(f"type:{failure_type}", 0) for failure_type in FAILURE_TYPES}
        for split in SPLITS
    }
    feasible = actual == TARGETS
    missing_strata = _missing_strata(current, totals)
    diagnostics = {
        "exact_type_targets_met": feasible,
        "feasible_within_five_percent": feasible,
        "targets": TARGETS,
        "actual_pair_counts": actual,
        "image_group_counts": dict(sorted(Counter(assignments.values()).items())),
        "objective": _global_objective(current, targets),
        "attempts": attempts,
        "local_unit_swap_proposals": 750000,
        "local_unit_swaps_accepted": accepted_swaps,
        "failed_attempts": dict(sorted(failed_attempts.items())),
        "test_only_holdouts": False,
        "marginal_strata_all_present_in_all_splits": not missing_strata,
        "missing_marginal_strata": missing_strata,
        "integer_marginal_targets": {
            split: dict(sorted(values.items())) for split, values in targets.items()
        },
    }
    return assignments, diagnostics


def materialize_assignments(
    rows: Sequence[Mapping[str, Any]],
    pair_to_group: Mapping[str, str],
    assignments: Mapping[str, str],
) -> list[dict[str, Any]]:
    result = []
    for source in rows:
        row = dict(source)
        group_id = pair_to_group[str(row["pair_id"])]
        row.pop("image_info", None)
        row["image_group_id"] = group_id
        row["split"] = assignments[group_id]
        result.append(row)
    result.sort(key=lambda row: (SPLITS.index(row["split"]), row["pair_id"]))
    return result


def assert_no_leakage(rows: Sequence[Mapping[str, Any]]) -> None:
    fields = (
        "canonical_image_key",
        "image_path",
        "image_sha256",
        "image_phash",
        "image_group_id",
    )
    for field in fields:
        owners: dict[str, str] = {}
        for row in rows:
            value = str(row[field]).replace("\\", "/").lower()
            split = str(row["split"])
            previous = owners.setdefault(value, split)
            if previous != split:
                raise AssertionError(f"{field} leakage: {value!r} appears in {previous} and {split}")


def assert_all_marginal_strata_present(
    rows: Sequence[Mapping[str, Any]],
) -> None:
    totals: Counter[str] = Counter()
    by_split = {split: Counter() for split in SPLITS}
    for row in rows:
        values = _row_features(row)
        totals.update(values)
        by_split[str(row["split"])].update(values)
    missing = _missing_strata(by_split, totals)
    if missing:
        raise AssertionError(f"approved marginal strata are absent from at least one split: {missing}")


def _assign_exact_once(
    *,
    groups: Mapping[str, Sequence[Mapping[str, Any]]],
    features: Mapping[str, Counter[str]],
    targets: Mapping[str, Mapping[str, float]],
    totals: Mapping[str, int],
    seed: int,
) -> tuple[dict[str, str], dict[str, Counter[str]]]:
    assignments: dict[str, str] = {}
    current = {split: Counter() for split in SPLITS}
    remaining_capacity = {split: dict(TARGETS[split]) for split in SPLITS}
    _preassign_three_way_strata(
        groups=groups,
        features=features,
        totals=totals,
        targets=targets,
        assignments=assignments,
        current=current,
        remaining_capacity=remaining_capacity,
        seed=seed,
    )
    mixed = [
        group_id
        for group_id, group in groups.items()
        if group_id not in assignments and len({str(row["failure_type"]) for row in group}) > 1
    ]
    mixed.sort(
        key=lambda group_id: (
            -len(groups[group_id]),
            _group_rarity(features[group_id], targets),
            _stable_hash(f"{seed}:{group_id}"),
        )
    )
    for group_id in mixed:
        _place_group(
            group_id,
            features=features,
            targets=targets,
            totals=totals,
            assignments=assignments,
            current=current,
            remaining_capacity=remaining_capacity,
            seed=seed,
        )

    for failure_type in FAILURE_TYPES:
        single_type = [
            group_id
            for group_id, group in groups.items()
            if group_id not in assignments and {str(row["failure_type"]) for row in group} == {failure_type}
        ]
        # Interleave one-row and multi-row groups. Placing every multi-row
        # group first can fill val/test entirely with correlated image groups,
        # leaving all singleton examples in train and defeating marginal
        # stratification. Exact capacities are still hard; attempts that end
        # with an unplaceable group are discarded by the caller.
        single_type.sort(
            key=lambda group_id: (
                _group_rarity(features[group_id], targets),
                _stable_hash(f"{seed}:{group_id}"),
                -len(groups[group_id]),
            )
        )
        for group_id in single_type:
            _place_group(
                group_id,
                features=features,
                targets=targets,
                totals=totals,
                assignments=assignments,
                current=current,
                remaining_capacity=remaining_capacity,
                seed=seed,
            )
    if len(assignments) != len(groups):
        raise RuntimeError("assignment omitted one or more image groups")
    if any(
        remaining_capacity[split][failure_type] != 0 for split in SPLITS for failure_type in FAILURE_TYPES
    ):
        raise RuntimeError("exact type capacities were not exhausted")
    return assignments, current


def _preassign_three_way_strata(
    *,
    groups: Mapping[str, Sequence[Mapping[str, Any]]],
    features: Mapping[str, Counter[str]],
    totals: Mapping[str, int],
    targets: Mapping[str, Mapping[str, int]],
    assignments: dict[str, str],
    current: Mapping[str, Counter[str]],
    remaining_capacity: Mapping[str, dict[str, int]],
    seed: int,
) -> None:
    """Put each three-row marginal stratum in all three splits.

    This is the only non-soft stratification constraint. With three examples,
    "present in every split" has exactly one valid count pattern. The small
    constraint graph is solved by deterministic backtracking before the main
    capacity-aware assignment.
    """

    constrained_features = [
        feature
        for feature, total in sorted(totals.items())
        if total == 3 and feature != "total" and not feature.startswith("type:")
    ]
    if not constrained_features:
        return
    feature_groups: dict[str, list[str]] = {}
    for feature in constrained_features:
        group_ids = sorted(group_id for group_id, values in features.items() if values.get(feature, 0))
        if len(group_ids) != 3 or any(features[group_id][feature] != 1 for group_id in group_ids):
            raise RuntimeError(f"three-row stratum cannot appear in all splits as image groups: {feature}")
        feature_groups[feature] = group_ids
    constrained_groups = sorted(
        {group_id for values in feature_groups.values() for group_id in values},
        key=lambda group_id: (
            -sum(group_id in values for values in feature_groups.values()),
            _stable_hash(f"{seed}:presence:{group_id}"),
        ),
    )
    memberships = {
        group_id: [feature for feature, group_ids in feature_groups.items() if group_id in group_ids]
        for group_id in constrained_groups
    }

    def recurse(index: int) -> bool:
        if index == len(constrained_groups):
            return True
        group_id = constrained_groups[index]
        values = features[group_id]
        type_values = {failure_type: values.get(f"type:{failure_type}", 0) for failure_type in FAILURE_TYPES}
        ranked = []
        for split in SPLITS:
            if any(
                assignments.get(other_group) == split
                for feature in memberships[group_id]
                for other_group in feature_groups[feature]
                if other_group != group_id
            ):
                continue
            if any(
                type_values[failure_type] > remaining_capacity[split][failure_type]
                for failure_type in FAILURE_TYPES
            ):
                continue
            delta = _assignment_delta(current[split], targets[split], values, totals=totals)
            ranked.append((delta, _stable_hash(f"{seed}:presence:{group_id}:{split}"), split))
        for _, _, split in sorted(ranked):
            assignments[group_id] = split
            current[split].update(values)
            for failure_type, amount in type_values.items():
                remaining_capacity[split][failure_type] -= amount
            if recurse(index + 1):
                return True
            del assignments[group_id]
            _update(current[split], values, -1)
            for failure_type, amount in type_values.items():
                remaining_capacity[split][failure_type] += amount
        return False

    if not recurse(0):
        raise RuntimeError("three-row marginal-presence constraints are infeasible")


def _row_features(row: Mapping[str, Any]) -> Counter[str]:
    values: Counter[str] = Counter()
    failure_type = str(row["failure_type"])
    values["total"] = 1
    values[f"type:{failure_type}"] = 1
    values[f"source:{failure_type}:{row['source_dataset']}"] = 1
    values[f"answer_pattern:{failure_type}:{row['answers']['q1']}/{row['answers']['q2']}"] = 1
    values[f"operator:{failure_type}:{row['operator']}"] = 1
    values[f"article_family:{failure_type}:{row['article_family']}"] = 1
    return values


def _group_features(group: Sequence[Mapping[str, Any]]) -> Counter[str]:
    values: Counter[str] = Counter()
    for row in group:
        values.update(_row_features(row))
    return values


def _place_group(
    group_id: str,
    *,
    features: Mapping[str, Counter[str]],
    targets: Mapping[str, Mapping[str, int]],
    totals: Mapping[str, int],
    assignments: dict[str, str],
    current: Mapping[str, Counter[str]],
    remaining_capacity: Mapping[str, dict[str, int]],
    seed: int,
) -> None:
    values = features[group_id]
    type_values = {failure_type: values.get(f"type:{failure_type}", 0) for failure_type in FAILURE_TYPES}
    ranked = []
    for split in SPLITS:
        if any(
            type_values[failure_type] > remaining_capacity[split][failure_type]
            for failure_type in FAILURE_TYPES
        ):
            continue
        delta = _assignment_delta(current[split], targets[split], values, totals=totals)
        ranked.append((delta, _stable_hash(f"{seed}:{group_id}:{split}"), split))
    if not ranked:
        vector = {key: value for key, value in type_values.items() if value}
        raise RuntimeError(f"no exact-capacity destination for group vector {vector}")
    _, _, chosen = min(ranked)
    assignments[group_id] = chosen
    current[chosen].update(values)
    for failure_type, amount in type_values.items():
        remaining_capacity[chosen][failure_type] -= amount


def _improve_unit_group_swaps(
    *,
    groups: Mapping[str, Sequence[Mapping[str, Any]]],
    features: Mapping[str, Counter[str]],
    assignments: dict[str, str],
    current: Mapping[str, Counter[str]],
    targets: Mapping[str, Mapping[str, int]],
    totals: Mapping[str, int],
    seed: int,
    proposals: int,
) -> int:
    """Improve marginal balance without changing any hard type total.

    Only one-row, one-type image groups are swapped. Therefore every proposal
    preserves image indivisibility and all exact 2400/300/300 type quotas.
    """

    pools: dict[str, dict[str, list[str]]] = {
        failure_type: {split: [] for split in SPLITS} for failure_type in FAILURE_TYPES
    }
    for group_id, group in groups.items():
        if len(group) != 1:
            continue
        failure_type = str(group[0]["failure_type"])
        pools[failure_type][assignments[group_id]].append(group_id)
    for values in pools.values():
        for group_ids in values.values():
            group_ids.sort()
    rng = random.Random(seed)
    split_pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    accepted = 0
    for _ in range(proposals):
        failure_type = FAILURE_TYPES[rng.randrange(len(FAILURE_TYPES))]
        left_split, right_split = split_pairs[rng.randrange(len(split_pairs))]
        left_pool = pools[failure_type][left_split]
        right_pool = pools[failure_type][right_split]
        if not left_pool or not right_pool:
            continue
        left_index = rng.randrange(len(left_pool))
        right_index = rng.randrange(len(right_pool))
        left_group = left_pool[left_index]
        right_group = right_pool[right_index]
        left_values = features[left_group]
        right_values = features[right_group]
        if _swap_would_remove_stratum_presence(
            current=current,
            totals=totals,
            left_split=left_split,
            right_split=right_split,
            left_values=left_values,
            right_values=right_values,
        ):
            continue
        delta = _swap_delta(
            current=current,
            targets=targets,
            totals=totals,
            left_split=left_split,
            right_split=right_split,
            left_values=left_values,
            right_values=right_values,
        )
        if delta >= -1e-12:
            continue
        _update(current[left_split], left_values, -1)
        current[left_split].update(right_values)
        _update(current[right_split], right_values, -1)
        current[right_split].update(left_values)
        assignments[left_group] = right_split
        assignments[right_group] = left_split
        left_pool[left_index] = right_group
        right_pool[right_index] = left_group
        accepted += 1
    return accepted


def _swap_would_remove_stratum_presence(
    *,
    current: Mapping[str, Mapping[str, int]],
    totals: Mapping[str, int],
    left_split: str,
    right_split: str,
    left_values: Mapping[str, int],
    right_values: Mapping[str, int],
) -> bool:
    for split, removed, added in (
        (left_split, left_values, right_values),
        (right_split, right_values, left_values),
    ):
        for feature in set(removed) | set(added):
            if feature == "total" or feature.startswith("type:"):
                continue
            if totals[feature] < 3:
                continue
            after = current[split].get(feature, 0) - removed.get(feature, 0) + added.get(feature, 0)
            if after == 0:
                return True
    return False


def _swap_delta(
    *,
    current: Mapping[str, Mapping[str, int]],
    targets: Mapping[str, Mapping[str, int]],
    left_split: str,
    right_split: str,
    left_values: Mapping[str, int],
    right_values: Mapping[str, int],
    totals: Mapping[str, int],
) -> float:
    result = 0.0
    for split, removed, added in (
        (left_split, left_values, right_values),
        (right_split, right_values, left_values),
    ):
        for feature in set(removed) | set(added):
            expected = targets[split][feature]
            scale_squared = max(float(totals[feature]), 1.0)
            after_count = current[split].get(feature, 0) - removed.get(feature, 0) + added.get(feature, 0)
            before_squared = (current[split].get(feature, 0) - expected) ** 2 / scale_squared
            after_squared = (after_count - expected) ** 2 / scale_squared
            result += _feature_weight(feature) * (after_squared - before_squared)
    return result


def _group_rarity(values: Mapping[str, int], targets: Mapping[str, Mapping[str, int]]) -> tuple[int, int]:
    totals = {
        feature: sum(targets[split][feature] for split in SPLITS)
        for feature in values
        if feature != "total" and not feature.startswith("type:")
    }
    return (min(totals.values(), default=10**9), len(totals))


def _proportional_allocation(total: int) -> dict[str, int]:
    if total < 0:
        raise ValueError("stratum total cannot be negative")
    raw = {split: total * SPLIT_RATIOS[split] for split in SPLITS}
    result = {split: int(raw[split]) for split in SPLITS}
    remainder = total - sum(result.values())
    order = sorted(
        SPLITS,
        key=lambda split: (-(raw[split] - result[split]), SPLITS.index(split)),
    )
    for split in order[:remainder]:
        result[split] += 1
    if total >= len(SPLITS):
        for split in SPLITS:
            if result[split] != 0:
                continue
            donors = sorted(
                SPLITS,
                key=lambda candidate: (-(result[candidate] - 1), SPLITS.index(candidate)),
            )
            donor = next(candidate for candidate in donors if result[candidate] > 1)
            result[donor] -= 1
            result[split] += 1
    assert sum(result.values()) == total
    return result


def _assignment_delta(
    current: Mapping[str, int],
    target: Mapping[str, float],
    values: Mapping[str, int],
    *,
    totals: Mapping[str, int],
) -> float:
    delta = 0.0
    for feature, amount in values.items():
        expected = target[feature]
        scale_squared = max(float(totals[feature]), 1.0)
        before = (current.get(feature, 0) - expected) ** 2 / scale_squared
        after = (current.get(feature, 0) + amount - expected) ** 2 / scale_squared
        delta += _feature_weight(feature) * (after - before)
    return delta


def _global_objective(
    current: Mapping[str, Mapping[str, int]],
    targets: Mapping[str, Mapping[str, float]],
) -> float:
    total = 0.0
    feature_totals = {
        feature: sum(targets[split][feature] for split in SPLITS) for feature in targets[SPLITS[0]]
    }
    for split in SPLITS:
        for feature, expected in targets[split].items():
            scale_squared = max(float(feature_totals[feature]), 1.0)
            error_squared = (current[split].get(feature, 0) - expected) ** 2 / scale_squared
            total += _feature_weight(feature) * error_squared
    return total


def _feature_weight(feature: str) -> float:
    if feature.startswith("type:"):
        return 100.0
    if feature == "total":
        return 20.0
    if feature.startswith("source:"):
        return 6.0
    if feature.startswith("answer_pattern:"):
        return 6.0
    if feature.startswith("operator:"):
        return 10.0
    if feature.startswith("article_family:"):
        return 8.0
    return 2.0


def _missing_strata(
    current: Mapping[str, Mapping[str, int]], totals: Mapping[str, int]
) -> list[dict[str, Any]]:
    result = []
    for feature, total in sorted(totals.items()):
        if feature == "total" or feature.startswith("type:") or total < 3:
            continue
        missing = [split for split in SPLITS if current[split].get(feature, 0) == 0]
        if missing:
            result.append({"feature": feature, "total_pair_count": total, "missing_splits": missing})
    return result


def _update(target: Counter[str], values: Mapping[str, int], sign: int) -> None:
    for key, value in values.items():
        target[key] += sign * value


def _stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
