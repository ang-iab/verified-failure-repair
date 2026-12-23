"""Deterministic multi-criterion image-group split assignment."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any

from vfr.replay.image_registry import canonical_image_key


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def normalized_image_path(value: str) -> str:
    return value.replace("\\", "/").strip().lower()


def build_image_groups(
    records: list[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    union = _UnionFind(len(records))
    owners: dict[tuple[str, str], int] = {}
    for index, record in enumerate(records):
        source = record["source_dataset"]
        image_id = str(record["image_id"])
        keys = [
            ("canonical", canonical_image_key(source, image_id)),
            ("path", normalized_image_path(record["image_path"])),
            ("sha256", record["image_info"]["sha256"]),
            ("phash", record["image_info"]["phash"]),
        ]
        for key in keys:
            previous = owners.get(key)
            if previous is None:
                owners[key] = index
            else:
                union.union(index, previous)

    by_root: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for index, record in enumerate(records):
        by_root[union.find(index)].append(record)

    groups: dict[str, list[dict[str, Any]]] = {}
    pair_to_group: dict[str, str] = {}
    for group in by_root.values():
        identity = sorted(
            {f"canonical:{canonical_image_key(r['source_dataset'], r['image_id'])}" for r in group}
            | {f"sha256:{r['image_info']['sha256']}" for r in group}
        )
        digest = hashlib.sha256("\n".join(identity).encode("utf-8")).hexdigest()[:20]
        group_id = f"repair_img_{digest}"
        groups[group_id] = sorted(group, key=lambda item: item["pair_id"])
        for record in group:
            pair_to_group[record["pair_id"]] = group_id
    return dict(sorted(groups.items())), pair_to_group
