from typing import Any, Mapping


def committee_image_sha256(record: Mapping[str, Any]) -> str | None:
    hashes = {
        cell.get("operational", {}).get("image_sha256")
        for judge in record.get("committee", {}).get("judge_results", {}).values()
        if isinstance(judge, Mapping)
        for slot in ("q1", "q2")
        for cell in [judge.get(slot)]
        if isinstance(cell, Mapping)
        and isinstance(cell.get("operational"), Mapping)
        and cell["operational"].get("image_sha256")
    }
    if len(hashes) > 1:
        raise ValueError(f"{record.get('pair_id')}: committee cells disagree on image SHA-256")
    return next(iter(hashes), None)


def failure_pattern(target: Mapping[str, Any]) -> str:
    q1_failed = target["q1"]["correct"] is False
    q2_failed = target["q2"]["correct"] is False
    if q1_failed and q2_failed:
        return "both_cells"
    if q1_failed:
        return "q1_only"
    if q2_failed:
        return "q2_only"
    raise ValueError("target pair is marked failed but neither cell failed")
