"""Rank the reported sweeps using development scores in percentage points."""

from collections import deque
import json
import math

from vfr.io import ROOT

METRICS = ("mmbench", "naturalbench", "hallusion", "repope_f1")


def fails_val_cost_rule(row, reference):
    value = float(row["val_pair"])
    baseline = float(reference["val_pair"])
    if not math.isfinite(value) or not math.isfinite(baseline):
        raise ValueError("Non-finite VAL pair accuracy")
    return value < baseline - 1.33 - 1e-10


def objective(row, reference):
    values = [row[k] - reference[k] for k in METRICS]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Non-finite development metric")
    return sum(values) / len(values)


def eligibility(row, reference, spreads):
    if fails_val_cost_rule(row, reference):
        return False, ["VAL_PAIR"]
    if spreads is None:
        return None, ["PENDING_REFERENCE_EXTERNAL_SEED_SPREAD"]
    reasons = []
    if row["val_pair"] < reference["val_pair"] - 1.33 - 1e-10:
        reasons.append("VAL_PAIR")
    if abs(row["repope_yes"] - reference["repope_yes"]) > 2 + 1e-10:
        reasons.append("REPOPE_YES_RATE")
    for k in METRICS:
        if row[k] < reference[k] - max(1.0, spreads[k]) - 1e-10:
            reasons.append(k.upper())
    return not reasons, reasons


def select(rows, reference, spreads):
    if spreads is None:
        return None
    eligible = [r for r in rows if eligibility(r, reference, spreads)[0]]
    if not eligible:
        raise RuntimeError("No eligible configs, including reference")
    return min(
        eligible,
        key=lambda r: (-objective(r, reference), r["run"] != reference["run"], r["lr"], r["batch"], r["run"]),
    )


def choose(points, reference, spreads):
    base = points[reference]
    result = {}
    for run, p in points.items():
        vd = p["validation"] - base["validation"]
        if vd < -1.33:
            result[run] = dict(eligible=False, cost_skipped=True, objective=None, validation_delta=vd)
            continue
        ds = {k: p["headlines"][k] - base["headlines"][k] for k in base["headlines"]}
        yd = p["yes_rate"] - base["yes_rate"]
        eligible = abs(yd) <= 2 and all(ds[k] >= -max(1.0, spreads[k]) for k in ds)
        result[run] = dict(
            eligible=eligible,
            cost_skipped=False,
            objective=math.fsum(ds.values()) / 4,
            validation_delta=vd,
            yes_delta=yd,
            headline_deltas=ds,
        )
    eligible = [r for r in result if result[r]["eligible"]]
    selected = min(
        eligible,
        key=lambda r: (-result[r]["objective"], r != reference, points[r]["lr"], points[r]["batch"], r),
    )
    return dict(selected=selected, points=result)


def summarize(flags):
    flags = list(flags)
    window = deque()
    hits = 0
    maximum = 0
    first = None
    best = None
    for i, flag in enumerate(flags):
        window.append(bool(flag))
        hits += bool(flag)
        if len(window) > 100:
            hits -= window.popleft()
        if len(window) == 100:
            if best is None or hits > maximum:
                maximum, best = hits, [i - 99, i]
            if hits > 25 and first is None:
                first = [i - 99, i]
    return dict(
        n=len(flags),
        cap_hits=sum(flags),
        cap_rate=sum(flags) / len(flags) if flags else None,
        max_window_hits=maximum if best else None,
        max_window=best,
        first_trigger_window=first,
        triggered=first is not None,
    )


def adoption_threshold(spreads, tier):
    # The VisMin-native amendment changes only the MMBench term of the VFR reference.
    mmbench = {"official": "mmbench", "robust": "mmbench_robust"}[tier]
    return sum(spreads[mmbench if k == "mmbench" else k] for k in METRICS) / len(METRICS)


def selections(path=ROOT / "configs/search/development.json"):
    values = json.loads(path.read_text())
    for name, sweep in values.items():
        threshold = adoption_threshold(values["VFR"]["spreads"], sweep["adoption_mmbench"])
        points = sweep["points"]
        if name == "VFR":
            winner = select(list(points.values()), points["reference"], sweep["spreads"])
            gain = objective(winner, points["reference"])
            label = winner["run"]
        else:
            # Apply the later cap amendment before scoring either VisMin search.
            rejected = {
                k for k, flags in sweep["cap_hits"].items() if summarize([int(x) for x in flags])["triggered"]
            }
            for k in sorted(rejected):
                print(name, k, "excluded by generation cap")
            result = choose(
                {k: p for k, p in points.items() if k not in rejected}, "reference", sweep["spreads"]
            )
            label = result["selected"]
            gain = result["points"][label]["objective"]
        print(
            name,
            label,
            f"gain {gain:.6f} pp, threshold {threshold:.6f} pp",
            "replicate" if gain > threshold else "keep reference",
        )
        for key, reason in sweep.get("exclusions", {}).items():
            print(name, key, reason)
