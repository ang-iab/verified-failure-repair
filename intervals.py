"""Optional paired 95% intervals for selected contrasts. Requires NumPy."""
import csv
from pathlib import Path
from statistics import fmean

import numpy as np

from common import BASE, VFR, MI, SPACE, group, pair_scores, pairs, seeds, subset
from benchmarks import capability, heldout, whatsup

DRAWS = 2000


def summarize(label, seed, matrix, multinomial=False):
    """Rows are ordered clusters. Columns are sums of differences and denominators."""
    values = np.asarray(matrix, dtype=float)
    n = len(values)
    rng = np.random.default_rng(seed)
    if multinomial:
        # Global image-union draws. Keep even clusters outside the target mask.
        weights = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
        samples = weights @ values
    else:
        # The external evaluation used sorted clusters and sampled indices.
        samples = np.array([values[rng.integers(0, n, n)].sum(axis=0) for _ in range(DRAWS)])
    valid = samples[:, 1] > 0
    draws = 100 * samples[valid, 0] / samples[valid, 1]
    low, high = np.percentile(draws, [2.5, 97.5])
    delta = 100 * values[:, 0].sum() / values[:, 1].sum()
    return [label, seed, DRAWS, n, delta, low, high, int((~valid).sum())]


def internal():
    for original, versions, seed in [('VAL', ['rephrased'], 20261102),
                                      ('gold', ['P', 'C'], 20261026)]:
        clusters = {r.pair: int(r.cluster) for r in pairs()[0].values()
                    if r.dataset == original and r.cell == 'q1'}
        for version in versions:
            for arm in (BASE, VFR):
                use = seeds(arm)[:3] if original == 'VAL' else seeds(arm)
                for kind in (['', SPACE] if original == 'VAL' else [SPACE]):
                    totals = np.zeros((max(clusters.values()) + 1, 2))
                    for i in subset(original, kind):
                        change = fmean(pair_scores(version, arm, s)[i] - pair_scores(original, arm, s)[i]
                                       for s in use)
                        totals[clusters[i]] += [change, 1]
                    label = f'{arm} {version} minus {original} {kind or "all"}'
                    yield summarize(label, seed, totals, multinomial=True)


def external():
    for s in seeds(VFR):
        def hits(arm):
            by_pair = group(capability()['VisMin', arm, s, 'direct'], lambda r: r.cluster)
            return {k: all(int(r.correct) for r in pair) for k, pair in by_pair.items()}
        multi, single = hits(MI), hits(VFR)
        yield summarize(f'VisMin paired {MI} minus {VFR} {s}', 20261014,
                        [(multi[k] - single[k], 1) for k in sorted(single)])

    items, outcomes = whatsup()
    by_image = {}
    for arm in (VFR, BASE):
        for s in seeds(arm):
            binary = group(outcomes[arm, s, 'real'], lambda r: r.image)
            by_image[arm, s] = {i: all(int(r.correct) for r in cells) for i, cells in binary.items()}
    clusters = group(by_image[BASE, ''], lambda i: int(items[i, 'real', 'q1'].cluster))
    totals = []
    for k in sorted(clusters):
        differences = [fmean(by_image[VFR, s][i] for s in seeds(VFR)) - by_image[BASE, ''][i]
                       for i in clusters[k]]
        totals.append((sum(differences), len(differences)))
    yield summarize("What'sUp binary VFR minus Base", 20261109, totals)

    for task, categories in [('CV-Bench-2D', ['Count', 'Relation']), ('CV-Bench-3D', ['Depth', 'Distance']),
                             ('BLINK', ['Spatial_Relation', 'Relative_Depth', 'Multi-view_Reasoning'])]:
        ref = {r.item: int(r.correct) for r in heldout()[BASE, task]}
        for category in categories:
            part = [r for r in heldout()[VFR, task] if r.category == category]
            groups = group(part, lambda r: int(r.cluster))
            values = [(sum(int(r.correct) - ref[r.item] for r in records), len(records))
                      for _, records in sorted(groups.items())]
            yield summarize(f'{task} {category} VFR 42 minus Base', 20261014, values)


if __name__ == '__main__':
    Path('results').mkdir(exist_ok=True)
    with Path('results/intervals.csv').open('w', encoding='utf8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['contrast', 'seed', 'draws', 'clusters', 'delta_pp', 'low', 'high', 'undefined'])
        w.writerows(internal())
        w.writerows(external())
