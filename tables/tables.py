"""Table specifications. Values are computed before display rounding."""
from statistics import fmean

import benchmarks as b
import construction as c
from common import (BASE, TEXT, VFR, MI, REPLAY, PRIMARY, UNVERIFIED, NATIVE, CONTROL,
                    WITHOUT, RANDOM, RECIPES, TYPES, SPACE, NEG, COUNT, ATTRIBUTE,
                    OBJECT, accuracy, seeds, pair_scores, percent)


def regression(arm):
    base = pair_scores('gold', BASE, '')
    def one(seed):
        hits = pair_scores('gold', arm, seed)
        return percent(not hits[i] for i in base if base[i])
    return fmean(map(one, seeds(arm)))


def overall(workshop):
    order = [TEXT, *PRIMARY] if workshop else [
        BASE, TEXT, UNVERIFIED, NATIVE, CONTROL, REPLAY, RANDOM, VFR, MI]
    result = []
    for arm in order:
        val = accuracy(arm)
        row = [val]
        if arm != TEXT:
            row.append(val - accuracy(arm, condition='zeroed'))
        row.append(accuracy(arm, 'gold'))
        if arm != TEXT:
            row.append(accuracy(arm, 'gold', 'conflict'))
            if arm != BASE:
                row.append(regression(arm))
        if workshop:
            row.extend(accuracy(arm, 'gold', k) for k in (NEG, 'absent'))
        if arm != TEXT:
            row.extend(b.retention(arm))
            if not workshop:
                row.extend(b.development(arm))
        result.append(row)
    return result


def spatial():
    result = []
    for arm in [TEXT, *PRIMARY]:
        row = [accuracy(arm, kind=SPACE), accuracy(arm, 'gold', SPACE)]
        if arm != TEXT:
            row.append(accuracy(arm, 'gold', 'spatial conflict'))
        row.extend(accuracy(arm, 'gold', k) for k in ('horizontal', 'vertical'))
        row.extend(accuracy(arm, version) for version in ('P', 'C'))
        if arm != TEXT:
            row.extend(b.whatsup_scores(arm)[:2])
            row.append(b.accuracy(r for r in b.heldout()[arm, 'CV-Bench-2D'] if r.category == 'Relation'))
            if arm not in (NATIVE, CONTROL):
                row.append(fmean(b.relation(arm, s)[0] for s in seeds(arm) if arm != UNVERIFIED or s == '42'))
        result.append(row)
    return result


def gold():
    kinds = [ATTRIBUTE, COUNT, NEG, 'absent', OBJECT, SPACE, '']
    return [[accuracy(a, 'gold', k) for k in kinds] for a in
            [TEXT, BASE, REPLAY, NATIVE, CONTROL, UNVERIFIED, VFR]]


def val_gap(arm, kind='', use=None):
    real = accuracy(arm, kind=kind, use=use)
    black = accuracy(arm, kind=kind, condition='zeroed', use=use)
    return [real, black, real - black]


def recipes():
    arms = [BASE, VFR, *RECIPES, WITHOUT, '3k replay', '6k replay', '24k replay', '48k replay',
            UNVERIFIED, RANDOM]
    output = []
    for arm in arms:
        first = seeds(arm)[:1]
        row = val_gap(arm, use=first)
        if arm not in ('6k replay', '48k replay'):
            row.extend(b.repope(arm))
        row.append(accuracy(arm, 'gold', use=first))
        output.append(row)
    return output


def wording():
    first_three = seeds(VFR)[:3]
    runs = [(BASE, ['']), *((VFR, [s]) for s in first_three), (VFR, first_three)]
    runs.extend((arm, ['42']) for arm in [*RECIPES, '3k replay', '24k replay',
                                         UNVERIFIED, RANDOM, MI, CONTROL, NATIVE, REPLAY])
    result = []
    for arm, use in runs:
        row = []
        for kind in ('', SPACE):
            before = accuracy(arm, 'VAL', kind, use=use)
            after = accuracy(arm, 'rephrased', kind, use=use)
            row.extend([before, after, after - before])
        result.append(row)
    return result


TABLES = {
    'A1': lambda: overall(False), 'A2': gold, 'A3': recipes, 'A4': lambda: b.two_image(True),
    'A5': c.examples, 'A6': c.mining, 'A7': lambda: c.committee(False), 'A8': lambda: c.committee(True),
    'A9': c.targets, 'A10': c.replay, 'A11': c.training, 'A12': wording, 'A13': c.selection,
    'A14': lambda: [val_gap(VFR, kind) for kind in [*TYPES, '']],
    'A15': lambda: b.whatsup_tables(False), 'A16': lambda: b.whatsup_tables(True),
    'W1': lambda: overall(True), 'W2': spatial, 'W3': lambda: b.two_image(False),
    'W15': lambda: [b.development(a) for a in [BASE, REPLAY, WITHOUT, *PRIMARY[2:]]],
    'W16': b.spatial_benchmarks,
}
for workshop, arxiv in zip([*range(4, 15), 17, 18, 19], [5, 6, 7, 8, 9, 10, 11, 3, 12, 13, 14, 15, 16, 2]):
    TABLES[f'W{workshop}'] = TABLES[f'A{arxiv}']
