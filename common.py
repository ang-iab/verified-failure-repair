"""Shared readers and paper-defined populations."""
import csv
import gzip
from collections import defaultdict, namedtuple
from functools import cache
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
BASE, TEXT, VFR, MI = 'Base', 'Text only', 'VFR', 'VFR+MI'
NATIVE, CONTROL, UNVERIFIED = 'VisMin-native', 'VisMin-controlled', 'Unverified'
REPLAY, RANDOM, WITHOUT, PRUNED = 'Replay only', 'Random pairs', 'No replay', 'No directional pairs'
PRIMARY = [BASE, REPLAY, NATIVE, CONTROL, UNVERIFIED, RANDOM, VFR, MI]
RECIPES = ['Terse w=1', 'Corrective w=1', 'Corrective w=4', 'Corrective w=6', 'Corrective w=8']
OBJECT, ATTRIBUTE, SPACE, COUNT, NEG = TYPES = [
    'object_existence', 'attribute_swap', 'spatial_relation', 'counting_comparison', 'negation_discourse'
]


def rows(name):
    path = ROOT / 'data' / name
    with (gzip.open if name.endswith('.gz') else open)(path, 'rt', encoding='utf8', newline='') as f:
        reader = csv.reader(f)
        record = namedtuple('Record', next(reader))
        for row in reader:
            yield record(*row)


def seeds(arm):
    if arm in (BASE, TEXT):
        return ['']
    if arm in (VFR, MI):
        return ['42', '43', '44', '45', '46']
    if arm in (NATIVE, CONTROL, UNVERIFIED):
        return ['42', '43', '44']
    return ['42']


def mean_rows(records):
    return [fmean(values) for values in zip(*records, strict=True)]


def percent(values):
    return 100 * fmean(values)


def group(records, key):
    result = defaultdict(list)
    for r in records:
        result[key(r)].append(r)
    return result


def check_answer(row, truth):
    if row.log_yes:
        y, n = float(row.log_yes), float(row.log_no)
        if row.answer != ('Yes' if y > n else 'No' if n > y else ''):
            raise ValueError(f'Label disagrees with likelihoods for {row.cell}')
    hit = row.answer == truth
    if int(row.correct) != hit:
        raise ValueError(f'Incorrect flag for {row.cell}')
    return hit


@cache
def pairs():
    items = {(r.dataset, r.pair, r.cell): r for r in rows('items.csv.gz')}
    scores = defaultdict(dict)
    for r in rows('predictions.csv.gz'):
        item = items[r.dataset, r.pair, r.cell]
        hit = check_answer(r, item.label)
        key = (r.dataset, r.arm, r.seed, r.condition)
        # Encode presence of each cell independently, including misses.
        bit = 1 if r.cell == 'q1' else 2
        old = scores[key].get(r.pair, 0)
        if old & bit:
            raise ValueError(f'Duplicate prediction for {key} {r.pair}')
        scores[key][r.pair] = old | bit | (0 if hit else 4)
    for scoreset in scores.values():
        for pair, flags in scoreset.items():
            if flags & 3 != 3:
                raise ValueError(f'Incomplete pair {pair}')
            scoreset[pair] = flags == 3
    return items, dict(scores)


def pair_scores(dataset, arm, seed, condition='real'):
    return pairs()[1][dataset, arm, seed, 'text' if arm == TEXT else condition]


@cache
def subset(dataset, kind):
    original = {'P': 'gold', 'C': 'gold', 'rephrased': 'VAL'}.get(dataset, dataset)
    items = [r for r in pairs()[0].values() if r.dataset == dataset and r.cell == 'q1']
    if kind in ('conflict', 'spatial conflict'):
        text = pair_scores(original, TEXT, '')
        return [r.pair for r in items if not text[r.pair] and (kind == 'conflict' or r.type == SPACE)]
    if kind == 'absent':
        return [r.pair for r in items if r.operator.startswith('absent_')]
    if kind in ('horizontal', 'vertical'):
        return [r.pair for r in items if r.type == SPACE and
                (('left of' in r.question or 'right of' in r.question) == (kind == 'horizontal'))]
    return [r.pair for r in items if not kind or r.type == kind]


def accuracy(arm, dataset='VAL', kind='', condition='real', use=None):
    ids = subset(dataset, kind)
    def score(seed):
        hits = pair_scores(dataset, arm, seed, condition)
        return percent(hits[i] for i in ids)
    return fmean(map(score, use or seeds(arm)))
