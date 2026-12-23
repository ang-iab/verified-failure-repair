"""Construction counts, reviewer calibration and the training receipt."""
import csv
import gzip
from collections import Counter
from functools import cache
from statistics import fmean

from common import ROOT, TYPES, ATTRIBUTE, COUNT, NEG, OBJECT, SPACE, group, rows


@cache
def mining():
    counts = Counter()
    failed = Counter()
    with gzip.open(ROOT / 'data/mining.csv.gz', 'rt', encoding='utf8') as f:
        reader = csv.reader(f)
        next(reader)
        for rnd, _, kind, answer1, answer2, x, y in reader:
            counts[rnd, kind] += 1
            # A tied likelihood has no prediction. It is in the denominator only.
            if answer1 and answer2:
                failed[rnd, kind] += (x != '1' or y != '1')
    out = []
    for kind in [*TYPES, 'all']:
        row = []
        for rnd in ('1', '2'):
            types = TYPES if kind == 'all' else [kind]
            n = sum(counts[rnd, t] for t in types)
            row.extend([n, 100 * sum(failed[rnd, t] for t in types) / n])
        out.append(row)
    return out


def decision(r):
    def vote(v):
        return next((a for a in ('yes', 'no') if v.count(a) >= 2), None)
    first = [r.claude1, r.gemini1, r.seed1]
    second = [r.claude2, r.gemini2, r.seed2]
    if '' in first + second:
        return 'review'
    labels = vote(first), vote(second)
    if None in labels:
        return 'ambiguous'
    return 'kept' if labels == (r.label1, r.label2) else 'label_disagreement'


def committee(audit):
    counts = Counter()
    for r in rows('audit.csv' if audit else 'votes.csv.gz'):
        for key in (r.human if audit else r.type, 'all'):
            counts[key, decision(r)] += 1
            counts[key, 'total'] += 1
    out = []
    categories = ['kept', 'label_disagreement', 'ambiguous']
    for key in (categories if audit else TYPES) + ['all']:
        n = counts[key, 'total']
        out.append([n] + [counts[key, k] * (1 if audit else 100 / n) for k in categories])
    return out


def selection():
    observed = list(rows('selection.csv.gz'))
    result = []
    for kind in [ATTRIBUTE, COUNT, NEG, OBJECT, SPACE, 'all']:
        c = Counter(r.disposition for r in observed if kind in ('all', r.type))
        n = c.total()
        unsure, same = c['any_nonbinary_human_answer'], c['same_answer_both_questions']
        result.append([n, unsure, same, n - unsure - same - c['kept'], c['kept']])
    return result


def examples():
    records = {(r.type, r.cell): r for r in rows('examples.csv')}
    result = []
    for kind in TYPES:
        first, second = records[kind, 'q1'], records[kind, 'q2']
        if first.pair != second.pair:
            raise ValueError(f'Unpaired examples for {kind}')
        result.append([first.question, first.label.lower(), second.question, second.label.lower()])
    return result


def targets():
    records = list(rows('targets.csv.gz'))
    by_type = group(records, lambda r: r.type)
    examples = group(rows('examples.csv'), lambda r: r.type)
    def avg(values):
        return fmean(int(r.tokens) for r in values)
    return [[len({r.template for r in by_type[kind]}), avg(by_type[kind]),
             *(r.target for r in examples[kind])] for kind in TYPES] + [[avg(records)]]


def replay():
    counts = Counter(r.category for r in rows('replay.csv.gz'))
    order = ['detailed_description', 'general_open_ended_vqa', 'natural_binary_vqa',
             'text_only_instruction', 'chart_qa', 'visual_reasoning_stem',
             'counting_binary_vqa', 'negation_binary_vqa']
    return [[counts[k]] for k in order] + [[counts.total()]]


def training():
    row = next(rows('training.csv'))
    trainable, total = int(row.trainable), int(row.total)
    return [[trainable / 1e6, total / 1e9, 100 * trainable / total], [float(row.seconds) / 3600]]
