"""Compute benchmark scores from retained outcomes, without benchmark text."""
from collections import Counter
from functools import cache
from statistics import fmean, median

from common import (BASE, VFR, MI, REPLAY, RANDOM, WITHOUT, UNVERIFIED, PRUNED, PRIMARY, check_answer, group, mean_rows, percent, rows, seeds)


def accuracy(records):
    return percent(int(r.correct) for r in records)


def joint(records):
    return percent(all(int(r.correct) for r in unit)
                   for unit in group(records, lambda r: r.unit).values())


@cache
def heldout():
    return group(rows('heldout.csv.gz'), lambda r: (r.arm, r.benchmark))


def retention(arm):
    h = heldout()
    mme = group(h[arm, 'MME'], lambda r: r.category)
    cognitive = {'commonsense_reasoning', 'numerical_calculation', 'text_translation', 'code_reasoning'}
    scores = {k: accuracy(v) + joint(v) for k, v in mme.items()}
    mme_pair = tuple(sum(v for k, v in scores.items() if (k in cognitive) == c) for c in [False, True])
    sources = group(h[arm, 'CV-Bench-2D'], lambda r: r.stratum.split('|')[0])
    cv = fmean(map(accuracy, sources.values())), accuracy(h[arm, 'CV-Bench-3D'])
    blink = group(h[arm, 'BLINK'], lambda r: r.category)
    return [mme_pair, cv, joint(h[arm, 'MMVP']), fmean(map(accuracy, blink.values()))]


def spatial_benchmarks():
    result = []
    for arm in PRIMARY:
        sub = []
        for name, fields in [('CV-Bench-2D', ['Count', 'Relation', 'AB', 'LR']),
                             ('CV-Bench-3D', ['Depth', 'Distance']),
                             ('BLINK', ['Spatial_Relation', 'Relative_Depth', 'Multi-view_Reasoning'])]:
            for field in fields:
                sub.append(accuracy(r for r in heldout()[arm, name]
                                    if r.category == field or r.stratum.endswith('|' + field)))
        result.append(sub)
    return list(zip(*result))


@cache
def dev():
    return group(rows('development.csv.gz'), lambda r: (r.arm, r.benchmark))


def repope(arm):
    records = dev()[arm, 'RePOPE']
    metrics = []
    for subset in group(records, lambda r: r.subset).values():
        n = Counter(r.outcome for r in subset)
        tp, fp, fn = n['TP'], n['FP'], n['FN']
        metrics.append([200 * tp / (2 * tp + fp + fn), 100 * (tp + fp) / len(subset),
                        100 * tp / (tp + fp)])
    return mean_rows(metrics)


def development(arm):
    return [joint(dev()[arm, name]) for name in ('MMBench', 'NaturalBench', 'HallusionBench')] + [repope(arm)[0]]


@cache
def capability():
    return group(rows('capability.csv.gz'), lambda r: (r.benchmark, r.arm, r.seed, r.condition))


def relation(arm, seed, condition='direct'):
    records = capability()['VisMin', arm, seed, condition]
    pairs = group(records, lambda r: r.cluster)
    correct = sum(all(int(r.correct) for r in pair) for pair in pairs.values())
    sensitive = sum({r.choice for r in pair} == {'First', 'Second'} for pair in pairs.values())
    return [100 * correct / len(pairs), 100 * sensitive / len(pairs),
            100 * correct / sensitive, median(int(r.tokens) for r in records)]


def two_image(arxiv):
    def single(arm, condition='direct'):
        seed = seeds(arm)[0]
        values = relation(arm, seed, condition)
        if arxiv and condition == 'direct' and arm in (BASE, VFR, UNVERIFIED, MI):
            values.append(accuracy(capability()['NegVQA', arm, seed, condition]))
        return values
    vfr = [relation(VFR, s) for s in seeds(VFR)]
    multi = [relation(MI, s) for s in seeds(MI)]
    ranges = [x for vs in zip(*multi[1:]) for x in (min(vs), max(vs))]
    return [single(BASE), single(BASE, 'describe'), single(VFR), single(VFR, 'describe'),
            mean_rows(vfr), single(UNVERIFIED), single(RANDOM), single(REPLAY), single(MI),
            ranges, mean_rows(multi)[:3]]


@cache
def whatsup():
    items = {(r.image, r.condition, r.cell): r for r in rows('whatsup.csv.gz')}
    outputs = group(rows('whatsup_predictions.csv.gz'), lambda r: (r.arm, r.seed, r.condition))
    for (_, _, c), batch in outputs.items():
        for r in batch:
            check_answer(r, items[r.image, c, r.cell].label)
    return items, outputs


def whatsup_scores(arm):
    items, outputs = whatsup()
    def one(seed):
        correct = {i: all(int(r.correct) for r in cells)
                   for i, cells in group(outputs[arm, seed, 'real'], lambda r: r.image).items()}
        by_relation = group(correct, lambda i: items[i, 'real', 'q1'].operator)
        def score(*relations):
            return percent(correct[i] for k in relations for i in by_relation[k])
        return [accuracy(outputs[arm, seed, 'choice']), percent(correct.values()),
                score('to the left of', 'to the right of'), score('on'), score('under')]
    return mean_rows(one(s) for s in seeds(arm) if arm != MI or s == '42')


def on_under(arm):
    items, outputs = whatsup()
    def one(seed):
        values = []
        for relation in ('on', 'under'):
            for cond in ('real', 'restated'):
                batch = outputs[arm, seed, cond]
                for cell in ('q1', 'q2'):
                    values.append(percent(r.answer == 'Yes' for r in batch if r.cell == cell
                                          and items[r.image, 'real', 'q1'].operator == relation))
        for word in ('on', 'under'):
            values.append(percent(r.answer == 'Yes' for r in outputs[arm, seed, 'black']
                                  if items[r.image, 'black', r.cell].operator == word))
        return values
    return mean_rows(one(s) for s in seeds(arm) if arm != MI or s == '42')


def whatsup_tables(detail):
    arms = PRIMARY[:-2] + [WITHOUT] + ([PRUNED] if detail else []) + [VFR, MI]
    return [on_under(a) if detail else whatsup_scores(a)[1:] for a in arms]
