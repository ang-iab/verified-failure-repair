"""Recompute both papers' tables locally. Python 3.10+."""
import argparse
import csv
import hashlib
from decimal import Decimal, ROUND_HALF_UP
from itertools import groupby
from pathlib import Path

from common import ROOT, rows
from tables import TABLES


def display(value, printed):
    """Match a column's precision, thousands separator and sign convention."""
    if isinstance(value, str):
        return value
    if isinstance(value, tuple):
        return '/'.join(display(x, fmt) for x, fmt in zip(value, printed.split('/'), strict=True))
    digits = len(printed.rstrip('%').partition('.')[2])
    number = Decimal(str(round(value, 10))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    sign = '+' if printed.startswith('+') else ''
    comma = ',' if ',' in printed else ''
    return format(number, f'{sign}{comma}.{digits}f') + ('%' if printed.endswith('%') else '')


def check_table(name, reference, out):
    observed = TABLES[name]()
    expected = [(key, list(group)) for key, group in groupby(reference, lambda x: x['row'])]
    passed = failed = 0
    with (out / f'{name}.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['row', 'column', 'computed', 'printed', 'status', 'unrounded', 'marker'])
        for (label, cells), values in zip(expected, observed, strict=True):
            for cell, value in zip(cells, values, strict=True):
                column, paper = cell['column'], cell['printed']
                got = display(value, paper)
                match = got == paper
                status = 'PASS' if match else 'FAIL'
                passed += match
                failed += not match
                writer.writerow([label, column, got, paper, status, value, cell['marker']])
                print(f'{name} | {label} | {column} | {got} | {paper} | {status}')
    print(f'{name}   PASS {passed}   FAIL {failed}')
    return passed, failed


def verify_inputs(table):
    with (ROOT / 'checksums.csv').open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            # The smaller review archive omits this file. Only these two tables read it.
            if r['file'] == 'data/mining.csv.gz' and table not in (None, 'A6', 'W5'):
                continue
            digest = hashlib.sha256()
            with ((ROOT.parent if r['file'].startswith('registrations/') else ROOT) / r['file']).open('rb') as src:
                for chunk in iter(lambda: src.read(1024 * 1024), b''):
                    digest.update(chunk)
            if digest.hexdigest() != r['sha256']:
                raise ValueError(f"Checksum differs for {r['file']}")


def export_questions(out):
    # Fill the project's binary prompt from object IDs, without redistributing option captions.
    with (out / 'whatsup_questions.csv').open('w', encoding='utf8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image', 'condition', 'cell', 'question', 'label'])
        for r in rows('whatsup.csv.gz'):
            _, subject, obj = r.group.split('/')
            q = r.question.format(subject=subject.replace('-', ' '), object=obj.replace('-', ' '))
            writer.writerow([r.image, r.condition, r.cell, q, r.label])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    names = [f'A{i}' for i in range(1, 17)] + [f'W{i}' for i in range(1, 20)]
    parser.add_argument('--table', type=str.upper, choices=names)
    parser.add_argument('--out', type=Path, default=Path('results'))
    args = parser.parse_args()
    verify_inputs(args.table)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.table is None or args.table in ('W2', 'A15', 'A16', 'W17', 'W18'):
        export_questions(args.out)
    with (ROOT / 'reference.csv').open(encoding='utf8', newline='') as f:
        reference = list(csv.DictReader(f))
    print('Table | row | column | computed | printed | check')
    passed = failed = 0
    for name in [args.table] if args.table else names:
        p, n = check_table(name, [r for r in reference if r['table'] == name], args.out)
        passed += p
        failed += n
    print(f'Total   PASS {passed}   FAIL {failed}')
    return int(failed > 0)


if __name__ == '__main__':
    raise SystemExit(main())
