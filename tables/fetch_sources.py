"""Optional upstream recovery. Never invoked by reproduce.py."""
import argparse
import csv
import hashlib
import io
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def copy_text(src, target, name):
    if name.endswith('.tsv'):
        csv.field_size_limit(256 * 1024 * 1024)
        text = io.TextIOWrapper(src, encoding='utf-8-sig', newline='')
        records = csv.DictReader(text, delimiter='\t')
        fields = [k for k in records.fieldnames if 'image' not in k.lower()]
        dest = io.TextIOWrapper(target, encoding='utf8', newline='')
        writer = csv.DictWriter(dest, fields, delimiter='\t', extrasaction='ignore')
        writer.writeheader()
        for record in records:
            if None in record:
                raise ValueError('Unexpected TSV schema')
            writer.writerow(record)
        dest.detach()
        text.detach()
    elif name.endswith(('.arrow', '.parquet')):
        import pyarrow as pa
        import pyarrow.parquet as pq
        table = pq.read_table(src) if name.endswith('.parquet') else pa.ipc.open_stream(src).read_all()
        table = table.select([k for k in table.column_names if 'image' not in k.lower()])
        if name.endswith('.parquet'):
            pq.write_table(table, target)
        else:
            with pa.ipc.new_stream(target, table.schema) as stream:
                stream.write_table(table)
    else:
        shutil.copyfileobj(src, target)


def fetch(row, dest):
    name = row['file']
    if Path(name).name != name or not row['url'].startswith('https://'):
        raise ValueError('Expected a filename and an HTTPS URL')
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        raw = Path(tmp) / 'download'
        with urllib.request.urlopen(row['url'], timeout=120) as response, raw.open('wb') as sink:
            shutil.copyfileobj(response, sink)
        if row['member']:
            with zipfile.ZipFile(raw) as archive, archive.open(row['member']) as src:
                raw = Path(tmp) / 'annotation'
                with raw.open('wb') as sink:
                    shutil.copyfileobj(src, sink)
        digest = hashlib.sha256()
        with raw.open('rb') as src:
            for block in iter(lambda: src.read(1024 * 1024), b''):
                digest.update(block)
            if digest.hexdigest() != row['sha256']:
                raise ValueError(f'{name} differs from the recorded SHA-256')
            src.seek(0)
            output = Path(tmp) / 'text'
            with output.open('wb') as sink:
                copy_text(src, sink, name)
        with output.open('rb') as src, (dest / name).open('xb') as sink:
            shutil.copyfileobj(src, sink)
    print(f'{name} verified and exported')


def main():
    with (ROOT / 'sources.csv').open(encoding='utf8') as f:
        files = list(csv.DictReader(f))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=sorted({f['source'] for f in files}))
    parser.add_argument('destination', type=Path, help='New directory outside the checkout')
    args = parser.parse_args()
    if args.destination.resolve().is_relative_to(ROOT):
        parser.error('Choose a separate destination for third-party data')
    args.destination.mkdir(parents=True)
    for row in files:
        if args.source == row['source']:
            # Redirects can carry temporary credentials. Keep URLs out of error messages.
            try:
                fetch(row, args.destination)
            except urllib.error.HTTPError as exc:
                parser.exit(1, f"{row['file']} returned HTTP {exc.code}\n")
            except (urllib.error.URLError, TimeoutError) as exc:
                parser.exit(1, f"Could not download {row['file']} ({type(exc).__name__})\n")


if __name__ == '__main__':
    main()
