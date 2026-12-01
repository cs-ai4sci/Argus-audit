#!/usr/bin/env python3
"""Verify archive byte integrity and result-to-input links without network access."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True, help='Unpacked archive root')
    parser.add_argument('--output', type=Path, help='Optional JSON verification report')
    args = parser.parse_args()
    root = args.archive.resolve()
    errors = []
    with (root / 'manifest.csv').open(encoding='utf-8-sig') as f:
        files = list(csv.DictReader(f))
    inventory = {r['relative_path']: r for r in files}
    for name, row in inventory.items():
        p = root / name
        if not p.resolve().is_relative_to(root) or p.is_symlink() or not p.is_file():
            errors.append('Missing/unsafe file: ' + name)
        elif p.stat().st_size != int(row['size_bytes']) or sha256(p) != row['sha256']:
            errors.append('File content mismatch: ' + name)
    with (root / 'result_data_map.csv').open(encoding='utf-8-sig') as f:
        links = list(csv.DictReader(f))
    with (root / 'input_artifacts.csv').open(encoding='utf-8-sig') as f:
        artifact_ids = {r['source_id'] for r in csv.DictReader(f)}
    mapped = {r['result_file'] for r in links}
    run_count = 0
    for run in root.glob('results/*/*/run.json'):
        meta = json.loads(run.read_text()); run_count += 1
        for key in ('raw_data_dir', 'processed_data_dir'):
            if not (root / meta[key]).is_dir(): errors.append('Missing corresponding directory: ' + meta[key])
        if not (root / meta['input_manifest']).is_file(): errors.append('Missing input manifest: ' + str(run))
    for p in (root / 'results').rglob('*'):
        if p.is_file() and p.name != '.DS_Store' and str(p.relative_to(root)) not in mapped:
            errors.append('Result has no input-map entry: ' + str(p.relative_to(root)))
    for row in links:
        if row.get('source_id') and row['source_id'] not in artifact_ids:
            errors.append('Unregistered input identifier: ' + row['source_id'])
        for field in ('result_file', 'raw_file', 'processed_file', 'direct_input', 'selection_file'):
            rel = row.get(field, '')
            if rel and not (root / rel).exists(): errors.append('Broken '+field+': '+rel)
        raw = row.get('raw_file')
        if raw and row.get('raw_sha256') and raw in inventory and inventory[raw]['sha256'] != row['raw_sha256']:
            errors.append('Source-map hash mismatch: ' + raw)
    report = {'status': 'passed' if not errors else 'failed', 'files_checked': len(files),
              'runs_checked': run_count, 'result_input_links_checked': len(links),
              'errors': sorted(set(errors)),
              'scope': 'Byte integrity and path linkage; pending scientific provenance and licenses remain separate.'}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == '__main__':
    raise SystemExit(main())
