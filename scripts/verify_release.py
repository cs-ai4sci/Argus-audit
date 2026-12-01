#!/usr/bin/env python3
"""Portable verification of the release, without retraining or manuscript edits."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path, help='New directory outside code and archive')
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    archive, output = args.archive.resolve(), args.output.resolve()
    if output.exists() or output.is_relative_to(archive) or output.is_relative_to(project):
        parser.error('--output must be a new directory outside code and archive')
    output.mkdir(parents=True)
    stages = []
    def run(name, script, *arguments):
        command = [sys.executable, str(project / script), *map(str, arguments)]
        with (output / (name + '.log')).open('w') as log:
            result = subprocess.run(command, cwd=project, stdout=log, stderr=subprocess.STDOUT)
        stages.append({'name': name, 'exit_code': result.returncode, 'passed': result.returncode == 0})
    run('integrity', 'scripts/verify_release_integrity.py', '--archive', archive, '--output', output/'integrity.json')
    if stages[-1]['passed']:
        run('prediction', 'scripts/reproduce_prediction_metrics.py', '--archive', archive, '--output', output/'prediction')
        run('construction_corrected', 'scripts/verify_construction_results.py', '--archive-root', archive,
            '--summary-file', archive/'corrections/20261130/construction_summary_corrected.csv', '--validation-dir', output/'construction_corrected')
        run('construction_historical', 'scripts/verify_construction_results.py', '--archive-root', archive,
            '--validation-dir', output/'construction_historical')
        report_path = output/'construction_historical/construction_verification.json'
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        failures = [c for c in report.get('checks', []) if not c['passed']]
        expected = {'catpred_km/S4/median_subset_records': (7.5, 7.0), 'catpred_km/S4/median_unique_variants': (6.5, 6.0)}
        known_only = (stages[-1]['exit_code'] == 1 and report.get('check_count') == 116
            and len(failures) == 2 and {c['check'] for c in failures} == set(expected)
            and all((float(c['detail']['recomputed']), float(c['detail']['archived'])) == expected[c['check']] for c in failures))
        stages[-1]['passed'] = known_only
        stages[-1]['meaning'] = 'Pass means exactly the two documented historical discrepancies were reproduced; historical table itself does not pass.'
        run('smoke', 'run_audit.py', '--dataset', project/'tests/fixtures/sample_enzyme_data.csv', '--no-llm', '--run-dir', output/'smoke')
    result = {'passed': all(s['passed'] for s in stages), 'stages': stages,
              'scope': 'Archive integrity, fixed-prediction metrics, corrected tables, known historical discrepancies and no-LLM smoke. Not full retraining.'}
    (output/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
