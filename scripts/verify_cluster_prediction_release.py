#!/usr/bin/env python3
"""Verify five predictors on the licensed CatPred cohort without excluded DLKcat data."""
import argparse
import json
from pathlib import Path

from reproduce_prediction_metrics import recalculate_cluster


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    archive = args.archive.resolve()
    output = args.output.resolve()
    if not archive.is_dir():
        raise ValueError('Archive does not exist')
    if output == archive or archive in output.parents:
        raise ValueError('Output must be outside the read-only archive')
    output.mkdir(parents=True, exist_ok=False)
    code = Path(__file__).resolve().parents[1] / 'experiments/cluster_unseen_prediction'
    result = recalculate_cluster(archive, output, code)
    report = {
        'passed': result['status'] == 'passed',
        'scope': 'Five predictors, three fitted seeds, CatPred common test and unseen-cluster subsets; fixed predictions only.',
        'excluded_from_this_verification': ['DLKcat protocol raw-data checks', 'non-CatPred construction checks', 'model retraining'],
        'cluster_unseen_prediction': result,
    }
    (output / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'passed': report['passed'], 'models': 5, 'training_seeds': 3, 'records': result['records']}, indent=2))


if __name__ == '__main__':
    main()
