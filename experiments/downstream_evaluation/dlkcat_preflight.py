"""Validate all records and OOV coverage without starting neural training."""
import argparse
import json
from pathlib import Path
import pickle
import sys
import time
import traceback

import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.downstream_evaluation.dlkcat_adapter import Encoder, UPSTREAM
from experiments.downstream_evaluation.pipeline import check_assignment, digest, write_json


def validate(prepared, output, split_seed=11):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    try:
        manifest = json.loads((Path(prepared) / 'manifest.json').read_text())
        if manifest['status'] != 'splits_verified':
            raise ValueError('Splits not verified')
        reports = []
        for entry in manifest['protocols']:
            if entry['split_seed'] != split_seed:
                continue
            started = time.perf_counter()
            if digest(entry['file']) != entry['sha256']:
                raise ValueError('Immutable split hash mismatch')
            df = pd.read_csv(entry['file'], keep_default_na=False, low_memory=False)
            check_assignment(df, df.split)
            features = ['record_id', 'sequence', 'substrate_smiles']
            encoder = Encoder().fit(df.loc[df.split.eq('train'), features])
            state = encoder.state()
            rows = []
            for side in ('train', 'val', 'test'):
                encoded, oov = encoder.transform(df.loc[df.split.eq(side), features])
                rows.extend({'record_id': rid, 'split': side, **value} for rid, value in oov.items())
                if len(encoded) != int(df.split.eq(side).sum()):
                    raise ValueError('Feature-to-record count mismatch')
                del encoded
            if encoder.state() != state:
                raise ValueError('Heldout inputs changed vocabulary')
            table = pd.DataFrame(rows)
            name = f"{entry['protocol']}_{split_seed}"
            table.to_csv(output / f'{name}_oov.csv', index=False)
            with (output / f'{name}_encoder.pkl').open('xb') as stream:
                pickle.dump(state, stream)
            summaries = {}
            for side, part in table.groupby('split'):
                summaries[side] = {'records': len(part),
                    'sequence_oov_rate': int(part.sequence_oov.sum()) / int(part.sequence_tokens.sum()),
                    'fingerprint_oov_rate': int(part.fingerprint_oov.sum()) / int(part.fingerprint_tokens.sum())}
            report = {'protocol': entry['protocol'], 'split_seed': split_seed, 'split_sha256': entry['sha256'],
                'records': len(df), 'encoded_records': len(table), 'failed_records': 0,
                'vocabulary_unchanged_on_heldout': True, 'oov': summaries,
                'vocabulary_sizes': {key: len(value) for key, value in state['vocabularies'].items()},
                'seconds': time.perf_counter() - started, 'status': 'all_record_features_verified_not_trained'}
            write_json(output / f'{name}_report.json', report)
            reports.append(report)
            print(json.dumps(report), flush=True)
        if len(reports) != 4:
            raise ValueError('Expected all four protocols at this split seed')
        write_json(output / 'summary.json', {'status': 'completed', 'split_seed': split_seed, 'protocols': reports,
            'upstream_sha256': digest(UPSTREAM / 'preprocess_all.py'), 'neural_training_performed': False})
        return reports
    except Exception:
        (output / 'failure.log').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--split-seed', type=int, default=11)
    args = parser.parse_args()
    validate(args.prepared_dir, args.output_dir, args.split_seed)
