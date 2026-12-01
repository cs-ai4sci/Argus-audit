#!/usr/bin/env python3
"""Recalculate paper prediction statistics from archived, fixed model predictions.

No training or archive mutation. Dependencies: Python >=3.11 and NumPy.
Example:
  python github/scripts/reproduce_prediction_metrics.py --archive archive --output validation/prediction_metrics
The original scoring modules are loaded from github/experiments/cluster_unseen_prediction.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def unique_directory(archive, name):
    matches = [p for p in (archive/'results').rglob(name) if p.is_dir()]
    if len(matches) != 1:
        raise ValueError(f'Expected one directory named {name}, found {len(matches)}')
    return matches[0]


def find_file(archive, name, expected_hash):
    candidates = [p for p in archive.rglob(name) if p.is_file() and digest(p) == expected_hash]
    if not candidates:
        raise ValueError(f'Missing exact archived input {name} with SHA256 {expected_hash}')
    return candidates[0]


def compare_rows(actual, expected_path, keys, columns, atol=1e-10):
    expected = {tuple(r[k] for k in keys): r for r in rows(expected_path)}
    actual_by_key = {tuple(str(r[k]) for k in keys): r for r in actual}
    if len(actual_by_key) != len(actual) or set(expected) != set(actual_by_key):
        raise ValueError(f'Row keys differ for {expected_path.name}')
    errors = []
    for key, row in actual_by_key.items():
        for column in columns:
            value, recorded = float(row[column]), float(expected[key][column])
            if not np.isfinite([value, recorded]).all() or abs(value-recorded) > atol:
                raise ValueError(f'{expected_path.name}: {key} {column}: {value} vs {recorded}')
            errors.append(abs(value-recorded))
    return {'rows': len(actual), 'numeric_cells': len(errors), 'maximum_absolute_error': max(errors, default=0.0)}


def write_csv(path, data):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def recalculate_cluster(archive, output, code_dir):
    sys.path.insert(0, str(code_dir))
    from score_seed_repeats import read_repeats, analyze, BOOTSTRAP_SEED, DRAWS
    from score_seed_supplement import analyze_supplement
    root = unique_directory(archive, 'three_training_seeds_20261110')
    original = root/'seed_0/combined'
    original_args = root/'seed_0/catpred/results/args.json'
    data, masks, y, predictions, source_hashes = read_repeats(original, root, original_args)
    # Independently reconstruct membership from the released tables, not merely saved flags.
    manifest = json.loads((original/'manifest.json').read_text())
    train_path = find_file(archive, 'kcat-random_trainval.csv', manifest['input_sha256']['train'])
    test_path = find_file(archive, 'kcat-random_test.csv', manifest['input_sha256']['test'])
    train = rows(train_path)
    test = {r['Unnamed: 0']: r for r in rows(test_path)}
    if len(train) != 20835 or len(test) != 2316:
        raise ValueError('Published CatPred table sizes differ')
    excluded = test.pop('23536')
    if excluded['reactant_smiles'] != '[H]':
        raise ValueError('Expected excluded record23536/[H] not found')
    if set(test) != {r['record_id'] for r in data}:
        raise ValueError('Evaluation record IDs differ from published test after exclusion')
    for level in (99,80,60,40):
        field = f'sequence_{level}cluster'
        seen = {r[field] for r in train}
        derived = np.array([test[r['record_id']][field] not in seen for r in data])
        if not np.array_equal(derived, masks[f'ood_{level}']):
            raise ValueError(f'Published cluster membership differs at {level}%')
    actual_y = np.array([float(test[r['record_id']]['log10kcat_max']) for r in data])
    np.testing.assert_allclose(y, actual_y, rtol=0, atol=1e-12)
    mae, per_seed, contrasts = analyze(data, masks, y, predictions)
    supplement, per_seed_supplement = analyze_supplement(data, masks, y, predictions)
    main_path = root/'analysis/seed_repeat_results_01'
    supp_path = root/'analysis/seed_supplement_results_01'
    checks = {
        'mae_summary': compare_rows(mae, main_path/'summary.csv', ('model','test_set'), ('n','fits','mean_MAE','training_seed_SD','test_bootstrap_95_low','test_bootstrap_95_high')),
        'mae_per_seed': compare_rows(per_seed, main_path/'per_seed_mae.csv', ('model','test_set','training_seed'), ('n','MAE')),
        'mae_contrasts': compare_rows(contrasts, main_path/'contrasts.csv', ('model',), ('seed_0_delta','seed_1_delta','seed_2_delta','mean_delta','training_seed_SD','test_bootstrap_95_low','test_bootstrap_95_high')),
        'supplement_summary': compare_rows(supplement, supp_path/'summary.csv', ('model','test_set','metric'), ('n','fits','mean','training_seed_SD','test_bootstrap_95_low','test_bootstrap_95_high')),
        'supplement_per_seed': compare_rows(per_seed_supplement, supp_path/'per_seed_metrics.csv', ('model','test_set','metric','training_seed'), ('n','value')),
    }
    write_csv(output/'cluster_mae_summary.csv', mae)
    write_csv(output/'cluster_per_seed_mae.csv', per_seed)
    write_csv(output/'cluster_supplement_summary.csv', supplement)
    write_csv(output/'cluster_per_seed_supplement.csv', per_seed_supplement)
    return {'status':'passed', 'records':len(data), 'subset_sizes':{k:int(v.sum()) for k,v in masks.items()}, 'training_seeds':[0,1,2], 'bootstrap_seed':BOOTSTRAP_SEED,'bootstrap_draws':DRAWS,'checks':checks,'input_hashes':source_hashes}


def metrics(y, pred):
    e = pred-y
    return {'rmse':float(np.sqrt(np.mean(e*e))), 'mae':float(np.mean(np.abs(e))),
            'r2':float(1-np.sum(e*e)/np.sum((y-y.mean())**2)), 'pcc':float(np.corrcoef(y,pred)[0,1])}


def recalculate_dlkcat(archive, output):
    aggregate_root = unique_directory(archive, 'core_12_runs_20261101')
    recorded = json.loads((aggregate_root/'analysis/analysis.json').read_text())
    core_expected = recorded['core_aggregate_mean_sample_sd']
    result_rows = []
    hash_checks = 0
    for protocol in ('random','sequence_disjoint','matched_random','multi_constraint'):
        for seed in (11,22,33):
            run_id = f'{protocol}_{seed}_101'
            root = unique_directory(archive, run_id)
            result = json.loads((root/'result.json').read_text())
            if result['status'] != 'completed' or result['training_seed'] != 101 or result['split_seed'] != seed or result['protocol'] != protocol:
                raise ValueError(f'Unexpected run configuration: {run_id}')
            split_path = find_file(archive, f'{protocol}_{seed}.csv', result['split_sha256'])
            find_file(archive, 'dlkcat_argus.csv', result['source_sha256'])
            hash_checks += 2
            split_test = [r for r in rows(split_path) if r['split']=='test']
            prediction = rows(root/'test_predictions.csv')
            if [r['record_id'] for r in prediction] != [r['record_id'] for r in split_test]:
                raise ValueError(f'Test record order differs: {run_id}')
            y = np.array([float(r['y_true_log10']) for r in prediction])
            pred = np.array([float(r['y_pred_log10']) for r in prediction])
            np.testing.assert_allclose(y, [float(r['log10_label_value']) for r in split_test], rtol=0, atol=1e-12)
            measured = metrics(y,pred)
            for key,value in measured.items():
                if abs(value-result['test_metrics_log10'][key]) > 1e-10:
                    raise ValueError(f'Per-run metric differs: {run_id} {key}')
            result_rows.append({'run_id':run_id,'protocol':protocol,'split_seed':seed,'training_seed':101,'n_test':len(y),**measured})
    aggregate = []
    max_error = 0.0
    for protocol in core_expected:
        chosen = [r for r in result_rows if r['protocol']==protocol]
        for metric in ('rmse','mae','r2','pcc'):
            values=np.array([r[metric] for r in chosen])
            mean=float(values.mean());sd=float(values.std(ddof=1))
            expected=core_expected[protocol][metric]
            error=max(abs(mean-expected['mean']),abs(sd-expected['sd']))
            if error > 1e-10: raise ValueError(f'Aggregate differs: {protocol}/{metric}')
            max_error=max(max_error,error)
            aggregate.append({'protocol':protocol,'metric':metric,'n_runs':3,'mean':mean,'sample_sd':sd})
    write_csv(output/'dlkcat_per_run_metrics.csv',result_rows)
    write_csv(output/'dlkcat_table_s6_metrics.csv',aggregate)
    return {'status':'passed','runs':12,'split_seeds':[11,22,33],'training_seed':101,'source_and_split_hash_checks':hash_checks,'maximum_aggregate_absolute_error':max_error}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--scoring-code',type=Path,default=Path(__file__).resolve().parents[1]/'experiments/cluster_unseen_prediction')
    args=parser.parse_args()
    archive=args.archive.resolve();output=args.output.resolve()
    if not archive.is_dir(): raise ValueError('Archive does not exist')
    if output == archive or archive in output.parents: raise ValueError('Output must be outside the read-only archive')
    output.mkdir(parents=True,exist_ok=True)
    report={'scope':'Fixed-prediction recalculation; no retraining. Bootstrap conditional on three fitted models.', 'cluster_unseen_prediction':recalculate_cluster(archive,output,args.scoring_code.resolve()), 'dlkcat_protocol_comparison':recalculate_dlkcat(archive,output)}
    (output/'prediction_verification.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':'passed','cluster_models':5,'cluster_training_seeds':3,'dlkcat_runs':12,'report':str(output/'prediction_verification.json')},indent=2))


if __name__=='__main__':
    main()
