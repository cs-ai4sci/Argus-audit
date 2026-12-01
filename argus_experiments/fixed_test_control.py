"""Fixed-heldout training-exposure controls for RQ3, using existing predictors.

This is an author-defined processed-key sensitivity experiment. It does not
establish a violation of a published protocol or retrain the DLKcat neural model.
"""
from __future__ import annotations
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from argus.core.policy_verification import normalize_policy_value, policy_value_missing, verify_policy
from argus.core.provenance import collect_run_manifest
from argus.models.policy import AuditPolicy
from .downstream import MeanRegressor, HierarchicalGroupMeanRegressor, HashedRidgeRegressor


def exposure_conditions(frame: pd.DataFrame, policy: AuditPolicy, seeds: list[int]) -> dict[str, Any]:
    """Return exact original row positions. Labels never select removals."""
    if policy.criterion != 'exact_key_exclusivity':
        raise ValueError('Fixed-test control currently supports explicit exact-key policies only')
    if any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError('Provide unique integer control seeds')
    missing = set(policy.columns+[policy.split_column])-set(frame)
    if missing:
        raise ValueError('Missing policy columns: '+str(sorted(missing)))
    sides=frame[policy.split_column]
    if sides.isna().any() or not set(sides).issubset(set(policy.train_values+policy.test_values+policy.ignored_split_values)):
        raise ValueError('Unresolved original split membership')
    train=frame.index[sides.isin(policy.train_values)].tolist()
    test=frame.index[sides.isin(policy.test_values)].tolist()
    if not train or not test:
        raise ValueError('Original exposure and heldout records are required')
    keys={}
    for index in train+test:
        values=[str(frame.at[index,column]) for column in policy.columns]
        normalized=tuple(normalize_policy_value(v,policy.normalization) for v in values)
        if any(policy_value_missing(value,policy.unknown_values) for value in (*values,*normalized)):
            raise ValueError('Missing policy values cannot be used as shared scientific keys')
        keys[index]=normalized
    test_keys={keys[index] for index in test}
    removed=[index for index in train if keys[index] in test_keys]
    retained=[index for index in train if keys[index] not in test_keys]
    random_controls={str(seed):sorted(np.random.default_rng(seed).choice(train,size=len(retained),replace=False).tolist())
                     for seed in seeds}
    return {'original_train_indices':train,'fixed_test_indices':test,'retained_train_indices':retained,
            'removed_train_indices':removed,'random_train_indices':random_controls,
            'selection_uses_target_labels':False,'scope':'exact supplied keys on processed original records'}


def _write(path:Path,value):
    with path.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def run_fixed_test_control(dataset_path, policies:list[AuditPolicy], output_dir,
                           seeds=(11,29,47), target_column='log10_label_value') -> dict:
    """Keep the original heldout rows/targets unchanged in every condition."""
    if not policies or len({policy.policy_id for policy in policies})!=len(policies):
        raise ValueError('Distinct explicit policies are required')
    source=Path(dataset_path).resolve(strict=True)
    before_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    settings={'policies':[p.model_dump(mode='json') for p in policies],
              'control_seeds':list(seeds),'target_column':target_column}
    manifest_start=collect_run_manifest(source,settings,runtime_mode='deterministic_fixed_test_control',output_path=output_dir)
    experiment_root=Path(__file__).resolve().parent
    experiment_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (experiment_root/name for name in ['fixed_test_control.py','downstream.py','repair.py','oracle.py'])}
    out=Path(output_dir).resolve();out.mkdir(parents=True,exist_ok=False)
    frame=pd.read_csv(source,dtype=str,keep_default_na=False)
    if target_column not in frame:
        raise ValueError('Target column is absent')
    target=pd.to_numeric(frame[target_column],errors='coerce')
    if target.isna().any() or not np.isfinite(target.to_numpy()).all():
        raise ValueError('Invalid target values require explicit eligibility reconstruction before this experiment')
    results=[];conditions=[]
    for policy in policies:
        plan=exposure_conditions(frame,policy,list(seeds))
        fixed_test=plan['fixed_test_indices']; original_train=plan['original_train_indices']
        if len(fixed_test)<2:
            raise ValueError('At least two fixed heldout records are required')
        directory=out/policy.policy_id
        if Path(policy.policy_id).name!=policy.policy_id or policy.policy_id in {'.','..'}:
            raise ValueError('Policy ID must be a safe output-directory name')
        directory.mkdir()
        _write(directory/'policy.json',policy.model_dump(mode='json'))
        _write(directory/'exposure_conditions.json',plan)
        fixed_signature=hashlib.sha256(json.dumps({'rows':fixed_test,'targets':target.loc[fixed_test].tolist()},
                                      sort_keys=True).encode()).hexdigest()
        choices=[('original_exposure',None,original_train),('dependency_removed',None,plan['retained_train_indices'])]
        choices += [('size_matched_random',int(seed),indices) for seed,indices in plan['random_train_indices'].items()]
        for condition,seed,train_indices in choices:
            condition_id=condition if seed is None else condition+'_'+str(seed)
            if set(train_indices)&set(fixed_test):
                raise AssertionError('Training exposure intersects fixed heldout rows')
            condition_frame=frame.copy()
            split='__argus_control_split__'
            while split in frame: split+='_' # never overwrite a scientific column
            condition_frame[split]='excluded'
            condition_frame.loc[train_indices,split]='train';condition_frame.loc[fixed_test,split]='test'
            condition_path=directory/(condition_id+'.csv')
            with condition_path.open('x',encoding='utf-8',newline='') as stream:
                condition_frame.to_csv(stream,index=False)
            check_policy=AuditPolicy.model_validate({**policy.model_dump(mode='json'),'split_column':split,
                'train_values':['train'],'test_values':['test'],'ignored_split_values':['excluded']})
            verified=verify_policy(condition_path,check_policy)
            _write(directory/(condition_id+'_verification.json'),verified)
            condition_record={'policy_id':policy.policy_id,'condition':condition,'seed':seed,
                'n_train':len(train_indices),'n_test':len(fixed_test),'fixed_test_signature':fixed_signature,
                'residual_pair_count':verified['pair_count'],'affected_test_count':verified['affected_test_count'],
                'verification_complete':verified['verification_complete'],
                'training_target_mean':float(target.loc[train_indices].mean()) if train_indices else None,
                'test_target_mean':float(target.loc[fixed_test].mean()),
                'dataset_path':str(condition_path),'dataset_sha256':hashlib.sha256(condition_path.read_bytes()).hexdigest(),
                'status':'completed' if len(train_indices)>=2 else 'infeasible_insufficient_training_records'}
            conditions.append(condition_record)
            if len(train_indices)<2: continue
            for factory in (MeanRegressor,HierarchicalGroupMeanRegressor,HashedRidgeRegressor):
                model=factory()
                training=frame.loc[train_indices].reset_index(drop=True)
                testing=frame.loc[fixed_test].reset_index(drop=True)
                y_train=target.loc[train_indices].reset_index(drop=True); y_test=target.loc[fixed_test].to_numpy()
                pred=model.fit(training,y_train).predict(testing)
                prediction_path=directory/(condition_id+'_'+model.name+'_predictions.csv')
                predictions=pd.DataFrame({'original_row_index':fixed_test,'observed':y_test,'predicted':pred})
                if 'record_id' in frame:
                    predictions.insert(1,'record_id',frame.loc[fixed_test,'record_id'].to_numpy())
                with prediction_path.open('x',encoding='utf-8',newline='') as stream:
                    predictions.to_csv(stream,index=False)
                row={**condition_record,'model':model.name,'rmse':float(np.sqrt(mean_squared_error(y_test,pred))),
                     'mae':float(mean_absolute_error(y_test,pred)),
                     'r2':float(r2_score(y_test,pred)) if float(np.var(y_test))>0 else None,
                     'predictions_path':str(prediction_path),
                     'predictions_sha256':hashlib.sha256(prediction_path.read_bytes()).hexdigest()}
                results.append(row)
    after_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    if after_hash!=before_hash: raise RuntimeError('Original data changed; experimental outputs must not be accepted')
    metrics=pd.DataFrame(results)
    with (out/'metrics.csv').open('x',encoding='utf-8',newline='') as stream: metrics.to_csv(stream,index=False)
    report={'experiment_version':'argus_fixed_test_control_v1','execution_status':'completed',
        'source_sha256':before_hash,'source_preserved':True,'records':len(frame),'control_seeds':list(seeds),
        'models':['mean_baseline','hierarchical_group_mean','hashed_ridge'],
        'actual_model_fits':len(results),'conditions':conditions,'metrics':results,
        'llm_calls':0,'original_dlkcat_neural_model_retrained':False,
        'reference_status':'author_defined_operational_policy_not_external_semantic_gold',
        'limitations':['Fixed heldout rows and targets remove the changed-test-set confound.',
            'Dependency-based removal changes training composition; random controls match size, not every distribution.',
            'Predictors are existing shortcut-sensitive diagnostics, not original DLKcat neural retraining.',
            'Canonical IDs and exact sequence-hash groups are processed proxies, not independently recovered biochemical identity or homology.',
            'Policies are author-defined diagnostics, not claims of violations of a publication promise.',
            'Control seeds are repeated removal draws, not independent benchmarks; no causal or significance claim follows automatically.']}
    report['run_manifest']=collect_run_manifest(source,settings,runtime_mode='deterministic_fixed_test_control',
        output_path=out,artifacts={'metrics':out/'metrics.csv'})
    report['source_code_unchanged_during_run']=(manifest_start['source_hashes']==report['run_manifest']['source_hashes']
        and all(hashlib.sha256((experiment_root/name).read_bytes()).hexdigest()==digest for name,digest in experiment_hashes.items()))
    report['run_manifest']['experiment_source_hashes']=experiment_hashes
    if not report['source_code_unchanged_during_run']:
        report['execution_status']='invalid_source_changed_during_run'
    _write(out/'report.json',report)
    return report
