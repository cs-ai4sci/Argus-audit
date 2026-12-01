"""Sequential immutable DLKcat CUDA matrix with per-run integrity gates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    temporary=Path(str(path)+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    os.replace(temporary,path)


def verify_result(output, entry, seed, epochs):
    import numpy as np
    import pandas as pd
    import torch
    root=Path(output)
    result=json.loads((root/'result.json').read_text())
    assert result['status']=='completed' and result['scope']=='full_records_training_run'
    assert result['effective_device']=='cuda'
    assert result['split_sha256']==entry['sha256'] and sha(entry['file'])==entry['sha256']
    assert result['protocol']==entry['protocol'] and result['split_seed']==entry['split_seed'] and result['training_seed']==seed
    history=[json.loads(x) for x in (root/'history.jsonl').read_text().splitlines()]
    assert len(history)==epochs and [x['epoch'] for x in history]==list(range(1,epochs+1))
    best=min(history,key=lambda x:x['validation_metrics_log10']['rmse'])
    assert result['selected_epoch']==best['epoch']
    assert abs(result['best_validation_rmse_log10']-best['validation_metrics_log10']['rmse'])<1e-12
    frame=pd.read_csv(entry['file'],keep_default_na=False,low_memory=False)
    test=frame.loc[frame.split.eq('test')]
    prediction=pd.read_csv(root/'test_predictions.csv',keep_default_na=False)
    assert list(prediction.record_id)==list(test.record_id) and prediction.record_id.is_unique
    np.testing.assert_allclose(prediction.y_true_log10,test.log10_label_value,rtol=0,atol=1e-12)
    assert np.isfinite(prediction.y_pred_log10).all()
    for key,value in [('protocol',entry['protocol']),('split_seed',entry['split_seed']),('training_seed',seed)]:
        assert prediction[key].eq(value).all()
    assert result['counts']=={s:int(frame.split.eq(s).sum()) for s in ['train','val','test']}
    checkpoint=torch.load(root/'best_model.pt',map_location='cpu',weights_only=True)
    assert checkpoint['selected_epoch']==result['selected_epoch'] and checkpoint['split_sha256']==entry['sha256']
    assert all(torch.isfinite(value).all() for value in checkpoint['state_dict'].values())
    return {'status':'verified','selected_epoch':result['selected_epoch'],'counts':result['counts'],
            'test_metrics_log10':result['test_metrics_log10'],'seconds':result['total_seconds']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-dir',required=True)
    parser.add_argument('--config',required=True)
    parser.add_argument('--output-dir',required=True)
    args=parser.parse_args()
    output=Path(args.output_dir).resolve();output.mkdir(parents=True,exist_ok=False)
    prepared=Path(args.prepared_dir).resolve();config=Path(args.config).resolve()
    settings=json.loads(config.read_text())
    if settings['device']!='cuda':raise ValueError('Explicit CUDA required')
    manifest=json.loads((prepared/'manifest.json').read_text())
    plan_config=json.loads((prepared/'config.json').read_text())
    assert manifest['status']=='splits_verified'
    entries={(x['protocol'],x['split_seed']):x for x in manifest['protocols']}
    plan=[]
    for split_seed in plan_config['split_seeds']:
        for protocol in plan_config['protocols']:
            for training_seed in plan_config['training_seeds']:
                entry=entries[protocol,split_seed]
                plan.append({'protocol':protocol,'split_seed':split_seed,'training_seed':training_seed,
                             'entry':entry,'status':'pending'})
    config_sha=sha(config)
    status={'status':'running','total_runs':len(plan),'completed_runs':0,'failed_runs':0,'runs':plan,
            'config_sha256':config_sha,'python':sys.executable,'pid':os.getpid(),
            'started_at_unix':time.time(),'execution':'single CUDA child at a time; halt on first failure'}
    atomic_json(output/'matrix_status.json',status)
    try:
        for index,job in enumerate(plan):
            if sha(config)!=config_sha:raise ValueError('Config changed during matrix')
            key=f"{job['protocol']}_{job['split_seed']}_{job['training_seed']}"
            run=output/key
            job.update(status='running',directory=str(run),started_at_unix=time.time())
            status['active_run']=key
            atomic_json(output/'matrix_status.json',status)
            cmd=[sys.executable,'-u',str(Path(__file__).parent/'dlkcat_adapter.py'),
                 '--prepared-dir',str(prepared),'--output-dir',str(run),'--protocol',job['protocol'],
                 '--split-seed',str(job['split_seed']),'--training-seed',str(job['training_seed']),
                 '--config',str(config)]
            with (output/f'{key}_execution.log').open('x') as stream:
                child=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT)
                job['child_pid']=child.pid
                atomic_json(output/'matrix_status.json',status)
                code=child.wait()
            job['exit_code']=code
            if code:raise RuntimeError(f'{key} failed with exit {code}; preserve output and halt queue')
            job['verification']=verify_result(run,job['entry'],job['training_seed'],settings['epochs'])
            job.update(status='completed',ended_at_unix=time.time())
            status['completed_runs']=index+1
            atomic_json(output/'matrix_status.json',status)
        status.update(status='completed',active_run=None,ended_at_unix=time.time())
        atomic_json(output/'matrix_status.json',status)
    except Exception:
        for job in plan:
            if job['status']=='running':job['status']='failed'
        status.update(status='failed',failed_runs=1,ended_at_unix=time.time())
        (output/'failure.log').write_text(traceback.format_exc())
        atomic_json(output/'matrix_status.json',status)
        raise


if __name__=='__main__':main()
