"""Argus audit evidence linked to twelve immutable completed DLKcat experiments."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from argus.tools.benchmark_reliability import (METHOD_VERSION,audit_boundary,ec_shift,target_shift,validate_identity_fields)
from experiments.downstream_evaluation.analyze_reduced_core import calc

SIMILARITY_COLUMNS=['mean_max_sequence_identity','median_max_sequence_identity','p90_max_sequence_identity','sequence_identity_ge_40_rate','sequence_identity_ge_80_rate','sequence_identity_eq_100_rate']
AUDIT_METRICS=['exact_pair_overlap_rate','exact_sequence_overlap_rate','substrate_overlap_rate','target_wasserstein_distance','ec_level1_jsd','ec_level2_jsd','unseen_ec_rate']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write_json(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def validate_completed(result,prediction,data,split_path,protocol,seed,training_seed):
    if result.get('status')!='completed' or result.get('scope')!='full_records_training_run':raise ValueError('Missing full completed run')
    if result.get('protocol')!=protocol or result.get('split_seed')!=seed or result.get('training_seed')!=training_seed:raise ValueError('Protocol/seed mismatch')
    if result.get('split_sha256')!=sha(split_path):raise ValueError('Split hash mismatch')
    test=data.loc[data.split.eq('test')]
    if prediction.record_id.duplicated().any() or list(prediction.record_id)!=list(test.record_id):raise ValueError('Prediction record IDs mismatch')
    if not np.allclose(prediction.y_true_log10,test.log10_label_value,rtol=0,atol=1e-12):raise ValueError('Prediction labels mismatch')
    for k,v in [('protocol',protocol),('split_seed',seed),('training_seed',training_seed)]:
        if k not in prediction or not prediction[k].eq(v).all():raise ValueError('Prediction protocol/seed mismatch')
    if not np.isfinite(prediction[['y_true_log10','y_pred_log10']]).all().all():raise ValueError('Nonfinite predictions')
    measured=calc(prediction.y_true_log10.to_numpy(),prediction.y_pred_log10.to_numpy())
    for k,v in measured.items():
        supplied=result.get('test_metrics_log10',{}).get(k)
        if supplied is None or not np.isfinite(supplied):raise ValueError(f'Missing performance metric: {k}')
        if abs(supplied-v)>1e-10:raise ValueError('Reported performance does not match predictions')
    return measured


def correlation(a,b):
    pair=pd.DataFrame({'a':a,'b':b}).replace([np.inf,-np.inf],np.nan).dropna()
    n=len(pair)
    if n<3:return {'spearman_rho':None,'n':n,'reason':'Fewer than 3 available instances'}
    if pair.a.nunique()<2 or pair.b.nunique()<2:return {'spearman_rho':None,'n':n,'reason':'Constant metric'}
    return {'spearman_rho':float(spearmanr(pair.a,pair.b).statistic),'n':n,'reason':'Exploratory; protocol-confounded and statistically dependent; no p-value'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True);parser.add_argument('--output-dir',required=True)
    args=parser.parse_args();config_path=Path(args.config).resolve();c=json.loads(config_path.read_text());out=Path(args.output_dir).resolve();out.mkdir(parents=True,exist_ok=False)
    for d in ['evidence','results','figures','reports']: (out/d).mkdir()
    write_json(out/'config.json',c)
    prepared=ROOT/c['prepared_dir'];raw=ROOT/c['model_results_dir'];run_rows=[];boundary_rows=[];failures=[];manifest=[];strata=[]
    log=(out/'execution.jsonl').open('x');records=(out/'results/record_audit_predictions.jsonl').open('x')
    def event(value):log.write(json.dumps({'time':now(),**value},allow_nan=False)+'\n');log.flush()
    try:
        for seed in c['split_seeds']:
            for protocol in c['protocols']:
                name=f"{protocol}_{seed}_{c['training_seed']}";split=prepared/'splits'/f'{protocol}_{seed}.csv';d=raw/name;t=time.perf_counter()
                try:
                    event({'instance':name,'stage':'start','split_path':str(split),'split_sha256':sha(split)})
                    data=pd.read_csv(split,keep_default_na=False,low_memory=False);result=json.loads((d/'result.json').read_text());prediction=pd.read_csv(d/'test_predictions.csv',keep_default_na=False)
                    measured=validate_completed(result,prediction,data,split,protocol,seed,c['training_seed'])
                    quality=validate_identity_fields(data)
                    history=[json.loads(x) for x in (d/'history.jsonl').read_text().splitlines()]
                    if [x['epoch'] for x in history]!=list(range(1,51)) or result['selected_epoch']!=min(history,key=lambda x:x['validation_metrics_log10']['rmse'])['epoch']:raise ValueError('Invalid validation checkpoint selection')
                    if not np.allclose(np.log10(data.label_value),data.log10_label_value,rtol=0,atol=5.1e-9):raise ValueError('Target transform mismatch')
                    if not data.label_unit.eq('s^(-1)').all():raise ValueError('Unit mismatch')
                    tt_annotations=None;tt=None
                    for exposure,evaluation in c['boundaries']:
                        verified,annotations=audit_boundary(split,data,exposure,evaluation)
                        left=data.loc[data.split.eq(exposure)];right=data.loc[data.split.eq(evaluation)]
                        shifts=target_shift(left.log10_label_value,right.log10_label_value);ec,ec_info=ec_shift(left.ec_number,right.ec_number)
                        row={'protocol':protocol,'seed':seed,'training_seed':c['training_seed'],'dataset_hash':result['source_sha256'],'split_hash':sha(split),
                             'exposure':exposure,'evaluation':evaluation,'exposure_size':len(left),'evaluation_size':len(right),**shifts,**ec}
                        for rule,item in verified.items():
                            row[rule+'_overlap_rate']=item['affected_rate'];row[rule+'_overlap_count']=item['affected_count'];row[rule+'_cross_record_pair_count']=item['cross_record_pair_count']
                            ev=item['verification'];fname=f'{name}__{exposure}_{evaluation}__{rule}.json';write_json(out/'evidence'/fname,ev)
                            event({'instance':name,'stage':'Argus.verify_policy','boundary':f'{exposure}--{evaluation}','rule':rule,'evidence_id':ev['evidence_id'],'verification_complete':ev['verification_complete'],'verdict':ev['verdict'],'affected_evaluation_records':item['affected_count'],'cross_record_pairs':item['cross_record_pair_count'],'evidence_path':fname})
                        row.update({key:None for key in SIMILARITY_COLUMNS});row['similarity_missing_reason']=c['sequence_similarity']['reason']
                        write_json(out/'evidence'/f'{name}__{exposure}_{evaluation}__metadata.json',{'identity_quality':quality,'ec_info':ec_info,'ec_annotation_source':'Original DLKcat JSON ECNumber; scripts/prepare_dlkcat_dataset.py; not a new annotation or validated functional gold standard','sequence_similarity':c['sequence_similarity'],'scope_interpretation':{'relation_verified':'Exact overlap presence/absence, conditional on supplied policy','protocol':'random exposure allowed' if protocol in ['random','matched_random'] else 'exact sequence exclusivity' if protocol=='sequence_disjoint' else 'exact sequence and substrate exclusivity','scientific_violation':'Overlap is a violation only relative to an explicitly declared generalization target; not automatic leakage'}})
                        for level,cov in ec_info['coverage'].items():
                            for k,v in cov.items():row[f'ec_{level}_{k}']=v
                        boundary_rows.append(row)
                        if exposure=='train' and evaluation=='test':tt=row;tt_annotations=annotations
                    entry={**tt,'train_size':int(data.split.eq('train').sum()),'validation_size':int(data.split.eq('val').sum()),'test_size':int(data.split.eq('test').sum()),
                           **{'test_'+k:v for k,v in measured.items()},'selected_epoch':result['selected_epoch'],'last_validation_rmse':history[-1]['validation_metrics_log10']['rmse'],
                           'best_validation_rmse':result['best_validation_rmse_log10'],'input_path':str(split),'result_path':str(d/'result.json'),'argus_method_version':METHOD_VERSION}
                    run_rows.append(entry)
                    pp=prediction.set_index('record_id');groups={}
                    for annotation in tt_annotations:
                        rid=annotation['record_id'];pr=pp.loc[rid];seq=annotation['rules']['exact_sequence']['present'];sub=annotation['rules']['substrate']['present'];group='both_seen' if seq and sub else 'sequence_only' if seq else 'substrate_only' if sub else 'neither_seen'
                        value={**annotation,'protocol':protocol,'seed':seed,'training_seed':c['training_seed'],'y_true_log10':float(pr.y_true_log10),'y_pred_log10':float(pr.y_pred_log10),'absolute_error':float(abs(pr.y_pred_log10-pr.y_true_log10)),'exposure_group':group,
                               'interpretation':'Exact exposure pattern; not a causal risk score or automatic leakage verdict'}
                        records.write(json.dumps(value,allow_nan=False)+'\n');groups.setdefault(group,[]).append(value)
                    for group,items in groups.items():
                        y=np.array([x['y_true_log10'] for x in items]);p=np.array([x['y_pred_log10'] for x in items]);strata.append({'protocol':protocol,'seed':seed,'exposure_group':group,'n':len(items),'rmse':float(np.sqrt(np.mean((p-y)**2))),'mae':float(np.mean(abs(p-y))),'label_mean':float(y.mean()),'label_sd':float(y.std())})
                    manifest.append({'instance':name,'status':'completed','started_duration_seconds':time.perf_counter()-t,'input_sha256':sha(split),'result_sha256':sha(d/'result.json'),'prediction_sha256':sha(d/'test_predictions.csv'),'history_sha256':sha(d/'history.jsonl'),'quality':quality})
                    event({'instance':name,'stage':'completed','seconds':time.perf_counter()-t});print(f'{name} audited ({time.perf_counter()-t:.1f}s)',flush=True)
                except Exception:
                    failure={'instance':name,'error':traceback.format_exc()};failures.append(failure);event({'instance':name,'stage':'error','error':failure['error']})
                    (out/'evidence'/f'{name}_failure.log').write_text(failure['error'])
        df=pd.DataFrame(run_rows)
        if df.empty:raise RuntimeError('No auditable matched model instances')
        # The canonical substrate fields above use the requested public names.
        df.to_csv(out/'results/audit_performance_merged.csv',index=False)
        pd.DataFrame(boundary_rows).to_csv(out/'results/audit_boundaries.csv',index=False)
        pd.DataFrame(strata).to_csv(out/'results/record_exposure_strata.csv',index=False)
        stats=[]
        for protocol,part in df.groupby('protocol',sort=False):
            for metric in [*AUDIT_METRICS,*SIMILARITY_COLUMNS]:
                values=part[metric].dropna();stats.append({'protocol':protocol,'metric':metric,'n':len(values),'mean':float(values.mean()) if len(values) else None,'sd':float(values.std(ddof=1)) if len(values)>1 else None,'min':float(values.min()) if len(values) else None,'max':float(values.max()) if len(values) else None})
        pd.DataFrame(stats).to_csv(out/'results/audit_metrics_by_protocol.csv',index=False)
        correlations=[]
        for audit in [*AUDIT_METRICS,'mean_max_sequence_identity']:
            for metric in ['test_rmse','test_pcc','test_r2']:
                correlations.append({'audit_metric':audit,'performance_metric':metric,**correlation(df[audit],df[metric])})
        pd.DataFrame(correlations).to_csv(out/'results/audit_performance_correlations.csv',index=False)
        write_json(out/'results/instance_manifest.json',{'completed':manifest,'failures':failures})
        write_json(out/'results/missing_metrics.json',{key:c['sequence_similarity']['reason'] for key in SIMILARITY_COLUMNS})
        write_json(out/'results/analysis_scope.json',{'instances':len(df),'model':'DLKcat','training_seed':c['training_seed'],'split_seeds':c['split_seeds'],'not_independent':True,'p_values_computed':False,'new_model_training':False,'execution':'deterministic Argus tool extension + independent verify_policy; no new LLM agent run','multiconstraint_training_set_identical':'verified in prior completed analysis; different validation/test and selected checkpoints'})
        from ec_evidence import generate
        write_json(out/'results/ec_novelty_verification.json',generate(prepared,c,ROOT))
        render(df,out,c)
        from write_reports import reports
        reports(df,pd.DataFrame(stats),pd.DataFrame(correlations),pd.DataFrame(strata),out,c,manifest,failures)
        records.close();log.close()
        write_json(out/'manifest.json',{'status':'completed' if not failures else 'completed_with_instance_failures','created_at':now(),'config_sha256':sha(config_path),'argus_tool_sha256':sha(ROOT/'argus/tools/benchmark_reliability.py'),'runner_sha256':sha(__file__),'verifier_sha256':sha(ROOT/'argus/core/policy_verification.py'),'completed_instances':len(manifest),'failed_instances':len(failures),'outputs':{str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file() and 'mpl_cache' not in str(f)}})
        print(str(out),flush=True)
    except Exception:
        (out/'failure.log').write_text(traceback.format_exc());raise
    finally:
        if not records.closed:records.close()
        if not log.closed:log.close()


def render(df,out,c):
    os.environ.setdefault('MPLCONFIGDIR',str(out/'mpl_cache'))
    os.environ.setdefault('XDG_CACHE_HOME',str(out/'cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    colors=['#276d9b','#da873d','#42866e','#a64b58'];names=['Random','Sequence-disjoint','Matched Random','Multi-constraint']
    def save(fig,name):
        fig.tight_layout()
        for extension in ['pdf','png']:fig.savefig(out/'figures'/f'{name}.{extension}',dpi=220,bbox_inches='tight')
        plt.close(fig)
    columns=['exact_pair_overlap_rate','exact_sequence_overlap_rate','substrate_overlap_rate','target_wasserstein_distance','ec_level1_jsd','ec_level2_jsd','unseen_ec_rate']
    raw=df.groupby('protocol')[columns].mean().reindex(c['protocols']);lo=raw.min();span=raw.max()-lo;z=(raw-lo)/span.replace(0,np.nan)
    fig,ax=plt.subplots(figsize=(11.5,3.8));im=ax.imshow(z,cmap='Blues',vmin=0,vmax=1,aspect='auto')
    ax.set(yticks=range(4),yticklabels=names,xticks=range(len(columns)),xticklabels=['Pair\noverlap','Sequence\noverlap','Substrate\noverlap','Target\nW1','EC L1\nJSD','EC L2\nJSD','Unseen\ncomplete EC'])
    for i in range(4):
        for j in range(len(columns)):ax.text(j,i,f'{raw.iloc[i,j]:.3f}',ha='center',va='center',color='white' if z.iloc[i,j]>.65 else 'black')
    fig.colorbar(im,ax=ax,label='Column-wise min–max across protocol means');save(fig,'figure_a_protocol_audit_heatmap')
    fig,axes=plt.subplots(1,4,figsize=(14,3.6))
    for ax,metric,title in zip(axes,['mean_max_sequence_identity','exact_pair_overlap_rate','target_wasserstein_distance','ec_level1_jsd'],['Maximum sequence identity','Exact pair overlap rate','Target Wasserstein distance','EC L1 JSD']):
        valid=df[[metric,'test_rmse']].dropna();rho=correlation(df[metric],df.test_rmse)
        if valid.empty:
            ax.text(.5,.5,'Not computed\nNo exhaustive identity cache',ha='center',va='center',transform=ax.transAxes)
            ax.set_axis_off()
        else:
            for p,color,label in zip(c['protocols'],colors,names):
                part=df.loc[df.protocol.eq(p)];ax.scatter(part[metric],part.test_rmse,s=28,color=color,label=label)
        ax.set(xlabel=title,ylabel='Test RMSE (log10 kcat)',title=f"n={rho['n']}"+(f", rho={rho['spearman_rho']:.2f}" if rho['spearman_rho'] is not None else ''))
    axes[1].legend(fontsize=6);save(fig,'figure_b_audit_performance_association')
    random=df.loc[df.protocol.eq('random')].sort_values('seed');x=np.arange(len(random));fig,axes=plt.subplots(1,5,figsize=(14,3.5))
    axes[0].bar(x,random.test_rmse,color=colors[0]);axes[0].set_ylabel('Test RMSE (log10 kcat)')
    axes[1].bar(x,random.test_pcc,color=colors[0]);axes[1].set_ylabel('Test PCC')
    axes[2].plot(x,random.exact_pair_overlap_rate,marker='o',label='Pair overlap');axes[2].plot(x,random.exact_sequence_overlap_rate,marker='o',label='Sequence overlap');axes[2].plot(x,random.substrate_overlap_rate,marker='o',label='Substrate overlap');axes[2].set_ylabel('Affected test record fraction');axes[2].legend(fontsize=6)
    axes[3].plot(x,random.target_wasserstein_distance,marker='o');axes[3].set_ylabel('Target Wasserstein (log10 kcat)')
    axes[4].plot(x,random.ec_level1_jsd,marker='o');axes[4].set_ylabel('EC L1 JSD (base 2)')
    for ax in axes:ax.set(xticks=x,xticklabels=random.seed.astype(str),xlabel='Split seed')
    save(fig,'figure_c_random_split_case_study')


if __name__=='__main__':main()
