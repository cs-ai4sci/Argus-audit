"""Validate and describe completed 12-run core; supplementary runs kept separate."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

ORDER=['random','sequence_disjoint','matched_random','multi_constraint']
LABELS=['Random','Sequence-disjoint','Matched Random','Multi-constraint']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calc(y,p):
    return {'rmse':float(np.sqrt(np.mean((p-y)**2))),'mae':float(np.mean(abs(p-y))),
            'r2':float(1-np.sum((p-y)**2)/np.sum((y-y.mean())**2)),'pcc':float(np.corrcoef(y,p)[0,1])}


def summarize(rows):
    return {metric:{'mean':float(np.mean([r[metric] for r in rows])),
                    'sd':float(np.std([r[metric] for r in rows],ddof=1)) if len(rows)>1 else None,
                    'values':[r[metric] for r in rows]} for metric in ['rmse','mae','r2','pcc']}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--raw-dir',required=True);ap.add_argument('--prepared-dir',required=True);ap.add_argument('--output-dir',required=True)
    args=ap.parse_args();raw=Path(args.raw_dir);prepared=Path(args.prepared_dir);out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=False)
    snapshot=json.loads((raw/'snapshot.json').read_text());plan=snapshot['plan'];core_names=set(plan['run_names'])
    assert len(core_names)==12 and plan['split_seeds']==[11,22,33] and plan['training_seeds']==[101]
    jobs=snapshot['matrix_status']['runs'];verified={f"{j['protocol']}_{j['split_seed']}_{j['training_seed']}":j for j in jobs if j['status']=='completed'}
    assert core_names<=set(verified)
    frames={};rows=[];hashes={};curves={};core_predictions={};selected_sets={}
    for name,job in verified.items():
        root=raw/name;r=json.loads((root/'result.json').read_text());protocol=r['protocol'];seed=r['split_seed'];train_seed=r['training_seed']
        assert job['verification']['status']=='verified'
        assert r['status']=='completed' and r['scope']=='full_records_training_run' and r['effective_device']=='cuda'
        assert name==f'{protocol}_{seed}_{train_seed}'
        assert r['config']['epochs']==50
        split=prepared/'splits'/f'{protocol}_{seed}.csv'
        assert sha(split)==r['split_sha256']==job['entry']['sha256']
        hashes[str(split.resolve())]=sha(split)
        for f in root.iterdir():
            if f.is_file():hashes[str(f.resolve())]=sha(f)
        key=(protocol,seed)
        if key not in frames:frames[key]=pd.read_csv(split,keep_default_na=False,low_memory=False)
        data=frames[key];train=data.loc[data.split.eq('train')];test=data.loc[data.split.eq('test')]
        prediction=pd.read_csv(root/'test_predictions.csv',keep_default_na=False);oov=pd.read_csv(root/'oov_by_record.csv',keep_default_na=False)
        selected=pd.read_csv(root/'selected_records.csv',keep_default_na=False)
        assert selected.record_id.is_unique and set(selected.record_id)==set(data.record_id)
        sides=selected.set_index('record_id')['split'].reindex(data.record_id).to_numpy();assert list(sides)==list(data.split)
        assert prediction.record_id.is_unique and list(prediction.record_id)==list(test.record_id)
        assert oov.record_id.is_unique and set(oov.record_id)==set(data.record_id)
        assert list(oov.set_index('record_id')['split'].reindex(data.record_id))==list(data.split)
        for k,v in [('protocol',protocol),('split_seed',seed),('training_seed',train_seed)]:assert prediction[k].eq(v).all()
        y=prediction.y_true_log10.to_numpy();p=prediction.y_pred_log10.to_numpy();assert np.isfinite(y).all() and np.isfinite(p).all()
        np.testing.assert_allclose(y,test.log10_label_value,atol=1e-12,rtol=0)
        m=calc(y,p)
        for k,v in m.items():assert abs(v-r['test_metrics_log10'][k])<1e-10
        hist=[json.loads(x) for x in (root/'history.jsonl').read_text().splitlines()]
        assert [x['epoch'] for x in hist]==list(range(1,51));assert r['selected_epoch']==min(hist,key=lambda x:x['validation_metrics_log10']['rmse'])['epoch']
        assert r['counts']=={side:int(data.split.eq(side).sum()) for side in ['train','val','test']}
        q=oov.loc[oov.split.eq('test')];oov_diag={}
        for prefix in ['fingerprint','sequence']:
            has=q[prefix+'_oov'].gt(0)
            oov_diag[prefix]={'record_rate':float(has.mean()),'token_rate':float(q[prefix+'_oov'].sum()/q[prefix+'_tokens'].sum())}
            merged=prediction.merge(q[['record_id',prefix+'_oov']],on='record_id',validate='one_to_one')
            for flag in [False,True]:
                z=merged.loc[merged[prefix+'_oov'].gt(0).eq(flag)]
                oov_diag[prefix][f'any_oov_{flag}']={'n':len(z),'rmse':float(np.sqrt(np.mean((z.y_pred_log10-z.y_true_log10)**2))) if len(z) else None}
        train_mean=float(train.log10_label_value.mean());baseline=np.repeat(train_mean,len(y));bm=calc(y,baseline) if np.std(baseline)>0 else {'rmse':float(np.sqrt(np.mean((y-train_mean)**2))),'r2':float(1-np.sum((y-train_mean)**2)/np.sum((y-y.mean())**2))}
        # Constant predictions have undefined PCC; only report RMSE/R2 for this baseline.
        row={'run_name':name,'protocol':protocol,'split_seed':seed,'training_seed':train_seed,'role':'core' if name in core_names else 'supplementary',**m,
             'selected_epoch':r['selected_epoch'],'best_validation_rmse':r['best_validation_rmse_log10'],'last_validation_rmse':hist[-1]['validation_metrics_log10']['rmse'],
             'first_train_online_rmse':math.sqrt(hist[0]['train_mse_log2'])*math.log10(2),'last_train_online_rmse':math.sqrt(hist[-1]['train_mse_log2'])*math.log10(2),
             'train_mean_baseline_rmse':bm['rmse'],'train_mean_baseline_r2':bm['r2'],
             'test_label_mean':float(y.mean()),'test_label_sd':float(y.std()),'train_label_mean':train_mean,
             'prediction_mean':float(p.mean()),'prediction_sd':float(p.std()),'mean_error':float((p-y).mean()),
             'label_wasserstein_train_test':float(wasserstein_distance(train.log10_label_value,y)),
             'test_exact_sequence_seen_rate':float(test.normalized_sequence.isin(set(train.normalized_sequence)).mean()),
             'test_exact_substrate_seen_rate':float(test.canonical_smiles.isin(set(train.canonical_smiles)).mean()),'oov':oov_diag,'counts':r['counts'],
             'adapter_sha256':r['adapter_sha256'],'config':r['config'],'source_sha256':r['source_sha256']}
        rows.append(row)
        if name in core_names:
            curves[name]=hist;core_predictions[name]=prediction
            selected_sets[(protocol,seed)]={side:set(data.loc[data.split.eq(side),'record_id']) for side in ['train','val','test']}
    assert len({r['adapter_sha256'] for r in rows})==1 and len({r['source_sha256'] for r in rows})==1
    assert len({json.dumps(r['config'],sort_keys=True) for r in rows})==1
    core=[r for r in rows if r['role']=='core'];supp=[r for r in rows if r['role']=='supplementary']
    aggregate={p:summarize(sorted([r for r in core if r['protocol']==p],key=lambda x:x['split_seed'])) for p in ORDER}
    supplements={}
    for p in ORDER:
        records=[r for r in rows if r['protocol']==p and r['split_seed']==11]
        if len(records)>1:supplements[p]={'scope':'fixed split seed 11; training seeds 101/202/303; not pooled into core',**summarize(sorted(records,key=lambda x:x['training_seed']))}
    lookup={(r['protocol'],r['split_seed']):r for r in core};comparisons=[]
    for seed in plan['split_seeds']:
        a=lookup['matched_random',seed];b=lookup['multi_constraint',seed];da=frames['matched_random',seed];db=frames['multi_constraint',seed]
        for side in ['train','val','test']:
            bins=lambda d:np.floor(d.loc[d.split.eq(side),'log10_label_value']/.5).astype(int).value_counts().sort_index()
            aa,bb=bins(da).align(bins(db),fill_value=0);assert aa.equals(bb)
        inter=core_predictions[a['run_name']].merge(core_predictions[b['run_name']],on='record_id',suffixes=('_matched','_multi'),validate='one_to_one')
        np.testing.assert_allclose(inter.y_true_log10_matched,inter.y_true_log10_multi,rtol=0,atol=1e-12)
        comparisons.append({'split_seed':seed,'matched_rmse':a['rmse'],'multi_rmse':b['rmse'],'rmse_difference':b['rmse']-a['rmse'],
                            'rmse_increase_percent':100*(b['rmse']/a['rmse']-1),'label_bin_counts_match_all_sides':True,'test_intersection_n':len(inter),
                            'shared_mae_matched':float(abs(inter.y_pred_log10_matched-inter.y_true_log10_matched).mean()) if len(inter) else None,
                            'shared_mae_multi':float(abs(inter.y_pred_log10_multi-inter.y_true_log10_multi).mean()) if len(inter) else None})
    overlap=[]
    for p in ORDER:
        for a,b in [(11,22),(11,33),(22,33)]:
            sa=selected_sets[p,a];sb=selected_sets[p,b]
            overlap.append({'protocol':p,'seed_a':a,'seed_b':b,'train_identical':sa['train']==sb['train'],'test_intersection_n':len(sa['test']&sb['test'])})
    payload={'snapshot_at_beijing':snapshot['checked_at_beijing'],'matrix_status':snapshot['matrix_status']['status'],
             'scope':'12 complete core runs: 4 protocols x 3 split seeds x training seed 101; 6 supplementary runs separate',
             'core_aggregate_mean_sample_sd':aggregate,'per_run':sorted(rows,key=lambda r:(ORDER.index(r['protocol']),r['split_seed'],r['training_seed'])),
             'supplementary_training_variation':supplements,'multi_vs_matched_by_split':comparisons,'split_overlap':overlap,'input_sha256':hashes,
             'limitations':['Only 3 split seeds; no significance tests or population CI.','Single core training seed; supplementary repeats cover only 3 protocols on split 11.',
                            'Multi-constraint train set is the same giant component across splits; test sets overlap.','Different protocol test sets; split-matched contrast is not record-level paired effect.',
                            'Analysis does not alter parameters, checkpoint selection, splits or records.','Plan reduced after initial results were visible; budget decision, not pre-registration.']}
    (out/'analysis.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    os.environ.setdefault('MPLCONFIGDIR',str(out/'mpl_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    colors=['#246a9a','#dd8540','#44876b','#a04854'];x=np.arange(4)
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=200,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,3.7))
    for ax,metric,title in zip(axes,['rmse','r2','pcc'],['RMSE (log10 kcat)','R²','PCC']):
        ax.errorbar(x,[aggregate[p][metric]['mean'] for p in ORDER],yerr=[aggregate[p][metric]['sd'] for p in ORDER],fmt='none',ecolor='gray',capsize=4)
        for i,p in enumerate(ORDER):
            values=aggregate[p][metric]['values'];ax.scatter([i-.11,i,i+.11],values,s=28,c=colors[i]);ax.scatter(i,aggregate[p][metric]['mean'],marker='_',s=200,c='black')
        ax.set(xticks=x,xticklabels=[l.replace(' ','\n').replace('-','-\n') for l in LABELS],ylabel=title);ax.spines[['top','right']].set_visible(False)
    save(fig,'core_performance')
    fig,axes=plt.subplots(1,4,figsize=(14,3.8))
    for ax,p,title in zip(axes,ORDER,LABELS):
        for seed in [11,22,33]:
            name=f'{p}_{seed}_101';h=curves[name];line=ax.plot([v['epoch'] for v in h],[v['validation_metrics_log10']['rmse'] for v in h],label=f'Split {seed}')[0]
            r=lookup[p,seed];ax.scatter(r['selected_epoch'],r['best_validation_rmse'],s=25,color=line.get_color())
        ax.set(title=title,xlabel='Epoch',ylabel='Validation RMSE (log10 kcat)');ax.legend(fontsize=7)
    save(fig,'validation_curves')
    fig,axes=plt.subplots(1,3,figsize=(11,3.7))
    for i,p in enumerate(ORDER):
        rr=[lookup[p,seed] for seed in [11,22,33]]
        for ax,values in [(axes[0],[v['oov']['fingerprint']['record_rate']*100 for v in rr]),(axes[1],[v['prediction_sd']/v['test_label_sd'] for v in rr]),(axes[2],[v['selected_epoch'] for v in rr])]:
            ax.scatter([i-.1,i,i+.1],values,c=colors[i],s=30)
    for ax,title in zip(axes,['Test records with fingerprint OOV (%)','Prediction SD / label SD','Validation-selected epoch']):ax.set(xticks=x,xticklabels=[l.replace(' ','\n').replace('-','-\n') for l in LABELS],ylabel=title)
    save(fig,'coverage_and_selection')
    # Same protein and substrate entities may repeat across protocol test sets.
    fig,axes=plt.subplots(1,3,figsize=(11,3.5))
    for ax,seed in zip(axes,[11,22,33]):
        name=f'random_{seed}_101';pred=core_predictions[name];ax.scatter(pred.y_true_log10,pred.y_pred_log10,s=6,alpha=.25,rasterized=True)
        ax.plot([-7,7],[-7,7],color='gray',lw=1);ax.set(xlim=(-7,7),ylim=(-7,7),title=f'Random split {seed}',xlabel='Observed log10 kcat',ylabel='Predicted log10 kcat')
    save(fig,'random_split_predictions')
    manifest={'script_sha256':sha(__file__),'created_at_beijing':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),'artifacts':{f.name:sha(f) for f in out.iterdir() if f.is_file()}}
    (out/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'core':aggregate,'supplementary':supplements,'multi_vs_matched':comparisons},indent=2))


if __name__=='__main__':main()
