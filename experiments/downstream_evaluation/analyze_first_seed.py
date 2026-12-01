"""Descriptive diagnostics of four completed fixed-seed DLKcat runs; no fitting."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

PROTOCOLS=['random','sequence_disjoint','matched_random','multi_constraint']


def metrics(y,p):
    e=p-y
    return {'rmse':float(np.sqrt(np.mean(e**2))),'mae':float(np.mean(abs(e))),
            'r2':float(1-np.sum(e**2)/np.sum((y-y.mean())**2)),
            'pcc':float(np.corrcoef(y,p)[0,1])}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw-dir',required=True);ap.add_argument('--prepared-dir',required=True);ap.add_argument('--output-dir',required=True)
    args=ap.parse_args();raw=Path(args.raw_dir);prepared=Path(args.prepared_dir);out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=False)
    summary={};frames={};histories={};input_hashes={}
    for protocol in PROTOCOLS:
        root=raw/f'{protocol}_11_101';result=json.loads((root/'result.json').read_text());split=prepared/'splits'/f'{protocol}_11.csv'
        digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        assert digest(split)==result['split_sha256']
        for f in root.iterdir():
            if f.is_file():input_hashes[str(f.resolve())]=digest(f)
        input_hashes[str(split.resolve())]=digest(split)
        data=pd.read_csv(split,keep_default_na=False,low_memory=False)
        pred=pd.read_csv(root/'test_predictions.csv',keep_default_na=False)
        oov=pd.read_csv(root/'oov_by_record.csv',keep_default_na=False)
        history=[json.loads(x) for x in (root/'history.jsonl').read_text().splitlines()]
        test=data.loc[data.split.eq('test')];train=data.loc[data.split.eq('train')]
        assert result['status']=='completed' and result['scope']=='full_records_training_run'
        assert result['split_seed']==11 and result['training_seed']==101 and result['protocol']==protocol
        assert len(history)==50 and result['selected_epoch']==min(history,key=lambda x:x['validation_metrics_log10']['rmse'])['epoch']
        assert pred.record_id.is_unique and oov.record_id.is_unique
        assert list(pred.record_id)==list(test.record_id)
        np.testing.assert_allclose(pred.y_true_log10,test.log10_label_value,atol=1e-12,rtol=0)
        for k,v in [('protocol',protocol),('split_seed',11),('training_seed',101)]:assert pred[k].eq(v).all()
        assert np.isfinite(pred[['y_true_log10','y_pred_log10']]).all().all()
        joined=pred.merge(test[['record_id','normalized_sequence','canonical_smiles','substrate_name','sequence_length','ec_family']],on='record_id',validate='one_to_one').merge(oov.drop(columns='split'),on='record_id',validate='one_to_one')
        joined['error']=joined.y_pred_log10-joined.y_true_log10;joined['absolute_error']=abs(joined.error)
        y=joined.y_true_log10.to_numpy();p=joined.y_pred_log10.to_numpy();computed=metrics(y,p)
        for k,v in computed.items():assert abs(v-result['test_metrics_log10'][k])<1e-10
        label_stats={}
        oov_stats={}
        for side in ['train','val','test']:
            z=data.loc[data.split.eq(side),'log10_label_value'].to_numpy();part=oov.loc[oov.split.eq(side)]
            label_stats[side]={'n':len(z),'mean':float(z.mean()),'sd_population':float(z.std()),'median':float(np.median(z)),'q25':float(np.quantile(z,.25)),'q75':float(np.quantile(z,.75))}
            oov_stats[side]={}
            for prefix in ['fingerprint','sequence']:
                n=int(part[prefix+'_oov'].sum());total=int(part[prefix+'_tokens'].sum())
                oov_stats[side][prefix]={'oov_tokens':n,'total_tokens':total,'token_oov_rate':n/total,'record_oov_rate':float(part[prefix+'_oov'].gt(0).mean())}
        seen={}
        for field in ['normalized_sequence','canonical_smiles']:
            mask=joined[field].isin(set(train[field]));joined[field+'_seen_train']=mask
            seen[field]={'test_seen_rate':float(mask.mean()),'seen_n':int(mask.sum())}
        strata={}
        for prefix in ['fingerprint','sequence']:
            for flag in [False,True]:
                mask=joined[prefix+'_oov'].gt(0).eq(flag);z=joined.loc[mask]
                strata[f'{prefix}_any_oov_{flag}']={'n':len(z),'rmse':float(np.sqrt(np.mean(z.error**2))) if len(z) else None,'mae':float(z.absolute_error.mean()) if len(z) else None}
        train_mean=float(train.log10_label_value.mean())
        trainmean_rmse=float(np.sqrt(np.mean((y-train_mean)**2)))
        residual={
            'mean_error_prediction_minus_truth':float((p-y).mean()),'prediction_mean':float(p.mean()),'prediction_sd_population':float(p.std()),
            'truth_mean':float(y.mean()),'truth_sd_population':float(y.std()),
            'mse':float(np.mean((p-y)**2)),'squared_bias':float((p.mean()-y.mean())**2),
            'centered_error_variance':float(np.var(p-y)),
            'train_mean_baseline_rmse':trainmean_rmse,'train_mean_baseline_r2':float(1-np.sum((y-train_mean)**2)/np.sum((y-y.mean())**2)),
            'test_mean_oracle_rmse_r2_reference_only':float(y.std())}
        summary[protocol]={'metrics':computed,'counts':result['counts'],'selected_epoch':result['selected_epoch'],
                           'best_validation_rmse':result['best_validation_rmse_log10'],'first_validation_rmse':history[0]['validation_metrics_log10']['rmse'],
                           'last_validation_rmse':history[-1]['validation_metrics_log10']['rmse'],'labels':label_stats,'oov':oov_stats,'exact_seen_train':seen,'oov_strata_descriptive':strata,
                           'residual':residual,'label_wasserstein_train_test':float(wasserstein_distance(train.log10_label_value,y))}
        frames[protocol]=(data,joined);histories[protocol]=history
        records=joined.nlargest(20,'absolute_error').replace({np.nan:None}).to_dict('records')
        (out/f'{protocol}_largest_errors.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
    a=frames['matched_random'][0];b=frames['multi_constraint'][0]
    matched_bins={}
    for side in ['train','val','test']:
        bins=lambda d:pd.Series(np.floor(d.loc[d.split.eq(side),'log10_label_value']/.5).astype(int)).value_counts().sort_index()
        aa,bb=bins(a).align(bins(b),fill_value=0);matched_bins[side]=bool(aa.equals(bb));assert matched_bins[side]
    intersection=frames['matched_random'][1][['record_id','y_true_log10','y_pred_log10']].merge(frames['multi_constraint'][1][['record_id','y_true_log10','y_pred_log10']],on='record_id',suffixes=('_matched','_multi'),validate='one_to_one')
    comparison={'label_bin_counts_match':matched_bins,'test_record_intersection_n':len(intersection),'test_sets_identical':set(frames['matched_random'][1].record_id)==set(frames['multi_constraint'][1].record_id),
                'scope':'descriptive single split/training seed; differing test sets; no causal or significance claim'}
    if len(intersection):
        np.testing.assert_allclose(intersection.y_true_log10_matched,intersection.y_true_log10_multi,rtol=0,atol=1e-12)
        comparison['shared_records_mae_matched']=float(abs(intersection.y_pred_log10_matched-intersection.y_true_log10_matched).mean())
        comparison['shared_records_mae_multi']=float(abs(intersection.y_pred_log10_multi-intersection.y_true_log10_multi).mean())
    payload={'split_seed':11,'training_seed':101,'evaluation':'log10 kcat in s^-1','protocols':summary,'matched_vs_multi':comparison,'input_sha256':input_hashes,
             'restriction':'Analysis only; no fitting, checkpoint reselection, hyperparameter change or test-driven tuning.'}
    (out/'diagnostics.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    os.environ.setdefault('MPLCONFIGDIR',str(out/'mpl_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    names={'random':'Random','sequence_disjoint':'Sequence-disjoint','matched_random':'Matched Random','multi_constraint':'Multi-constraint'}
    fig,axes=plt.subplots(2,4,figsize=(14,6.5))
    for i,protocol in enumerate(PROTOCOLS):
        j=frames[protocol][1];ax=axes[0,i];ax.scatter(j.y_true_log10,j.y_pred_log10,s=6,alpha=.25,rasterized=True)
        lo=min(j.y_true_log10.min(),j.y_pred_log10.min());hi=max(j.y_true_log10.max(),j.y_pred_log10.max());ax.plot([lo,hi],[lo,hi],color='gray',lw=1)
        ax.set(title=names[protocol],xlabel='Observed log10 kcat',ylabel='Predicted log10 kcat',xlim=(lo,hi),ylim=(lo,hi))
        h=histories[protocol];ax=axes[1,i];ax.plot([x['epoch'] for x in h],[math.sqrt(x['train_mse_log2'])*math.log10(2) for x in h],label='Train online RMSE')
        ax.plot([x['epoch'] for x in h],[x['validation_metrics_log10']['rmse'] for x in h],label='Validation RMSE');ax.axvline(summary[protocol]['selected_epoch'],ls=':',color='gray')
        ax.set(xlabel='Epoch',ylabel='RMSE (log10 kcat)');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'predictions_and_learning.png',dpi=180);fig.savefig(out/'predictions_and_learning.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for protocol in PROTOCOLS:
        d,j=frames[protocol];axes[0].hist(d.loc[d.split.eq('test'),'log10_label_value'],bins=np.arange(-7,7.5,.5),histtype='step',density=True,label=names[protocol])
    axes[0].set(xlabel='Test log10 kcat',ylabel='Density');axes[0].legend(fontsize=7)
    x=np.arange(4);axes[1].bar(x-.18,[summary[p]['oov']['test']['fingerprint']['record_oov_rate']*100 for p in PROTOCOLS],width=.36,label='Fingerprint')
    axes[1].bar(x+.18,[summary[p]['oov']['test']['sequence']['record_oov_rate']*100 for p in PROTOCOLS],width=.36,label='Sequence n-gram')
    axes[1].set(xticks=x,xticklabels=[names[p].replace('-','-\n').replace(' ','\n') for p in PROTOCOLS],ylabel='Test records with any OOV (%)');axes[1].legend(fontsize=7)
    axes[2].bar(x-.18,[summary[p]['exact_seen_train']['normalized_sequence']['test_seen_rate']*100 for p in PROTOCOLS],width=.36,label='Exact sequence')
    axes[2].bar(x+.18,[summary[p]['exact_seen_train']['canonical_smiles']['test_seen_rate']*100 for p in PROTOCOLS],width=.36,label='Exact substrate')
    axes[2].set(xticks=x,xticklabels=[names[p].replace('-','-\n').replace(' ','\n') for p in PROTOCOLS],ylabel='Test records seen in train (%)');axes[2].legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'distribution_and_coverage.png',dpi=180);fig.savefig(out/'distribution_and_coverage.pdf');plt.close(fig)
    print(json.dumps({'output':str(out.resolve()),'protocols':{k:{'rmse':v['metrics']['rmse'],'residual':v['residual'],'test_oov':v['oov']['test'],'exact_seen_train':v['exact_seen_train'],'selected_epoch':v['selected_epoch']} for k,v in summary.items()},'comparison':comparison},indent=2))


if __name__=='__main__':main()
