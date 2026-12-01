"""Read-only historical-input verification; writes only into the requested validation folder."""
from pathlib import Path
import sys,json,hashlib,platform,argparse
import numpy as np,pandas as pd,sklearn
from sklearn.metrics import mean_squared_error,r2_score
ap=argparse.ArgumentParser();ap.add_argument('--project',required=True);ap.add_argument('--input',required=True);ap.add_argument('--expected',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
root=Path(a.project);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(root))
from argus_experiments.downstream import DownstreamConfig,build_evaluation_splits,HashedRidgeRegressor,leakage_summary
from argus_experiments.oracle import build_gold_leakage
from argus_experiments.downstream import DLKCAT_LEAKAGE_TYPES
D=pd.read_csv(a.input,low_memory=False); D=D[D.log10_label_value.notna()].reset_index(drop=True)
C=DownstreamConfig(dataset_path=a.input,output_dir=str(out),random_seed=42,include_val_in_train=True,max_train_matches_per_test_type=3)
splits=build_evaluation_splits(D,C); expected=pd.read_csv(a.expected).set_index('split'); metrics=[]
for name,membership in splits.items():
 print('verifying',name,flush=True)
 D[['record_id','original_index','processed_index']].assign(reconstructed_split=membership).to_csv(out/(name+'_membership.csv'),index=False)
 train=D.loc[membership=='train'].reset_index(drop=True);test=D.loc[membership=='test'].reset_index(drop=True)
 model=HashedRidgeRegressor().fit(train,train.log10_label_value);pred=model.predict(test)
 test[['record_id','original_index','processed_index','log10_label_value']].assign(prediction_log10_kcat=pred).to_csv(out/(name+'_predictions.csv'),index=False)
 audited=D.assign(evaluation_split=membership)
 gold=build_gold_leakage(audited,split_col='evaluation_split',max_train_matches_per_test_type=3,leakage_types=DLKCAT_LEAKAGE_TYPES)
 with (out/(name+'_findings.jsonl')).open('w') as f:
  for g in gold:
   obj=g.to_dict() if hasattr(g,'to_dict') else vars(g)
   f.write(json.dumps(obj,ensure_ascii=False,default=str)+'\n')
 affected=len({x.test_record_id for x in gold})
 rmse=float(np.sqrt(mean_squared_error(test.log10_label_value,pred)));r2=float(r2_score(test.log10_label_value,pred))
 row=dict(split=name,n_train=len(train),n_test=len(test),residual_findings=len(gold),affected_test_fraction=affected/len(test),rmse=rmse,r2=r2,nrmse=rmse/float(test.log10_label_value.std(ddof=0)))
 row['paper_metric_3dp_match']=round(rmse,3)==round(expected.loc[name,'hashed_ridge_rmse'],3) and round(r2,3)==round(expected.loc[name,'hashed_ridge_r2'],3)
 row['paper_counts_match']=len(gold)==int(expected.loc[name,'residual_findings']) and round(affected/len(test),6)==float(expected.loc[name,'affected_test_fraction'])
 row['paper_metric_3dp_match']=bool(row['paper_metric_3dp_match']); row['paper_counts_match']=bool(row['paper_counts_match']); metrics.append(row);print(json.dumps(row),flush=True)
pd.DataFrame(metrics).to_csv(out/'validation_metrics.csv',index=False)
input_sha=hashlib.sha256(Path(a.input).read_bytes()).hexdigest()
report={'status':'reconstructed_from_archived_inputs','original_historical_outputs':False,'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},'input_sha256':input_sha,'metrics':metrics,'all_displayed_metrics_match':all(x['paper_metric_3dp_match'] for x in metrics),'all_counts_match':all(x['paper_counts_match'] for x in metrics),'notes':['Generated on 2026-11-20 from historical normalized input and current located source. Not recovered original run files.','No original data, scripts, or manuscript were modified.','Source code hashes are recorded to make regeneration explicit.'],'code_sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [root/'argus_experiments/downstream.py',root/'argus_experiments/repair.py',root/'argus_experiments/oracle.py']}}
(out/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
