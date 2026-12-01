"""Reconstruct UniKP replay membership from frozen records and verify archived counts/rates.

Outputs are reconstruction artifacts, never recovered historical split files.
No source data or source code is modified.
"""
from pathlib import Path
import argparse,hashlib,importlib.util,json,platform,sys
import numpy as np
import pandas as pd

def sha(p):
 return hashlib.sha256(Path(p).read_bytes()).hexdigest()

ap=argparse.ArgumentParser()
ap.add_argument('--project',required=True)
ap.add_argument('--canonical-dir',required=True)
ap.add_argument('--expected-replays',required=True)
ap.add_argument('--expected-summary',required=True)
ap.add_argument('--output',required=True)
a=ap.parse_args()
P=Path(a.project);C=Path(a.canonical_dir);O=Path(a.output);O.mkdir(parents=True,exist_ok=True)
code=P/'scripts/run_unikp_audit.py';name='unikp_replay_validation_source'
sys.path.insert(0,str(P))
module_spec=importlib.util.spec_from_file_location(name,code)
u=importlib.util.module_from_spec(module_spec);sys.modules[name]=u;module_spec.loader.exec_module(u)
expected=pd.read_csv(a.expected_replays).set_index(['task','replay_index'])
summary_expected=pd.read_csv(a.expected_summary)
base_seed=2026
all_members=[];metrics=[];checks=[];inputs=[];manifests=[]
for task,spec in u.TASK_SPECS.items():
 path=C/f'unikp_{task}_canonical.csv';df=pd.read_csv(path,low_memory=False)
 assert df.record_id.is_unique,task
 inputs.append({'task':task,'input_file':path.name,'sha256':sha(path),'rows':len(df)})
 seed=base_seed+u.task_offset(task)
 if spec.replay_kind=='kfold':vectors=u.kfold_splits(len(df),spec.replay_count,seed)
 else:vectors=[u.holdout_split(len(df),spec.test_fraction,seed+i) for i in range(spec.replay_count)]
 members=[]
 for i,vec in enumerate(vectors):
  row=u.compute_dependency_metrics(df.assign(split=vec),spec,i);metrics.append(row)
  want=expected.loc[(task,i)]
  deltas={}
  for k,val in row.items():
   if isinstance(val,(int,float,np.integer,np.floating)) and k in want:
    delta=float(val)-float(want[k])
    if not np.isclose(float(val),float(want[k]),rtol=0,atol=1e-12):deltas[k]={'reconstructed':float(val),'archived':float(want[k]),'difference':delta}
  check={'task':task,'replay_index':i,'all_numeric_metrics_match':not deltas,'mismatches':deltas}
  checks.append(check)
  m=df[['record_id','original_index']].copy();m.insert(0,'task',task);m['canonical_row_index']=np.arange(len(df));m['replay_index']=i;m['replay_kind']=spec.replay_kind;m['split_seed']=seed if spec.replay_kind=='kfold' else seed+i;m['split']=vec
  members.append(m)
 merged=pd.concat(members,ignore_index=True);merged.to_csv(O/f'unikp_{task}_replay_membership.csv',index=False);all_members.append(merged)
 manifests.append({'task':task,'membership_file':f'unikp_{task}_replay_membership.csv','replay_count':spec.replay_count,'records_per_replay':len(df),'membership_rows':len(merged),'input_sha256':sha(path),'split_origin':'replayed','artifact_origin':'reconstructed_from_archived_inputs'})
 print(task, 'replays',len(vectors),'all numeric metrics match',all(c['all_numeric_metrics_match'] for c in checks if c['task']==task),flush=True)
actual=pd.DataFrame(metrics)
summary=u.summarize_metrics(actual)
summary_checks=[]
for _,row in summary.iterrows():
 want=summary_expected.loc[summary_expected.task==row.task].iloc[0]
 diffs={}
 for col in summary.columns:
  if col not in want:continue
  v,w=row[col],want[col]
  equal=np.isclose(float(v),float(w),rtol=0,atol=1e-12) if isinstance(v,(int,float,np.integer,np.floating)) else str(v)==str(w)
  if not equal:diffs[col]={'reconstructed':str(v),'archived':str(w)}
 summary_checks.append({'task':row.task,'all_summary_columns_match':not diffs,'mismatches':diffs})
actual.to_csv(O/'reconstructed_dependency_replays.csv',index=False)
summary.to_csv(O/'reconstructed_dependency_summary.csv',index=False)
pd.concat(all_members,ignore_index=True).to_csv(O/'unikp_all_tasks_replay_membership.csv',index=False)
pd.DataFrame(manifests).to_csv(O/'membership_index.csv',index=False)
report={'artifact_origin':'reconstructed_from_archived_inputs','original_historical_output':False,'reconstruction_date':'2026-11-20','base_seed':base_seed,'replays':len(metrics),'total_membership_rows':sum(len(x) for x in all_members),'all_numeric_replay_metrics_match':all(x['all_numeric_metrics_match'] for x in checks),'all_summary_columns_match':all(x['all_summary_columns_match'] for x in summary_checks),'checks':checks,'summary_checks':summary_checks,'inputs':inputs,'code_file':'scripts/run_unikp_audit.py','code_sha256':sha(code),'expected_replays_sha256':sha(a.expected_replays),'expected_summary_sha256':sha(a.expected_summary),'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__},'notes':['25 replay/fold memberships are newly reconstructed from preserved canonical rows using located deterministic task-specific replay code.','All supplied numeric per-replay metrics are compared to archived values; this includes train/test sizes, affected counts, all relation counts, and all rates.','record_id and original_index come directly from the canonical input; canonical_row_index is explicitly the input row order. No cross-source record-ID mapping is inferred.','For kfold tasks the split_seed identifies the one shuffled five-fold partition; replay_index identifies its held-out fold. For holdout tasks split_seed increments with replay_index.']}
(O/'validation_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
if not report['all_numeric_replay_metrics_match'] or not report['all_summary_columns_match']:
 raise SystemExit('Reconstruction mismatch; inspect validation_report.json before publishing memberships as verified.')
print('PASS all 25 replays and all 5 summaries',flush=True)
