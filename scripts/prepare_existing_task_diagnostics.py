#!/usr/bin/env python3
"""Prepare exposed exact-key diagnostic tasks from public membership evidence only.

No private labels are read and no model or scientific trial is executed. These
are previously exposed tasks and may never be reported as a new blind test.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from argus.models.policy import AuditPolicy
from argus_experiments.reliability_protocol import prepare_reliability_experiments


def derive_boundary(frame,inventory):
    """Use only the public inventory's explicit record-membership mapping."""
    membership=inventory['membership']
    if 'audit_side_by_release_file' in membership:
        if 'release_file' not in frame:raise ValueError('Missing original file identity')
        sides=frame['release_file'].map(membership['audit_side_by_release_file'])
    elif 'audit_side_by_fold' in membership:
        if 'fold' not in frame:raise ValueError('Missing released fold identity')
        sides=frame['fold'].map(membership['audit_side_by_fold'])
    else:
        raise ValueError('No explicit public membership map; no boundary will be invented')
    if sides.isna().any() or not set(sides).issubset({'train','test'}) or set(sides)!={'train','test'}:
        raise ValueError('Public mapping does not resolve every row into both sides')
    return sides


def prepare(root,cohort,output,repeats=3):
    root=Path(root).resolve();cohort=Path(cohort).resolve();output=Path(output).resolve()
    if not cohort.is_relative_to(root) or not output.is_relative_to(root):
        raise ValueError('Inputs and outputs must be within this project')
    if output.exists():raise FileExistsError('Choose a new diagnostic output directory')
    public=cohort/'public'
    tasks=[json.loads(line) for line in (public/'tasks.jsonl').read_text().splitlines() if line.strip()]
    selections=[]
    for task in tasks:
        question=(public/task['question_path']).read_text()
        if question.startswith('Check exact amino-acid sequence exclusivity'):
            columns=['Sequence'];kind='exact_sequence'
        elif question.startswith('Audit exact enzyme-sequence/reactant-or-substrate SMILES pair reuse'):
            columns=['sequence','substrate_smiles'];kind='exact_pair'
        else:continue
        selections.append((task,question,columns,kind))
    if not selections:raise ValueError('No supported public exact-key tasks; nothing will be invented')
    output.mkdir(parents=True,exist_ok=False)
    spec={'version':'argus_reliability_v1','tasks':[],
          'development_source_families':['dlkcat','unikp'],
          'previously_exposed_source_families':sorted({task['benchmark'] for task,*_ in selections}),
          'repeats':repeats,'random_seed':42,
          'planned_model':{'provider':'deepseek','model':'deepseek-v4-pro','prompt_version':'argus_explicit_policy_v1_planned_not_executed'}}
    transformations=[]
    for task,question,columns,kind in selections:
        if Path(task['id']).name!=task['id'] or task['id'] in {'.','..'}:
            raise ValueError('Task ID cannot escape its diagnostic directory')
        source=(public/task['dataset_path']).resolve(strict=True)
        if not source.is_relative_to(public):raise ValueError('Dataset escaped the public task root')
        frame=pd.read_csv(source,dtype=str,keep_default_na=False)
        if not set(columns).issubset(frame):raise ValueError('Declared exact-key columns absent')
        inventory_path=(public/task['artifacts']['release_inventory']).resolve(strict=True)
        if not inventory_path.is_relative_to(public):raise ValueError('Inventory escaped public task root')
        inventory=json.loads(inventory_path.read_text())
        sides=derive_boundary(frame,inventory)
        column='argus_audit_split'
        if column in frame:raise ValueError('Reserved derived column already exists')
        derived=frame.copy();derived.insert(0,column,sides)
        destination=output/task['id'];destination.mkdir()
        data=destination/'records.csv'
        with data.open('x',encoding='utf-8',newline='') as stream:derived.to_csv(stream,index=False)
        saved=pd.read_csv(data,dtype=str,keep_default_na=False)
        if not saved.drop(columns=column).equals(frame):raise AssertionError('Original values or order changed')
        policy=AuditPolicy(policy_id=task['id']+'_'+kind,generalization_target=question.splitlines()[0],
            policy_source='formalized existing public exact-key task; diagnostic only, not independent semantic annotation',
            source_locations=[str(inventory_path.relative_to(root)),str((public/task['question_path']).relative_to(root))],
            criterion='exact_key_exclusivity',columns=columns,split_column=column,ignored_split_values=[])
        artifacts={}
        for name,path in task['artifacts'].items():
            resolved=(public/path).resolve(strict=True)
            if not resolved.is_relative_to(public):raise ValueError('Artifact escaped public task root')
            artifacts[name]=str(resolved.relative_to(root))
        artifacts['original_records']=str(source.relative_to(root))
        spec['tasks'].append({'public_task':{'task_id':task['id'],'question':question,
            'dataset_path':str(data.relative_to(root)),'artifacts':artifacts,'policy':policy.model_dump(mode='json')},
            'provenance':{'source_family':task['benchmark'],'cohort_name':'real_tasks_v2_exposed_policy_diagnostics',
                'exposed_to_model':True,'used_for_development':True,'not_used_for_development':False,
                'declared_by':'project engineering preparation',
                'provenance_record':str(inventory_path.relative_to(root))},
            'reference':{'status':'unavailable','documentation':'Independent semantic scoring is not completed; no private references read by this preparation.'}})
        transformations.append({'task_id':task['id'],'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'derived_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),
            'rows':len(frame),'preserved_original_values_and_order':True,'derived_column':column,
            'membership_basis':inventory['membership']['basis'],'mapping_source':str(inventory_path.relative_to(root)),
            'source_partition':'exposed; diagnostic only'})
    with (output/'task_spec.json').open('x') as stream:json.dump(spec,stream,ensure_ascii=False,indent=2)
    with (output/'transformations.json').open('x') as stream:json.dump(transformations,stream,ensure_ascii=False,indent=2)
    manifest=prepare_reliability_experiments(spec,project_root=root,output_dir=output/'protocol',evaluation_mode='diagnostic')
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--cohort',type=Path,default=Path('outputs/agent_comparison/real_tasks_v2'))
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args()
    cohort=args.cohort if args.cohort.is_absolute() else args.project_root/args.cohort
    output=args.output_dir if args.output_dir.is_absolute() else args.project_root/args.output_dir
    result=prepare(args.project_root,cohort,output,args.repeats)
    print(json.dumps({'status':result['execution_status'],'planned':result['planned_counts'],'api_calls_executed':0},indent=2))

if __name__=='__main__':main()
