"""Execute a frozen reliability package with the existing Argus runtime.

The CLI exposes only the model-free baseline. Model conditions require explicit
client injection by an authorized caller; this module never loads credentials.
No reference labels are read and no semantic accuracy is inferred from completion.
"""
from __future__ import annotations
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

from argus.core.comparison import ComparisonLimits
from argus.core.orchestrator import ArgusPipeline
from argus.core.provenance import collect_run_manifest


def _digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _save(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


async def execute_prepared_protocol(prepared_dir, output_dir, *, project_root, arms=('deterministic',), client_factory=None):
    """Every model attempt uses the same pipeline/tools/options as its condition.

    client_factory(public_task, condition, repeat_index) supplies a fresh client.
    Supplying it does not authorize the assistant to initiate paid calls.
    """
    root=Path(project_root).resolve(strict=True); prepared=Path(prepared_dir).resolve(strict=True)
    manifest=json.loads((prepared/'manifest.json').read_text())
    tasks=json.loads((prepared/'public_tasks.json').read_text())['tasks']
    if len(set(arms))!=len(arms) or not arms or not set(arms).issubset(manifest['condition_matrix']):
        raise ValueError('Select distinct arms from the frozen condition matrix')
    if set(arms)-{'deterministic'} and client_factory is None:
        raise PermissionError('Model conditions require an explicitly supplied authorized client factory')
    for inventory in manifest['input_inventory']:
        for item in inventory['files']:
            path=(root/item['path']).resolve(strict=True)
            if not path.is_relative_to(root) or _digest(path)!=item['sha256']:
                raise ValueError('Prepared public input hash/path changed')
    # The prepared public task definitions (question/policy) are artifacts too.
    config_snapshot=json.loads((prepared/'config_snapshot.json').read_text())
    expected=[item['public_task'] for item in config_snapshot['tasks']]
    if tasks!=expected:
        raise ValueError('Prepared policy/question definitions disagree with the frozen spec')
    out=Path(output_dir).resolve();out.mkdir(parents=True,exist_ok=False)
    trials=[];tasks_by_id={item['task_id']:item for item in tasks}
    jobs=[(item['task_id'],arm,condition,repeat)
          for item in tasks for arm in arms for condition in manifest['condition_matrix'][arm]
          for repeat in range(manifest['planned_counts']['repeats'])]
    random.Random(manifest['random_seed']).shuffle(jobs)
    run_plan={'protocol_sha256':_digest(prepared/'manifest.json'),
        'public_tasks_sha256':_digest(prepared/'public_tasks.json'),'config_sha256':_digest(prepared/'config_snapshot.json'),
        'selected_arms':list(arms),'planned_attempts_this_run':len(jobs),
        'remaining_model_conditions_not_authorized_by_this_run':client_factory is None,
        'reference_labels_loaded':False,'execution_scope':'exposed diagnostic tasks' if manifest['evaluation_mode']=='diagnostic' else 'declared unexposed; not independently certified'}
    _save(out/'run_plan.json',run_plan)
    for index,(task_id,arm,condition,repeat) in enumerate(jobs):
        task=tasks_by_id[task_id];config={'audit_policy':deepcopy(task['policy']),
            'audit':{'enable_sequence_clustering':False,'random_seed':manifest['random_seed']},
            'comparison_options':{key:condition[key] for key in ['verification_enabled','feedback_enabled']}}
        dataset=(root/task['dataset_path']).resolve(strict=True)
        artifacts={name:str((root/path).resolve(strict=True)) for name,path in task['artifacts'].items()}
        if arm=='deterministic':
            pipeline=ArgusPipeline(config=config,enable_llm=False)
            report=await pipeline.run(str(dataset),benchmark_name=task_id)
            result=report.model_dump(mode='json');verdict=report.audit_verdict
            completed=report.execution_status=='completed'
        else:
            client=client_factory(deepcopy(task),deepcopy(condition),repeat)
            pipeline=ArgusPipeline(config=config,llm_client=client)
            result=await pipeline.run_comparison(str(dataset),task['question'],arm,artifacts,
                ComparisonLimits(**manifest['limits_per_llm_attempt']))
            verdict=(result.get('final') or {}).get('verdict');completed=result['status']=='completed'
        row={'task_id':task_id,'arm':arm,'condition':condition['condition_id'],'repeat':repeat,
            'completed':completed,'verdict':verdict,'reference_agreement':None,
            'reference_status':'not_loaded_not_scored','scientific_semantic_success':None,
            'result_file':f'trial_{index:04d}.json'}
        trials.append(row);_save(out/row['result_file'],{'trial':row,'result':result})
    summary={'execution_status':'completed_selected_conditions','run_plan':run_plan,'trials':trials,
        'attempts_executed':len(trials),'completed':sum(r['completed'] for r in trials),
        'reference_accuracy':None,'independent_semantic_accuracy':None,
        'paid_api_calls':0 if client_factory is None else None,
        'client_scope':'model_free' if client_factory is None else 'explicit_injection_check_each_run_manifest',
        'limitations':['Completion and scoped verdicts are not external reference agreement.',
            'Previously exposed tasks remain diagnostic; repeated runs are not independent benchmark sources.',
            'Operational verification can solve a formal key policy; this does not establish free-text protocol interpretation or multi-agent necessity.']}
    _save(out/'summary.json',summary)
    return summary
