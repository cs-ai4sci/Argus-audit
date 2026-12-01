import json
import pytest
from argus_experiments.reliability_protocol import prepare_reliability_experiments,policy_examples
from argus_experiments.reliability_execution import execute_prepared_protocol


def prepare(tmp_path):
    (tmp_path/'data.csv').write_text('sequence,substrate_smiles,split\nAAAA,C,train\nAAAA,O,test\n')
    policy=policy_examples()['exact_key']
    spec={'tasks':[{'public_task':{'task_id':'t','question':'Exact pair isolation','dataset_path':'data.csv','policy':policy},
        'provenance':{'source_family':'fixture','cohort_name':'authored','exposed_to_model':True,'used_for_development':True,
            'not_used_for_development':False,'declared_by':'fixture','provenance_record':'authored fixture'},
        'reference':{'status':'unavailable','documentation':'No semantic gold'}}],
        'development_source_families':[],'previously_exposed_source_families':['fixture'],'repeats':1,
        'planned_model':{'provider':'not_executed','model':'not_executed','prompt_version':'fixture'}}
    prepare_reliability_experiments(spec,project_root=tmp_path,output_dir=tmp_path/'prepared',evaluation_mode='diagnostic')
    return tmp_path/'prepared'


@pytest.mark.asyncio
async def test_model_free_execution_records_scoped_verdict_not_accuracy(tmp_path):
    prepared=prepare(tmp_path)
    report=await execute_prepared_protocol(prepared,tmp_path/'run',project_root=tmp_path)
    assert report['attempts_executed']==report['completed']==1
    assert report['trials'][0]['verdict']=='clean'
    assert report['reference_accuracy'] is None and report['paid_api_calls']==0
    with pytest.raises(FileExistsError):await execute_prepared_protocol(prepared,tmp_path/'run',project_root=tmp_path)


@pytest.mark.asyncio
async def test_model_conditions_need_explicit_injection_and_input_hashes_are_enforced(tmp_path):
    prepared=prepare(tmp_path)
    with pytest.raises(PermissionError):await execute_prepared_protocol(prepared,tmp_path/'forbidden',project_root=tmp_path,arms=('single',))
    (tmp_path/'data.csv').write_text('modified')
    with pytest.raises(ValueError,match='hash/path'):await execute_prepared_protocol(prepared,tmp_path/'changed',project_root=tmp_path)
    assert not (tmp_path/'changed').exists()
