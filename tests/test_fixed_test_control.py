"""Scientific controls: fixed exposure boundary, size matching and no target-based selection."""
import pandas as pd
import pytest
from argus.models.policy import AuditPolicy
from argus_experiments.fixed_test_control import exposure_conditions,run_fixed_test_control


def sample():
    frame=pd.DataFrame({'enzyme_id':['a','b','c','a','d','e'],
        'substrate_id':['x','x','y','x','z','y'],'sequence_cluster':['a','b','c','a','d','e'],
        'log10_label_value':[1.,2.,3.,4.,5.,6.],'split':['train','train','val','test','test','train']})
    policy=AuditPolicy(policy_id='pair',generalization_target='pair holdout',policy_source='authored fixture',
        criterion='exact_key_exclusivity',columns=['enzyme_id','substrate_id'],train_values=['train','val'],ignored_split_values=[])
    return frame,policy


def test_removal_preserves_fixed_test_and_matches_random_train_size():
    frame,policy=sample(); plan=exposure_conditions(frame,policy,[11,29])
    assert plan['fixed_test_indices']==[3,4]
    assert plan['removed_train_indices']==[0]
    assert plan['retained_train_indices']==[1,2,5]
    assert all(len(rows)==3 and not set(rows)&{3,4} for rows in plan['random_train_indices'].values())
    changed=frame.copy();changed['log10_label_value']=0
    assert exposure_conditions(changed,policy,[11,29])==plan


def test_unknown_keys_and_missing_membership_abstain():
    frame,policy=sample(); frame.loc[0,'enzyme_id']='unknown'
    with pytest.raises(ValueError,match='Missing policy values'):exposure_conditions(frame,policy,[11])
    frame,policy=sample();frame.loc[0,'split']=''
    with pytest.raises(ValueError,match='membership'):exposure_conditions(frame,policy,[11])


def test_actual_small_control_records_reaudit_and_refuses_overwrite(tmp_path):
    frame,policy=sample();source=tmp_path/'data.csv';frame.to_csv(source,index=False);before=source.read_bytes()
    report=run_fixed_test_control(source,[policy],tmp_path/'run',seeds=[11])
    assert report['actual_model_fits']==9
    assert len({r['fixed_test_signature'] for r in report['conditions']})==1
    removed=next(r for r in report['conditions'] if r['condition']=='dependency_removed')
    assert removed['residual_pair_count']==0 and removed['verification_complete']
    assert source.read_bytes()==before
    assert not report['original_dlkcat_neural_model_retrained']
    with pytest.raises(FileExistsError):run_fixed_test_control(source,[policy],tmp_path/'run',seeds=[11])


def test_giant_group_is_infeasible_not_fake_model_success(tmp_path):
    frame,policy=sample();frame['enzyme_id']='a';frame['substrate_id']='x'
    source=tmp_path/'data.csv';frame.to_csv(source,index=False)
    result=run_fixed_test_control(source,[policy],tmp_path/'run',seeds=[11])
    removed=next(r for r in result['conditions'] if r['condition']=='dependency_removed')
    assert removed['status']=='infeasible_insufficient_training_records'
    assert not any(r['condition']=='dependency_removed' for r in result['metrics'])
