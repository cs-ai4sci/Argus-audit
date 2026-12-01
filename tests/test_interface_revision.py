import json
import pandas as pd
import pytest
from argus.core.audit_tools import AuditToolSession
from argus.core.comparison import ComparisonRunner
from argus.core.evidence_scoring import execution_checks


@pytest.fixture
def session(tmp_path):
 p=tmp_path/'records.csv'
 pd.DataFrame({'AA':['MKTAA','MKTAA'],'part':['train','test'],'SMI':['CC','CCC'],
               'release_file':['release.csv']*2,'release_row':[1,2]}).to_csv(p,index=False)
 s=AuditToolSession(str(p))
 yield s
 s.close()


@pytest.mark.asyncio
async def test_error_can_explain_deferral_but_not_supply_scientific_result(session):
 e=await session.invoke('scan_dependencies',{})
 assert e['status']=='error'
 action={'action':'final','verdict':'insufficient','reasoning':'Reconstruction has not executed; this is an execution blocker, not absent raw data.',
  'insufficiency_kind':'execution_blocked','evidence_ids':[e['evidence_id']],
  'execution_claims':[{'tool_name':'scan_dependencies','status':'error','evidence_ids':[e['evidence_id']]}],
  'missing_evidence':['A successful reconstruction and scan']}
 ComparisonRunner._check_final(session,action)
 checks=execution_checks(action,session.evidence)
 assert checks['citation_ids_valid'] and not checks['scientific_evidence_ids']
 with pytest.raises(ValueError,match='successful scientific evidence'):
  ComparisonRunner._check_final(session,{**action,'verdict':'confirmed'})
 with pytest.raises(ValueError,match='failed observation'):
  ComparisonRunner._check_final(session,{k:v for k,v in action.items() if k!='execution_claims'})
 with pytest.raises(ValueError,match='unknown evidence ID'):
  ComparisonRunner._check_final(session,{**action,'evidence_ids':['E9999']})


@pytest.mark.asyncio
async def test_contract_mappings_and_provenance_are_real_not_invented(session):
 c=await session.get_tool_contract('reconstruct')
 assert 'task_type' in c['task_schema_json_schema']['required']
 mapping={'AA':'sequence','part':'split','SMI':'substrate_smiles','release_file':'source_file'}
 await session.reconstruct(column_mapping=mapping,split_values={'train':'train','test':'test'})
 assert 'source_file' not in session.ctx.task_schema.source_fields
 assert all(g.key_field!='source_file' for g in session.ctx.task_schema.entity_groups)
 scan=await session.invoke('scan_dependencies',{})
 assert scan['status']=='ok' and scan['result']['scan_complete']
 assert all(f['leakage_subtype']!='same_source_overlap' for f in scan['result']['candidates'])
 assert any(f['leakage_subtype']=='sequence_cluster_overlap' for f in scan['result']['candidates'])
 before=session.ctx.dataset_path
 with pytest.raises(ValueError,match='Only observed'):
  await session.reconstruct(column_mapping=mapping,split_values={'dev':'val'})
 assert session.ctx.dataset_path==before
 with pytest.raises(ValueError,match='TaskSchema keys'):
  await session.reconstruct(column_mapping=mapping,schema={'task':'invented'})
 with pytest.raises(ValueError,match='Unknown field schema keys'):
  await session.reconstruct(column_mapping=mapping,schema={'task_type':'test','fields':[{'name':'sequence','type':'string'}]})
 with pytest.raises(ValueError,match='provenance cannot'):
  await session.reconstruct(column_mapping={'release_file':'sequence'})


@pytest.mark.asyncio
async def test_nonidentity_labels_still_require_evidence_and_array_maps_fail(session):
 with pytest.raises(ValueError,match='Nonidentity split'):
  await session.reconstruct(column_mapping={'AA':'sequence','part':'split'},split_values={'test':'val'})
 with pytest.raises(ValueError,match='not label:array'):
  await session.reconstruct(split_values={'train':['train']})


@pytest.mark.asyncio
async def test_no_silent_tool_action_alias_and_precise_recovery_feedback(session):
 class Client:
  def __init__(self):self.n=0
  async def complete(self,messages,**kwargs):
   self.n+=1
   if self.n==1:return json.dumps({'action':'profile_dataset','arguments':{}})
   if self.n==2:
    assert 'Tool names are not action types' in json.dumps(messages)
    return json.dumps({'action':'tool','name':'profile_dataset','arguments':{}})
   return json.dumps({'action':'final','verdict':'insufficient','reasoning':'Need supplied original membership evidence.',
      'evidence_ids':['E0001'],'missing_evidence':['Original membership artifact'],'insufficiency_kind':'input_missing'})
 r=await ComparisonRunner(Client(),'single').run(session,'Controlled execution-format regression')
 assert r['status']=='completed' and r['tool_calls']==1
 assert r['trace'][0]['status']=='invalid_action' and len(r['evidence'])==1


@pytest.mark.asyncio
async def test_retrieving_failure_or_contract_does_not_turn_it_into_scientific_result(session):
 failure=await session.invoke('scan_dependencies',{})
 page=await session.invoke('retrieve_evidence',{'evidence_id':failure['evidence_id']})
 contract=await session.invoke('get_tool_contract',{'tool_name':'reconstruct'})
 action={'verdict':'confirmed','reasoning':'invalid scientific basis','evidence_ids':[page['evidence_id'],contract['evidence_id']]}
 assert not execution_checks(action,session.evidence)['scientific_evidence_ids']
 with pytest.raises(ValueError,match='successful scientific evidence'):
  ComparisonRunner._check_final(session,action)
 profile=await session.invoke('profile_dataset',{})
 profile_page=await session.invoke('retrieve_evidence',{'evidence_id':profile['evidence_id']})
 assert execution_checks({'evidence_ids':[profile_page['evidence_id']]},session.evidence)['scientific_evidence_ids']==[profile_page['evidence_id']]
