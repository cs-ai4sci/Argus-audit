"""Policy-relative runtime behavior and real mechanism interventions (RQ1/2)."""
import json
import pandas as pd
import pytest
from argus.core.audit_tools import AuditToolSession
from argus.core.comparison import ComparisonRunner, ComparisonOptions, ComparisonLimits
from argus.core.orchestrator import ArgusPipeline
from argus.models.policy import AuditPolicy


def policy(columns):
    return AuditPolicy(policy_id='pair-holdout',generalization_target='new enzyme-substrate pairs',
        policy_source='caller experimental protocol',criterion='exact_key_exclusivity',columns=columns)


@pytest.fixture
def dataset(tmp_path):
    path=tmp_path/'records.csv'
    pd.DataFrame({'sequence':['AAAAAA','AAAAAA','GGGGGG','SSSSSS'],
                  'substrate':['A','B','C','D'],'split':['train','test','train','test']}).to_csv(path,index=False)
    return path


@pytest.mark.asyncio
async def test_default_critic_rejects_broader_overlap_under_pair_policy(dataset):
    pair=policy(['sequence','substrate'])
    pipe=ArgusPipeline(config={'audit_policy':pair.model_dump(mode='json')},enable_llm=False)
    result=await pipe.run(str(dataset))
    assert result.audit_verdict=='clean'
    assert result.independent_policy_verification['pair_count']==0
    assert all(f.status!='confirmed' for f in result.risk_report.findings)
    assert result.repair_result is None
    seq=policy(['sequence'])
    other=await ArgusPipeline(config={'audit_policy':seq.model_dump(mode='json')},enable_llm=False).run(str(dataset))
    assert other.audit_verdict=='confirmed'
    assert other.independent_policy_verification['affected_test_count']==1


@pytest.mark.asyncio
async def test_valid_irrelevant_citation_cannot_confirm_wrong_candidate(dataset):
    session=AuditToolSession(str(dataset),config={'audit_policy':policy(['sequence','substrate']).model_dump(mode='json')})
    try:
        observed=await session.invoke('profile_dataset',{})
        await session.invoke('reconstruct',{})
        await session.invoke('scan_dependencies',{})
        assert session.findings
        decision={'finding_id':session.findings[0].finding_id,'verdict':'confirmed',
                  'reasoning':'An ID exists','evidence_ids':[observed['evidence_id']]}
        response=await session.invoke('assess_findings',{'decisions':[decision]})
        assert response['status']=='error'
        assert not session.reviewed
        assert 'contradicts independent' in response['result']['message']
    finally: session.close()


class Actions:
    def __init__(self, actions): self.actions=iter(actions)
    async def complete(self,messages,**kwargs): return json.dumps(next(self.actions))


@pytest.mark.asyncio
@pytest.mark.parametrize('arm',['single','structured_single','full_argus'])
async def test_policy_final_requires_actual_cited_verification(dataset,arm):
    session=AuditToolSession(str(dataset),config={'audit_policy':policy(['sequence','substrate']).model_dump(mode='json')})
    final={'action':'final','verdict':'clean','reasoning':'No exact pair overlap within supplied scope',
           'evidence_ids':['E0001'],'missing_evidence':[],'repair_advice':'none'}
    actions=[{'action':'tool','name':'verify_audit_policy','arguments':{}}]
    if arm!='single': actions.extend([{'action':'handoff','notes':'done'}]*3)
    actions.append(final)
    try:
        result=await ComparisonRunner(Actions(actions),arm).run(session,'Audit the supplied pair policy')
        assert result['status']=='completed'
        assert result['final']['independent_policy_verification']
        assert not session.ctx.metadata.get('scan_complete',False)
    finally: session.close()


@pytest.mark.asyncio
async def test_policy_cannot_be_overruled_by_final_or_retrieved_unrelated_id(dataset):
    session=AuditToolSession(str(dataset),config={'audit_policy':policy(['sequence','substrate']).model_dump(mode='json')})
    try:
        observation=await session.invoke('verify_audit_policy',{})
        with pytest.raises(ValueError,match='contradicts'):
            ComparisonRunner._check_final(session,{'verdict':'confirmed','reasoning':'Same sequence therefore leakage',
                'evidence_ids':[observation['evidence_id']]})
        unrelated=await session.invoke('profile_dataset',{})
        with pytest.raises(ValueError,match='cited verify_audit_policy'):
            ComparisonRunner._check_final(session,{'verdict':'clean','reasoning':'No pairs',
                'evidence_ids':[unrelated['evidence_id']]})
    finally: session.close()


@pytest.mark.asyncio
async def test_disabled_verification_and_feedback_are_actual_interventions(dataset):
    session=AuditToolSession(str(dataset),config={'audit_policy':policy(['sequence']).model_dump(mode='json')})
    actions=[{'action':'tool','name':'verify_audit_policy','arguments':{}},
             {'action':'request_evidence','target':'reconstruction','request':'read source'}]
    try:
        result=await ComparisonRunner(Actions(actions),'single',ComparisonLimits(max_model_calls=2),
            ComparisonOptions(verification_enabled=False,feedback_enabled=False)).run(session,'Audit')
        assert result['evidence'][0]['status']=='error'
        assert session.policy_verification is None
        assert result['trace'][1]['status']=='invalid_action'
        assert result['feedback_rounds']==0
        assert result['mechanism_options']=={'verification_enabled':False,'feedback_enabled':False}
    finally: session.close()


@pytest.mark.parametrize('field,value', [
    ('split_column', ''), ('split_column', '  '),
    ('train_values', ['']), ('test_values', [' ']), ('ignored_split_values', ['']),
])
def test_policy_rejects_blank_membership_declarations(field, value):
    """A caller contract must not convert absent membership into an exposure side."""
    payload = policy(['sequence']).model_dump(mode='json')
    payload[field] = value
    with pytest.raises(ValueError, match='blank'):
        AuditPolicy.model_validate(payload)


@pytest.mark.asyncio
async def test_doi_policy_relation_does_not_authenticate_a_homology_candidate(tmp_path):
    from argus.agents.risk_agent import RiskAgent
    from argus.agents.top_level import EvidenceCriticAgent
    from argus.core.agent import AgentContext
    from argus.models.report import LeakageFinding
    from argus.models.schema import TaskSchema

    path = tmp_path / 'doi_policy.csv'
    path.write_text('sequence,doi,split\nAAAA,10.1/a,train\nCCCC,10.1/a,test\n')
    contract = policy(['doi'])
    hypothesis = LeakageFinding(finding_id='unverified_homology', test_sample='1', train_samples=['0'],
        leakage_type='L3_sequence', leakage_subtype='sequence_cluster_overlap',
        description='Detector hypothesis: these sequences are homologous.')
    ctx = AgentContext(dataset_path=str(path), task_schema=TaskSchema(task_type='enzyme', num_train=1, num_test=1),
        config={'audit_policy': contract.model_dump(mode='json')}, metadata={'all_findings': [hypothesis]})
    report, checks = await EvidenceCriticAgent(None, RiskAgent(), None).run(ctx, [hypothesis])
    checked = checks[hypothesis.finding_id]
    assert checked['verdict'] == 'confirmed'  # Only the explicitly prohibited DOI relation.
    assert checked['policy']['columns'] == ['doi']
    assert all('identity' not in witness for witness in checked['witnesses'])
    assert hypothesis.status == 'confirmed'
    assert hypothesis.leakage_type == 'policy_dependency'
    assert hypothesis.leakage_subtype == 'exact_key_exclusivity'
    assert hypothesis.original_candidate_type == 'L3_sequence'
    assert hypothesis.original_candidate_subtype == 'sequence_cluster_overlap'
    assert hypothesis.original_candidate_description == 'Detector hypothesis: these sequences are homologous.'
    assert 'homologous' not in hypothesis.description
    assert hypothesis.verification_scope == 'caller_policy_relation_on_implicated_original_rows'
    assert hypothesis.policy_verification == checked
    assert report.risk_report.leakage_by_type == {'policy_dependency': 1}
    assert 'sequence_cluster_overlap' not in report.risk_report.leakage_by_subtype


@pytest.mark.asyncio
async def test_final_uses_cited_observation_not_later_mutable_verification_cache(tmp_path):
    path = tmp_path / 'changing.csv'
    original = b'sequence,split\nAAAA,train\nCCCC,test\n'
    path.write_bytes(original)
    session = AuditToolSession(str(path), config={'audit_policy': policy(['sequence']).model_dump(mode='json')})
    try:
        first = await session.invoke('verify_audit_policy', {})
        assert first['result']['verdict'] == 'clean'
        path.write_text('sequence,split\nAAAA,train\nAAAA,test\n')
        latest = await session.invoke('verify_audit_policy', {})
        assert latest['result']['verdict'] == 'confirmed'
        path.write_bytes(original)
        action = {'verdict': 'confirmed', 'reasoning': 'Cites original observation, not the later cache',
                  'evidence_ids': [first['evidence_id']]}
        with pytest.raises(ValueError, match='contradicts'):
            ComparisonRunner._check_final(session, action)
        # The old observation is still valid after restoring its exact original
        # bytes; its own verdict must govern, even though the cache is different.
        ComparisonRunner._check_final(session, {**action, 'verdict': 'clean'})
    finally:
        session.close()


@pytest.mark.asyncio
async def test_policy_final_rejects_changed_dataset_and_changed_policy(tmp_path):
    path = tmp_path / 'bound.csv'
    original = b'sequence,split\nAAAA,train\nCCCC,test\n'
    path.write_bytes(original)
    contract = policy(['sequence'])
    session = AuditToolSession(str(path), config={'audit_policy': contract.model_dump(mode='json')})
    try:
        observed = await session.invoke('verify_audit_policy', {})
        action = {'verdict': 'clean', 'reasoning': 'Original scoped result', 'evidence_ids': [observed['evidence_id']]}
        path.write_text('sequence,split\nAAAA,train\nAAAA,test\n')
        with pytest.raises(ValueError, match='dataset version'):
            ComparisonRunner._check_final(session, action)
        path.write_bytes(original)
        session.policy = contract.model_copy(update={'policy_id': 'different-contract'})
        with pytest.raises(ValueError, match='policy version'):
            ComparisonRunner._check_final(session, action)
    finally:
        session.close()


@pytest.mark.asyncio
async def test_full_comparison_report_redacts_nested_credentials(dataset):
    fake_secret = 'FAKE_NESTED_ONLY_SENTINEL_731'
    config = {'credentials': {'api_key': fake_secret},
              'nested': [{'Authorization': 'Bearer FAKE_HEADER_ONLY_SENTINEL_732'}],
              'base_url': 'https://fixture.test/api?token=FAKE_URL_ONLY_SENTINEL_733',
              'copied_note': 'copied ' + fake_secret}
    session = AuditToolSession(str(dataset), config=config)
    try:
        result = await ComparisonRunner(Actions([{'action': 'tool', 'name': 'profile_dataset', 'arguments': {}}]),
            'single', ComparisonLimits(max_model_calls=1)).run(session, 'Offline fixture')
        saved_report = json.dumps(result)
        assert fake_secret not in saved_report
        assert 'FAKE_HEADER_ONLY_SENTINEL_732' not in saved_report
        assert 'FAKE_URL_ONLY_SENTINEL_733' not in saved_report
        assert result['scientific_config']['credentials'] == '[REDACTED]'
        assert result['scientific_config']['base_url'] == 'https://fixture.test/api'
        assert config['credentials']['api_key'] == fake_secret
    finally:
        session.close()


@pytest.mark.asyncio
async def test_removed_llm_section_does_not_prevent_redacting_reused_credentials(dataset):
    fake_secret = 'FAKE_REMOVED_LLM_ONLY_SENTINEL_734'
    session = AuditToolSession(str(dataset), config={'llm': {'api_key': fake_secret},
                                                  'copied_note': 'copied ' + fake_secret})
    try:
        result = await ComparisonRunner(Actions([{'action': 'tool', 'name': 'profile_dataset', 'arguments': {}}]),
            'single', ComparisonLimits(max_model_calls=1)).run(session, 'Offline fixture')
        assert 'llm' not in result['scientific_config']
        assert fake_secret not in json.dumps(result)
    finally:
        session.close()
