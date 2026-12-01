import json
import pandas as pd
import pytest
from argus.core.context_policy import POLICY, encode, pack_evidence, pack_messages, compact
from argus.core.audit_tools import AuditToolSession
from argus.core.evidence_scoring import execution_checks, score_trace


def observation(i=1):
    return {'evidence_id':f'E{i:04d}','tool':'profile_dataset','status':'ok',
            'arguments':{},'result':{'text':'ACGT'*5000}}


@pytest.mark.asyncio
async def test_bounded_memory_exact_retrieval_and_unknown_id(tmp_path):
    p=tmp_path/'records.csv';pd.DataFrame({'x':[1]}).to_csv(p,index=False)
    s=AuditToolSession(str(p))
    try:
        e=observation();s.evidence.append(e)
        packed=pack_evidence(s.evidence)
        assert len(encode(packed))<POLICY['evidence_chars']+2000
        assert 'omitted_string' in encode(packed)
        pages=[await s.retrieve_evidence('E0001',i,6000) for i in range(0,len(encode(e)),6000)]
        assert ''.join(page['text'] for page in pages)==encode(e)
        assert len({p['sha256'] for p in pages})==1
        assert (await s.invoke('retrieve_evidence',{'evidence_id':'private_gold'}))['status']=='error'
    finally:s.close()


def test_history_policy_is_deterministic_and_bounded():
    history=[{'role':'assistant','content':f'{i} '+'evidence '*3000} for i in range(30)]
    assert pack_messages(history)==pack_messages(history)
    assert len(encode(pack_messages(history)))<POLICY['history_chars']+1500
    assert 'older private messages omitted' in encode(pack_messages(history))


def test_structure_preserves_record_identity_hash_and_json_quoting():
    value={'rows':[{'row_index':2,'sequence':'ACGT'*2000},
                   {'row_index':3,'sequence':'ACGT'*2000},
                   {'row_index':4,'sequence':'GGGG'*2000}]}
    packed=json.loads(encode(compact(value)))
    assert [r['row_index'] for r in packed['rows']]==[2,3,4]
    hashes=[r['sequence']['sha256'] for r in packed['rows']]
    assert hashes[0]==hashes[1] and hashes[1]!=hashes[2]
    assert packed['rows'][0]['sequence']['original_characters']==8000
    action={'action':'final','reasoning':'quoted "text"\n'*1000,'verdict':'insufficient'}
    history=pack_messages([{'role':'assistant','content':json.dumps(action)}])
    for message in history:
        parsed=json.loads(message['content'])
        assert 'archive_summary_not_response_template' in parsed
        assert '[TRUNCATED;' not in message['content']


def test_execution_claim_distinguishes_not_run_error_and_success():
    e=observation();a={'evidence_ids':['E0001'],'reasoning':'source observed',
                      'execution_claims':[{'tool_name':'scan_dependencies','status':'ok','evidence_ids':['E0001']}]}
    assert execution_checks(a,[e])['execution_contradictions']
    a['execution_claims']=[{'tool_name':'scan_dependencies','status':'not_run','evidence_ids':[]}]
    assert not execution_checks(a,[e])['execution_contradictions']
    a['reasoning']='scan_dependencies returned no candidates'
    assert execution_checks(a,[e])['semantic_review_flags']
    assert execution_checks(a,[e])['semantic_entailment']=='pending_independent_review'


def test_proposed_verdict_not_conflated_with_completed_or_semantic_success():
    a={'verdict':'insufficient','reasoning':'Missing original split','evidence_ids':['E0001']}
    result={'status':'token_bound_limit','final':None,'evidence':[observation()],
            'trace':[{'action':{'action':'final',**a},'validated_proposal':True}]}
    score=score_trace(result,'insufficient')
    assert score['validated_proposal_matches_provisional']
    assert not score['controller_completed'] and not score['final_matches_provisional']
    assert score['evidence_supported_success'] is None
