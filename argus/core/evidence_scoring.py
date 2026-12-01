"""Mechanical provenance/execution checks. Never pretends to grade entailment."""
import re


def execution_checks(action,evidence):
    contradictions=[];flags=[]
    observed={e['evidence_id']:e for e in evidence}
    successful={i for i,e in observed.items() if e['status']=='ok'}
    def eligible(eid,trail=()):
        if eid not in successful or eid in trail:return False
        e=observed[eid]
        if e['tool'] in {'get_tool_contract','assess_findings','propose_repairs'}:return False
        if e['tool']=='retrieve_evidence':
            original=e.get('result',{}).get('original_evidence_id')
            return isinstance(original,str) and eligible(original,(*trail,eid))
        return True
    cited=action.get('evidence_ids',[])
    claims=action.get('execution_claims',[])
    if not isinstance(claims,list):
        contradictions.append('execution_claims must be a list');claims=[]
    declared_errors=set()
    for claim in claims:
        if not isinstance(claim,dict):contradictions.append('Invalid execution claim');continue
        name=claim.get('tool_name');status=claim.get('status');ids=claim.get('evidence_ids',[])
        runs=[e for e in evidence if e['tool']==name]
        if not isinstance(name,str) or not name:contradictions.append('Missing tool_name');continue
        if not isinstance(ids,list) or any(not isinstance(i,str) for i in ids):contradictions.append(f'{name}: evidence_ids must be strings');continue
        if status not in {'not_run','ok','error'}:contradictions.append(f'{name}: invalid execution status');continue
        if status=='not_run':
            if runs or ids:contradictions.append(f'{name}: not_run requires no invocation and no execution evidence IDs')
        elif not isinstance(ids,list) or not ids or any(i not in observed or observed[i]['tool']!=name or observed[i]['status']!=status for i in ids):
            contradictions.append(f'{name}: {status} claim has no matching execution evidence')
        elif status=='error':
            declared_errors.update(ids)
    # Deliberately flag prose for human review rather than treating a tool-name
    # mention (which may describe a future repair) as a semantic contradiction.
    prose=str(action.get('reasoning',''))
    for name in ('scan_dependencies','assess_findings','propose_repairs'):
        if re.search(r'\b'+name+r'\b',prose) and not any(e['tool']==name for e in evidence):
            flags.append(f'Prose mentions {name} without an observed invocation; review tense and claim')
    citation_errors=[]
    if not isinstance(cited,list) or not cited or any(not isinstance(i,str) for i in cited):
        citation_errors.append('evidence_ids must be a nonempty list of observed ID strings')
    else:
        for eid in cited:
            if eid not in observed:citation_errors.append(f'{eid}: unknown evidence ID')
            elif eid not in successful and eid not in declared_errors:
                citation_errors.append(f'{eid}: failed observation; cite only with execution_claims tool_name/status=error/evidence_ids, never as scientific result')
    if declared_errors:flags.append('Failed observations support execution history only; review scientific/causal scope separately')
    return {'citation_ids_valid':not citation_errors,'citation_errors':citation_errors,
            'scientific_evidence_ids':[i for i in cited if isinstance(i,str) and eligible(i)] if isinstance(cited,list) else [],
            'procedural_error_evidence_ids':sorted(declared_errors),
            'execution_contradictions':contradictions,'semantic_review_flags':flags,
            'semantic_entailment':'pending_independent_review'}


def score_trace(result,reference):
    final=result.get('final')
    proposals=[t for t in result['trace'] if t.get('action',{}).get('action')=='final']
    checks=execution_checks(final or {},result['evidence'])
    return {'controller_completed':result['status']=='completed','stop_reason':result['status'],
            'final_verdict':final.get('verdict') if final else None,
            'insufficiency_kind':final.get('insufficiency_kind','unspecified') if final and final.get('verdict')=='insufficient' else None,
            'final_matches_provisional':bool(final and result['status']=='completed' and final.get('verdict')==reference),
            'proposed_verdicts':[t['action'].get('verdict') for t in proposals],
            'validated_proposal_matches_provisional':any(t.get('validated_proposal') and t['action'].get('verdict')==reference for t in proposals),
            'reference_status':'provisional_not_external_gold',**checks,
            'evidence_supported_success':None}
