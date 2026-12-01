"""Deterministic structure-preserving context packing, without model summaries."""
import hashlib
import json

POLICY = {'version':'structured_evidence_v3_pinned_page','evidence_chars':8000,'history_chars':4000,
          'handoff_chars':3000,'max_request_bytes':32000,'recent_message_chars':1400}


def encode(value):return json.dumps(value,ensure_ascii=False,separators=(',',':'))
def digest(text):return hashlib.sha256(text.encode()).hexdigest()


def compact(value, string_limit=160, list_limit=12):
    """Keep field/row associations; omissions are typed objects, never cut JSON."""
    if isinstance(value,str) and len(value)>string_limit:
        return {'omitted_string':True,'original_characters':len(value),'sha256':digest(value),
                'prefix':value[:min(48,string_limit)]}
    if isinstance(value,dict):return {k:compact(v,string_limit,list_limit) for k,v in value.items()}
    if isinstance(value,list):
        items=[compact(v,string_limit,list_limit) for v in value[:list_limit]]
        if len(value)>list_limit:
            items.append({'omitted_list_items':len(value)-list_limit,'original_list_sha256':digest(encode(value))})
        return items
    return value


def bounded_structure(value,limit):
    if len(encode(value))<=limit:return value
    for string_limit,list_limit in ((160,12),(48,12),(24,6),(16,2)):
        result=compact(value,string_limit,list_limit)
        if len(encode(result))<=limit:return result
    return {'omitted_object':True,'original_characters':len(encode(value)),
            'sha256':digest(encode(value))}


def pack_evidence(evidence, budget=None):
    indexes=[{'evidence_id':e['evidence_id'],'tool':e['tool'],'status':e['status'],
              'sha256':digest(encode(e))} for e in evidence]
    excerpts=[];remaining=POLICY['evidence_chars'] if budget is None else budget
    for e in reversed(evidence):
        if remaining<350:break
        entry={'evidence_id':e['evidence_id'],'structured_observation':bounded_structure(e,min(5000,remaining-120))}
        excerpts.append(entry);remaining-=len(encode(entry))
    return {'index':indexes,'recent_excerpts':list(reversed(excerpts)),
            'full_evidence_access':'retrieve_evidence(evidence_id,start_character,max_characters); omitted strings are hash-indexed, not literal data'}


def pack_messages(history, budget=None):
    packed=[];remaining=POLICY['history_chars'] if budget is None else budget
    for message in reversed(history):
        if remaining<350:break
        content=message['content'];limit=min(POLICY['recent_message_chars'],remaining-100)
        if len(content)>limit:
            try:parsed=json.loads(content)
            except ValueError:parsed={'unparsed_response':content}
            content=encode({'archive_summary_not_response_template':bounded_structure(parsed,limit-220),
                            'original_sha256':digest(message['content'])})
        packed.append({'role':message['role'],'content':content});remaining-=len(content)+50
    packed.reverse()
    if len(packed)<len(history):
        packed.insert(0,{'role':'user','content':f'{len(history)-len(packed)} older private messages omitted by the common deterministic window. Tool evidence remains indexed and retrievable.'})
    return packed


def pack_handoffs(shared, budget=None):
    entries=[e for e in shared if 'observation' not in e]
    result=[];remaining=POLICY['handoff_chars'] if budget is None else budget
    for e in reversed(entries):
        if remaining<350:break
        item=bounded_structure(e,min(1200,remaining-50));result.append(item);remaining-=len(encode(item))
    return {'total_entries':len(entries),'recent_structured_entries':list(reversed(result))}


def latest_retrieval_page(evidence):
    """Pin the latest requested page verbatim, independently of archive scaling."""
    if not evidence:
        return None
    observation = evidence[-1]
    if observation['tool'] == 'retrieve_evidence' and observation['status'] == 'ok':
        return observation
    return None
