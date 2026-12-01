import json
import pandas as pd
import pytest
from argus.core.audit_tools import AuditToolSession
from argus.core.comparison import ComparisonRunner
from argus.core.context_policy import encode, POLICY

@pytest.mark.parametrize('arm',['single','structured_single','full_argus'])
@pytest.mark.parametrize('text',['ATCG'*4000,'Unicode λ\\\"evidence Ω'*3000],ids=['ascii','unicode'])
@pytest.mark.asyncio
async def test_actual_next_request_preserves_exact_requested_page(tmp_path,arm,text):
 p=tmp_path/'records.csv';pd.DataFrame({'sequence':['AAA'],'split':['train']}).to_csv(p,index=False)
 s=AuditToolSession(str(p))
 # A real indexed observation, with long content and archive pressure.
 class Client:
  def __init__(self):self.n=0;self.checked=False
  async def complete(self,messages,**kwargs):
   self.n+=1
   if self.n==1:
    s.evidence.append({'evidence_id':'E9000','tool':'read_artifact','status':'ok','result':{'text':text}})
    return json.dumps({'action':'tool','name':'retrieve_evidence','arguments':{'evidence_id':'E9000','max_characters':6000}})
   payload=json.loads(messages[1]['content'])
   page=payload['requested_evidence_page']
   assert page==s.evidence[-1]
   result=page['result'];source=encode(s.evidence[0])
   assert result['text']==source[result['start_character']:result['next_character']]
   assert result['returned_characters']==len(result['text'])
   assert len(json.dumps(messages,ensure_ascii=False).encode())<=POLICY['max_request_bytes']
   self.checked=True
   raise RuntimeError('Controlled capture complete')
 client=Client()
 try:
  await ComparisonRunner(client,arm).run(s,'Verify actual page transmission, without interpreting a verdict.')
  assert client.checked
 finally:s.close()
