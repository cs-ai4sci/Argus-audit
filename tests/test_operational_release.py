import hashlib,json
from pathlib import Path
import pytest

pytestmark = pytest.mark.historical_integration
_EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments" / "agent_comparison"
if not _EXPERIMENTS.is_dir():
    pytest.skip(
        "Historical operational-release integration requires the external "
        "experiments/agent_comparison helpers; they are not bundled in the source package.",
        allow_module_level=True,
    )

from experiments.agent_comparison.real_task_loader import load_task

def test_operational_release_requires_explicit_mode_and_intact_private_certificate(tmp_path):
 public=tmp_path/'public';public.mkdir();(public/'records.csv').write_text('Sequence,split\nAAA,train\n')
 (public/'question.md').write_text('Audit exact sequence exclusivity')
 task={'id':'t1','dataset_path':'records.csv','question_path':'question.md','artifacts':{},'evaluation_track':'exact'}
 (public/'tasks.jsonl').write_text(json.dumps(task)+'\n')
 sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 (tmp_path/'public_snapshot.json').write_text(json.dumps({'files':{p.name:sha(p) for p in public.iterdir()}}))
 (tmp_path/'split_manifest.json').write_text(json.dumps({'tasks':[{'id':'t1','partition':'test'}]}))
 (tmp_path/'release_gate.json').write_text(json.dumps({'formal_test_ready':False}))
 reference=tmp_path/'reference.json';reference.write_text('{"secret_answer":"clean"}')
 (tmp_path/'operational_release.json').write_text(json.dumps({'operational_test_ready':True,'reference_path':'reference.json','reference_sha256':sha(reference),'public_snapshot_sha256':sha(tmp_path/'public_snapshot.json')}))
 with pytest.raises(PermissionError):load_task(tmp_path,'t1',for_formal=True)
 with pytest.raises(PermissionError):load_task(tmp_path,'t1',evaluation_mode='machine_operational_v1')
 result=load_task(tmp_path,'t1',for_formal=True,evaluation_mode='machine_operational_v1')
 assert 'secret_answer' not in json.dumps(result) and 'clean' not in json.dumps(result)
 reference.write_text('{"secret_answer":"confirmed"}')
 with pytest.raises(PermissionError):load_task(tmp_path,'t1',for_formal=True,evaluation_mode='machine_operational_v1')
