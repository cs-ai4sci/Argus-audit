"""No-network regression checks for real development execution and scoring."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.historical_integration
_EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments" / "agent_comparison"
if not _EXPERIMENTS.is_dir():
    pytest.skip(
        "Historical real-development integration requires the external "
        "experiments/agent_comparison helpers; they are not bundled in the source package.",
        allow_module_level=True,
    )

from experiments.agent_comparison.run_real_development import Client, COHORT
from experiments.agent_comparison.summarize_real_development import summarize
from experiments.agent_comparison.run_pilot import LiveClient, BudgetStop


@pytest.mark.asyncio
async def test_adapter_preserves_roles_and_returned_usage():
    messages=[{'role':'system','content':'audit'},{'role':'user','content':'evidence'},
              {'role':'assistant','content':'prior action'}]
    class Offline:
        def call(self,model,actual,max_output,tag):
            assert actual==messages and model=='deepseek-v4-pro' and max_output==1200
            return {'model':'returned-model','usage':{'prompt_tokens':123,'completion_tokens':4},
                    'choices':[{'message':{'content':'{"action":"handoff","notes":"ok"}'}}]},0.1
    c=Client(Offline(),'deepseek-v4-pro','test')
    assert json.loads(await c.complete(messages,max_tokens=1200))['action']=='handoff'
    assert c.last_usage['prompt_tokens']==123 and c.last_model=='returned-model'


def test_development_still_obeys_total_ceiling_without_network(tmp_path):
    c=object.__new__(LiveClient);c.budget_scope='development'
    c.config_path=tmp_path/'budget.json'
    c.config_path.write_text(json.dumps({'total_budget_cny':0,'pilot_budget_cny':3}))
    c.accounted=lambda:0
    with patch('urllib.request.urlopen') as network:
        with pytest.raises(BudgetStop):c.call('deepseek-v4-pro',[],100,'offline')
        network.assert_not_called()


def test_incomplete_trial_is_not_scored_as_abstention(tmp_path):
    dev=next(t['id'] for t in json.loads((COHORT/'split_manifest.json').read_text())['tasks'] if t['partition']=='development')
    (tmp_path/'manifest.json').write_text(json.dumps({'jobs':[[dev,'single']],'model':'deepseek-v4-pro'}))
    (tmp_path/f'{dev}_single.json').write_text(json.dumps({'status':'token_bound_limit','final':None,
          'trace':[],'model_calls':2,'tool_calls':2,'feedback_rounds':0,'elapsed_seconds':1,'evidence':[]}))
    summarize(tmp_path)
    s=json.loads((tmp_path/'summary.json').read_text())
    assert s['trials'][0]['verdict'] is None
    assert not s['trials'][0]['matches_provisional']
    assert s['arms']['single']['completed']==0


def test_development_scorer_rejects_reserved_test(tmp_path):
    test=next(t['id'] for t in json.loads((COHORT/'split_manifest.json').read_text())['tasks'] if t['partition']=='test')
    (tmp_path/'manifest.json').write_text(json.dumps({'jobs':[[test,'single']],'model':'deepseek-v4-pro'}))
    with pytest.raises(ValueError,match='reserved tests'):summarize(tmp_path)
