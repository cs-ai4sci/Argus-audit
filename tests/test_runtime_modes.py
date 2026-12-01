"""Runtime safety, report fidelity and non-destructive CLI regressions (RQ1–3)."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from argus.core.orchestrator import ArgusPipeline
from argus.models.report import AuditReport, EvidenceStep, LeakageFinding, RepairResult, RepairStrategy, RiskReport, VerificationVote
from argus.models.schema import TaskSchema
from run_audit import report_to_dict


@pytest.fixture
def records(tmp_path):
    path = tmp_path / 'records.csv'
    pd.DataFrame({'sequence': ['AAAAAA', 'AAAAAA', 'GGGGGG', 'SSSSSS'],
                  'enzyme_id': ['e1', 'e1', 'e2', 'e3'],
                  'source_doi': ['10.1/a', '10.1/a', '10.1/b', '10.1/c'],
                  'split': ['train', 'test', 'train', 'test']}).to_csv(path, index=False)
    return path


@pytest.mark.asyncio
async def test_disabled_llm_never_constructs_or_calls_client(monkeypatch, records):
    def forbidden_factory(self):
        raise AssertionError('disabled mode constructed model client')
    class ForbiddenClient:
        async def complete(self, *args, **kwargs):
            raise AssertionError('disabled mode invoked model')
    monkeypatch.setattr(ArgusPipeline, '_build_llm_client', forbidden_factory)
    pipeline = ArgusPipeline(config={'llm': {'provider': 'anthropic', 'api_key': 'never-emit-real-key-5732'}},
                             llm_client=ForbiddenClient(), enable_llm=False)
    assert pipeline.llm is None
    report = await pipeline.run(str(records))
    assert report.run_manifest['runtime_mode'] == 'deterministic'
    assert report.rule_coverage
    assert not report.coverage_complete
    assert 'never-emit-real-key-5732' not in json.dumps(report.run_manifest)
    with pytest.raises(ValueError, match='enabled model'):
        await pipeline.run_comparison(str(records), 'Audit', 'single')


def test_serialization_preserves_evidence_votes_assignments_and_legacy_counts():
    report = AuditReport(task_schema=TaskSchema(task_type='enzyme'), execution_status='partial',
        risk_report=RiskReport(findings=[LeakageFinding(finding_id='f1',test_sample='1',train_samples=['0'],
            leakage_type='L7',evidence_chain=[EvidenceStep(step='read',tool='source',query='q',result='r')],
            verification=[VerificationVote(verifier_id='v',verdict='uncertain',reasoning='missing protocol')])]),
        repair_result=RepairResult(strategies=[RepairStrategy(name='paper-level',description='group',
            per_record_assignments={'0':'train','1':'test'},split_valid=True)]))
    result = report_to_dict(report)
    assert result['execution_status'] == 'partial'
    finding = result['risk_report']['findings'][0]
    assert finding['train_samples'] == ['0'] and finding['evidence_chain'][0]['result'] == 'r'
    assert finding['verification'][0]['reasoning'] == 'missing protocol'
    assert finding['evidence_count'] == result['risk_report']['num_findings'] == 1
    assert result['repair_result']['strategies'][0]['per_record_assignments']['1'] == 'test'
    assert result['repair_result']['strategies'][0]['split_valid']


def test_cli_no_llm_saves_manifest_and_refuses_overwrite(records, tmp_path):
    config = tmp_path/'config.yaml'
    config.write_text('llm:\n  provider: anthropic\n  api_key: never-used\n')
    root = Path(__file__).resolve().parents[1]
    run = tmp_path/'new_run'
    command = [sys.executable, str(root/'run_audit.py'), '--dataset',str(records),
               '--config',str(config),'--no-llm','--run-dir',str(run)]
    first = subprocess.run(command, capture_output=True, text=True, env=os.environ.copy())
    assert first.returncode == 0, first.stdout+first.stderr
    report_path = run/'report.json'
    before = report_path.read_bytes()
    assert json.loads(before)['run_manifest']['runtime_mode']=='deterministic'
    assert (run/'manifest.json').is_file()
    again = subprocess.run(command,capture_output=True,text=True,env=os.environ.copy())
    assert again.returncode != 0 and report_path.read_bytes()==before


@pytest.mark.asyncio
async def test_explicit_clustering_disable_never_runs_alignment(monkeypatch, records):
    from argus.core.agent import AgentContext
    from argus.agents.schema_agent import SchemaAgent
    from argus.agents.entity_agent import EntityAgent
    ctx=AgentContext(dataset_path=str(records),config={'audit':{'enable_sequence_clustering':False}})
    await SchemaAgent().run(ctx)
    agent=EntityAgent(config=ctx.config)
    def forbidden(*args,**kwargs): raise AssertionError('disabled clustering executed')
    monkeypatch.setattr(agent._clusterer,'cluster',forbidden)
    await agent.run(ctx)
    assert ctx.metadata['sequence_clustering']['status']=='disabled'
    assert all('sequence_cluster' not in entity.properties for entity in ctx.entity_registry.list_by_type('enzyme'))


def test_provided_substrate_identifier_is_not_parsed_as_smiles(monkeypatch):
    from argus.agents.entity_agent import EntityAgent
    from argus.models.schema import EntityRegistry
    agent=EntityAgent()
    def forbidden(*args,**kwargs):raise AssertionError('opaque ID parsed as a molecule')
    monkeypatch.setattr(agent._substrate_normalizer,'normalize',forbidden)
    registry=EntityRegistry()
    agent._canonicalize_substrates(pd.DataFrame({'substrate_id':['smiles_opaque123','smiles_opaque123']}),
                                  'substrate_id',[],registry)
    record=registry.list_by_type('substrate')[0]
    assert record.properties['identifier_only'] and record.properties['smiles']==''
    assert record.dataset_indices==[0,1]
