"""Offline scientific-tool, fairness, feedback and state-consistency regressions."""
import json
from types import SimpleNamespace
import sys

import pandas as pd
import pytest

from argus.core.agent import AgentContext
from argus.core.audit_tools import AuditToolSession
from argus.core.comparison import ComparisonRunner, ComparisonLimits, ARMS, ROLES
from argus.core.orchestrator import ArgusPipeline
from argus.core.voting import aggregate_votes
from argus.agents.evidence_agent import ParallelEvidenceVerifier, EvidenceAgent, rebuild_confirmed_graph
from argus.agents.risk_agent import RiskAgent
from argus.agents.verification_agent import VerificationAgent
from argus.models.report import LeakageFinding, EvidenceStep
from argus.models.schema import TaskSchema
from argus.tools.sequence import SequenceAligner
from argus.tools.reaction import SubstrateNormalizer
from argus.llm.client import DeepSeekClient


@pytest.fixture
def bundle(tmp_path):
    path = tmp_path/"records.csv"
    pd.DataFrame({"enzyme_id":["E1","E2","E3","E4"],
                  "sequence":["MKTAEL","MKTAEL","SSSSSS","GGGGGG"],
                  "source_doi":["https://doi.org/10.1/x","DOI: 10.1/x","10.1/y","10.1/z"],
                  "split":["train","test","train","test"]}).to_csv(path,index=False)
    protocol = tmp_path/"protocol.md"
    protocol.write_text("The evaluation holds out publications. No publication may span train and test.\n")
    code = tmp_path/"split.py"
    code.write_text("# Records 0 and 1 are assigned to train and test respectively.\n")
    return path,{"protocol":str(protocol),"split_code":str(code)}


class SequenceClient:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.requests = []

    async def complete(self, messages, **kwargs):
        self.requests.append((messages,kwargs))
        action = next(self.actions)
        return json.dumps(action() if callable(action) else action)


def tool(name, **arguments):
    return {"action":"tool","name":name,"arguments":arguments}


def assessment(session):
    return tool("assess_findings",decisions=[{
        "finding_id":f.finding_id,"verdict":"confirmed" if f.leakage_type=="L7_literature" else "clean",
        "reasoning":"Source overlap is prohibited; other overlaps are not prohibited by this task.",
        "evidence_ids":[e["evidence_id"] for e in session.evidence if e["status"]=="ok"]
    } for f in session.findings])


def finish(session):
    return {"action":"final","verdict":"confirmed","reasoning":"A normalized publication spans the splits.",
            "evidence_ids":[e["evidence_id"] for e in session.evidence if e["status"]=="ok"],
            "missing_evidence":[],"repair_advice":"Group records by publication."}


@pytest.mark.asyncio
@pytest.mark.parametrize("arm",ARMS)
async def test_all_arms_use_real_tools_and_same_public_surface(bundle,arm):
    path,artifacts = bundle
    session = AuditToolSession(str(path),artifacts,config={"llm":{"api_key":"never-send-this"}})
    actions = [tool("read_artifact",artifact_id="protocol"),tool("reconstruct")]
    actions[0]["private_note"] = "PRIVATE_RECONSTRUCTION_CONTEXT_MARKER"
    if arm!="single":
        actions += [{"action":"handoff","notes":"Schema and protocol reconstructed."},
                    tool("scan_dependencies"),{"action":"handoff","notes":"Candidate source dependency."},
                    {"action":"request_evidence","target":"reconstruction","request":"Read released split code to verify execution."},
                    tool("read_artifact",artifact_id="split_code"),
                    {"action":"handoff","notes":"Actual code inspected; source still spans the split."},
                    lambda:assessment(session),{"action":"handoff","notes":"Candidates reviewed."}]
    else:
        actions += [tool("scan_dependencies"),lambda:assessment(session)]
    actions += [tool("propose_repairs",strategies=["paper-level"]),lambda:finish(session)]
    client = SequenceClient(actions)
    try:
        result = await ComparisonRunner(client,arm,ComparisonLimits(max_total_token_bound=500000)).run(session,"Audit publication separation.")
        assert result["status"]=="completed"
        assert result["final"]["verdict"]=="confirmed"
        assert result["tool_catalog"]==session.catalog
        assert "never-send-this" not in json.dumps(result)+json.dumps(client.requests)
        assert result["risk_report"]["num_test_with_leakage"]==1
        if arm!="single":
            analysis_input = json.dumps(client.requests[3][0])
            assert ("PRIVATE_RECONSTRUCTION_CONTEXT_MARKER" in analysis_input)==(arm=="structured_single")
        if arm=="full_argus":
            second_input = client.requests[1][0]
            assert sum("The evaluation holds out publications" in m["content"] for m in second_input)==1
            assert "shared_evidence_id" in json.dumps(second_input)
            assert result["feedback_rounds"]==1
            roles = [e["role"] for e in result["trace"]]
            assert roles[5:9]==[ROLES[2],ROLES[0],ROLES[0],ROLES[2]]
            assert any("feedback_response" in s for s in result["shared_state"])
            request=next(s["feedback_request"] for s in result["shared_state"] if "feedback_request" in s)
            response=next(s["feedback_response"] for s in result["shared_state"] if "feedback_response" in s)
            assert request["attempted_evidence"]==[] and response["attempted_evidence"]
        # Only explicitly tool-returned observations may be cited.
        repair = next(e["result"] for e in result["evidence"] if e["tool"]=="propose_repairs")
        assignments = repair["repair"]["strategies"][0]["per_record_assignments"]
        assert assignments["0"]==assignments["1"]
        assert set(assignments)=={"0","1","2","3"}
        assert not repair["independent_full_reaudit"]
        assert not repair["repair"]["strategies"][0]["split_valid"]
        assert repair["repair"]["recommended_strategy"]==""
    finally:
        session.close()


@pytest.mark.asyncio
async def test_catalog_and_source_hashes_identical_and_state_isolated(bundle):
    path,artifacts = bundle
    first,second = [AuditToolSession(str(path),artifacts) for _ in range(2)]
    try:
        assert first.catalog==second.catalog
        assert first.source_hashes==second.source_hashes
        await first.invoke("reconstruct",{})
        assert second.ctx.task_schema is None and second.evidence==[]
        observation = await second.invoke("read_artifact",{"artifact_id":"../../gold.json"})
        assert observation["status"]=="error"
    finally:
        first.close();second.close()


@pytest.mark.asyncio
async def test_failed_reconstruction_does_not_replace_previous_working_data(bundle):
    path,artifacts = bundle
    session = AuditToolSession(str(path),artifacts)
    try:
        assert (await session.invoke("reconstruct",{}))["status"]=="ok"
        old = session.ctx.dataset_path
        observation = await session.invoke("reconstruct",{"column_mapping":{"sequence":"split"}})
        assert observation["status"]=="error"
        assert session.ctx.dataset_path==old
        assert list(session._frame().columns)==list(pd.read_csv(path).columns)
    finally:
        session.close()


@pytest.mark.asyncio
async def test_missing_splits_and_failed_scans_never_become_clean(bundle,tmp_path):
    path,artifacts = bundle
    frame = pd.read_csv(path).drop(columns="split")
    missing = tmp_path/"missing.csv";frame.to_csv(missing,index=False)
    session = AuditToolSession(str(missing),artifacts)
    try:
        await session.invoke("reconstruct",{})
        obs = await session.invoke("scan_dependencies",{})
        assert obs["status"]=="ok" and not obs["result"]["scan_complete"]
        assert len(obs["result"]["errors"])==3
        with pytest.raises(ValueError,match="complete scan"):
            ComparisonRunner._check_final(session,{"verdict":"clean","reasoning":"Nothing detected", "evidence_ids":[obs["evidence_id"]]})
    finally:
        session.close()
    report = await ArgusPipeline(config={"llm":{"provider":"mock"}}).run(str(missing))
    assert report.execution_status=="partial"
    assert report.repair_result is None
    assert "incomplete" in report.risk_report.executive_summary.lower()


@pytest.mark.parametrize("votes,expected",[
    ([],"uncertain"),([None,None],"uncertain"),
    ([{"verdict":"confirmed"},{"verdict":"clean"}],"uncertain"),
    ([{"verdict":"confirmed"},None,None],"uncertain"),
    ([{"verdict":"confirmed"},{"verdict":"confirmed"},None],"confirmed"),
    ([{"verdict":"bogus"}],"uncertain"),
])
def test_voting_empty_failed_tied_or_invalid(votes,expected):
    assert aggregate_votes(votes)["final_verdict"]==expected


def finding(status="confirmed"):
    return LeakageFinding(finding_id="f1",test_sample="1",train_samples=["0"],
                          leakage_type="L7_literature",leakage_subtype="same_source",status=status,
                          risk_score=.9,confidence=1,
                          evidence_chain=[EvidenceStep(step="source",tool="test",query="x",result="same")])


class VoteAgent:
    def __init__(self,vote): self.vote=vote
    async def run(self,ctx):
        if isinstance(self.vote,Exception): raise self.vote
        return {"f1":{"verdict":self.vote}}


@pytest.mark.asyncio
async def test_only_consensus_enters_graph_and_later_rejection_removes_edges():
    ctx = AgentContext(task_schema=TaskSchema(task_type="test",num_test=2),metadata={"all_findings":[finding()]})
    verifier = ParallelEvidenceVerifier(n_verifiers=0)
    verifier.agents = [VoteAgent("confirmed"),VoteAgent("clean"),VoteAgent("clean")]
    result = await verifier.verify(ctx,ctx.metadata["all_findings"])
    assert result["f1"]["final_verdict"]=="clean" and ctx.leakage_graph.num_edges==0
    f = ctx.metadata["all_findings"][0];f.status="confirmed"
    rebuild_confirmed_graph(ctx,[f]);assert ctx.leakage_graph.num_edges==1
    risk = await RiskAgent().run(ctx)
    assert f.status=="confirmed" and f.risk_level in {"high","medium","low"}
    class Rejector(VerificationAgent):
        async def _single_verifier_review(self,*args,**kwargs):
            return {"f1":{"verdict":"clean","reasoning":"Allowed by protocol."}}
    report = await Rejector(n_ensemble=3).run(ctx)
    assert report.risk_report.num_test_with_leakage==0
    assert report.risk_report.benchmark_contamination_score==0
    assert report.risk_report.high_risk_samples==[]
    assert report.risk_report.leakage_by_type=={}
    assert ctx.leakage_graph.num_edges==0
    assert f.status=="clean"


@pytest.mark.asyncio
async def test_all_failed_verifiers_remain_uncertain():
    verifier = ParallelEvidenceVerifier(n_verifiers=0)
    verifier.agents=[VoteAgent(RuntimeError("offline")) for _ in range(3)]
    ctx = AgentContext()
    result = await verifier.verify(ctx,[finding()])
    assert result["f1"]["final_verdict"]=="uncertain"
    assert result["f1"]["votes"]["uncertain"]==3
    assert ctx.leakage_graph.num_edges==0


@pytest.mark.asyncio
async def test_feedback_without_tool_attempt_cannot_be_passed_off_as_completed(bundle):
    path,artifacts = bundle
    session = AuditToolSession(str(path),artifacts)
    client = SequenceClient([
        {"action":"handoff","notes":"initial"},{"action":"handoff","notes":"candidate"},
        {"action":"request_evidence","target":"dependency","request":"Check execution."},
        {"action":"handoff","notes":"Done without checking"}])
    try:
        result = await ComparisonRunner(client,"full_argus",ComparisonLimits(max_model_calls=4)).run(session,"Audit")
        assert result["status"]=="model_call_limit"
        assert result["trace"][-1]["status"]=="invalid_action"
        assert not any("feedback_response" in s for s in result["shared_state"])
    finally: session.close()


@pytest.mark.asyncio
async def test_early_clean_and_unread_citations_are_rejected(bundle):
    path,artifacts = bundle
    session = AuditToolSession(str(path),artifacts)
    try:
        obs = await session.invoke("read_artifact",{"artifact_id":"protocol"})
        with pytest.raises(ValueError,match="complete scan"):
            ComparisonRunner._check_final(session,{"verdict":"clean","reasoning":"claim", "evidence_ids":[obs["evidence_id"]]})
        with pytest.raises(ValueError,match="unknown evidence ID"):
            ComparisonRunner._check_final(session,{"verdict":"confirmed","reasoning":"claim", "evidence_ids":["E9999"]})
    finally: session.close()


def test_sequence_identity_is_not_alignment_score_and_cache_is_stable():
    r = SequenceAligner().compute_identity("AAAAACCCCC","AAAAACCCCD")
    assert r["method"]=="biopython_global" and r["identity"]==.9 and r["coverage"]==1
    normalizer=SubstrateNormalizer()
    assert normalizer.are_equivalent("ATP","ATP")
    assert normalizer.are_equivalent("ATP","atp")


@pytest.mark.asyncio
async def test_deepseek_preserves_role_messages_and_explicit_thinking(monkeypatch):
    monkeypatch.setitem(sys.modules,"anthropic",SimpleNamespace(NOT_GIVEN=object()))
    captured = {}
    def create(**request):
        captured.update(request)
        return SimpleNamespace(content=[SimpleNamespace(text='{"ok":true}')],model="test-pro",
                               usage=SimpleNamespace(model_dump=lambda:{"input_tokens":10,"output_tokens":5}))
    client=object.__new__(DeepSeekClient)
    client.model="test-pro";client.temperature=.1;client.max_tokens=100
    client._client=SimpleNamespace(messages=SimpleNamespace(create=create))
    messages=[{"role":"system","content":"rules"},{"role":"user","content":"input"},
              {"role":"assistant","content":"action"},{"role":"user","content":"observation"}]
    await client.complete(messages,thinking={"type":"disabled"})
    assert captured["messages"]==messages[1:]
    assert captured["system"]=="rules"
    assert captured["thinking"]=={"type":"disabled"}
    assert client.last_usage["input_tokens"]==10


@pytest.mark.asyncio
async def test_feedback_can_return_to_dependency_analysis(bundle):
    path,artifacts = bundle
    session=AuditToolSession(str(path),artifacts)
    client=SequenceClient([
        {"action":"handoff","notes":"schema"}, {"action":"handoff","notes":"candidate"},
        {"action":"request_evidence","target":"dependency","request":"Inspect actual split implementation."},
        tool("read_artifact",artifact_id="split_code"), {"action":"handoff","notes":"Code inspected; more provenance required."},
        {"action":"handoff","notes":"Unresolved provenance."},
        {"action":"final","verdict":"insufficient","reasoning":"Implementation alone does not establish the paper mapping.",
         "evidence_ids":["E0001"],"missing_evidence":["record-to-paper mapping"]}])
    try:
        result=await ComparisonRunner(client,"full_argus").run(session,"Audit provenance")
        assert result["status"]=="completed"
        assert [e["role"] for e in result["trace"]]==[ROLES[i] for i in [0,1,2,1,1,2,3]]
    finally: session.close()


@pytest.mark.asyncio
async def test_pipeline_exposes_the_common_controller_entrypoint(bundle):
    path,artifacts=bundle
    client=SequenceClient([tool("read_artifact",artifact_id="protocol"),
        {"action":"final","verdict":"insufficient","reasoning":"Additional execution evidence must be examined.",
         "evidence_ids":["E0001"],"missing_evidence":["execution evidence"]}])
    pipeline=ArgusPipeline(config={"llm":{"provider":"mock"}},llm_client=client)
    result=await pipeline.run_comparison(str(path),"Audit the publication constraint","single",artifacts)
    assert result["status"]=="completed" and result["model_calls"]==2
    assert len(client.requests)==2  # real tools did not make hidden model calls


def test_machine_protocol_matches_implemented_controls():
    from pathlib import Path
    from dataclasses import asdict
    protocol=json.loads((Path(__file__).resolve().parents[1]/"config/architecture_comparison.json").read_text())
    assert set(protocol["arms"])==set(ARMS)
    assert protocol["common_limits"]==asdict(ComparisonLimits())
    assert ComparisonLimits(max_feedback_rounds=0).max_feedback_rounds==0


@pytest.mark.asyncio
async def test_split_label_normalization_requires_released_evidence_and_preserves_raw(bundle,tmp_path):
    path,artifacts=bundle
    df=pd.read_csv(path).rename(columns={"split":"partition"})
    df["partition"]=df["partition"].map({"train":0,"test":1})
    coded=tmp_path/"coded.csv";df.to_csv(coded,index=False)
    definition=tmp_path/"definition.md";definition.write_text("Released labels: 0=train, 1=test.\n")
    session=AuditToolSession(str(coded),{**artifacts,"split_definition":str(definition)})
    original=coded.read_bytes()
    try:
        params={"column_mapping":{"partition":"split"},"split_values":{"0":"train","1":"test"}}
        assert (await session.invoke("reconstruct",params))["status"]=="error"
        obs=await session.invoke("read_artifact",{"artifact_id":"split_definition"})
        params["mapping_evidence_ids"]=[obs["evidence_id"]]
        assert (await session.invoke("reconstruct",params))["status"]=="ok"
        assert (await session.invoke("scan_dependencies",{}))["result"]["scan_complete"]
        assert coded.read_bytes()==original
        assert set(session._frame()["split"])=={"train","test"}
        assert set(session._frame("raw")["partition"])=={0,1}
    finally: session.close()


@pytest.mark.asyncio
async def test_unknown_or_missing_split_labels_do_not_get_silently_dropped(bundle,tmp_path):
    path,artifacts=bundle
    df=pd.read_csv(path);df.loc[2,"split"]="unknown_fold"
    incomplete=tmp_path/"partial.csv";df.to_csv(incomplete,index=False)
    session=AuditToolSession(str(incomplete),artifacts)
    try:
        await session.invoke("reconstruct",{})
        result=await session.invoke("scan_dependencies",{})
        assert not result["result"]["scan_complete"]
        assert len(result["result"]["errors"])==3
    finally: session.close()


@pytest.mark.asyncio
async def test_artifact_search_reports_locations_limits_and_allowlist(bundle):
    path,artifacts=bundle
    session=AuditToolSession(str(path),artifacts)
    try:
        found=await session.invoke('search_artifacts',{'queries':['PUBLICATION','Records'],'max_matches':1})
        assert found['status']=='ok'
        result=found['result']
        assert result['total_matching_lines']==2 and result['matches_truncated']
        match=result['matches'][0]
        read=await session.read_artifact(match['artifact_id'],match['line'],1)
        assert read['lines'][0]['text']==match['text']
        assert read['sha256']==result['source_hashes'][match['artifact_id']]
        assert (await session.invoke('search_artifacts',{'queries':['publication'],'artifact_ids':['../private']}))['status']=='error'
        assert (await session.invoke('search_artifacts',{'queries':['not_present_anywhere']}))['result']['total_matching_lines']==0
    finally:session.close()
