"""Four top-level Argus agents built from the existing audit tools."""

from __future__ import annotations

from typing import Any

from ..core.agent import AgentContext
from ..core.contracts import EvidenceContract
from ..models.graph import ScientificLeakageGraph
from ..models.report import AuditReport, LeakageFinding, RepairResult, RiskReport


class EvidenceReconstructionAgent:
    """Reconstruct the typed schema and canonical scientific entities."""

    name = "EvidenceReconstructionAgent"
    contract = EvidenceContract(
        agent=name,
        consumes=["dataset", "benchmark_metadata"],
        produces=["task_schema", "entity_registry"],
        guarantees=[
            "Dataset fields and scientific entities are represented in typed shared state."
        ],
        backend="hybrid",
    )

    def __init__(self, schema_tool: Any, entity_tool: Any) -> None:
        self.schema_tool = schema_tool
        self.entity_tool = entity_tool

    async def run(self, ctx: AgentContext) -> tuple[Any, Any]:
        schema = await self.schema_tool.run(ctx)
        entities = await self.entity_tool.run(ctx)
        return schema, entities


class DependencyAnalysisAgent:
    """Run specialized dependency detectors and retain their candidate findings."""

    name = "DependencyAnalysisAgent"
    contract = EvidenceContract(
        agent=name,
        consumes=["task_schema", "entity_registry", "dataset"],
        produces=["leakage_candidates", "scientific_leakage_graph"],
        guarantees=[
            "Entity-, source-, and context-level candidates are evaluated independently."
        ],
        backend="hybrid",
    )

    def __init__(self, leakage_scanner: Any) -> None:
        self.leakage_scanner = leakage_scanner

    async def run(self, ctx: AgentContext) -> list[LeakageFinding]:
        findings = await self.leakage_scanner.scan(ctx)
        ctx.metadata["all_findings"] = findings
        ctx.leakage_graph = ScientificLeakageGraph()
        return findings


class EvidenceCriticAgent:
    """Verify candidates, quantify risk, and form the evidence-backed verdict."""

    name = "EvidenceCriticAgent"
    contract = EvidenceContract(
        agent=name,
        consumes=["leakage_candidates", "scientific_leakage_graph"],
        produces=["verification_results", "risk_report", "audit_report"],
        guarantees=[
            "Candidate findings are independently reviewed before risk aggregation."
        ],
        backend="hybrid",
    )

    def __init__(self, evidence_verifier: Any, risk_tool: Any, final_verifier: Any) -> None:
        self.evidence_verifier = evidence_verifier
        self.risk_tool = risk_tool
        self.final_verifier = final_verifier

    async def run(
        self,
        ctx: AgentContext,
        findings: list[LeakageFinding],
    ) -> tuple[AuditReport, dict[str, dict[str, Any]]]:
        if ctx.config.get("audit_policy") and ctx.config.get("comparison_options", {}).get("verification_enabled", True):
            from ..models.policy import AuditPolicy
            from ..core.policy_verification import verify_policy, verify_candidates
            from ..core.policy_findings import apply_policy_judgment
            policy = AuditPolicy.model_validate(ctx.config["audit_policy"])
            verification = verify_policy(ctx.dataset_path, policy)
            candidate_results = {}
            candidates = {}
            for finding in findings:
                try:
                    candidates[finding.finding_id] = (int(finding.test_sample),[int(row) for row in finding.train_samples])
                except (TypeError, ValueError):
                    candidate_results[finding.finding_id] = {"verdict":"insufficient", "reason":"Candidate IDs do not bind original CSV row positions."}
            candidate_results.update(verify_candidates(ctx.dataset_path,policy,candidates))
            for finding in findings:
                checked = candidate_results[finding.finding_id]
                if checked.get('source_dataset_sha256',verification['source_dataset_sha256']) != verification['source_dataset_sha256']:
                    checked = {"verdict":"insufficient", "reason":"Source dataset changed between policy and candidate verification."}
                    candidate_results[finding.finding_id] = checked
                apply_policy_judgment(finding, checked["verdict"], policy, checked)
                finding.confidence = 1.0 if checked["verdict"] in {"confirmed", "clean"} else 0.0
            # Independent operational predicates take priority over score-based
            # repeated reviews; no model can overrule the scientific computation.
            risk_report = await self.risk_tool.run(ctx, generate_summary=False)
            from .evidence_agent import rebuild_confirmed_graph
            rebuild_confirmed_graph(ctx, findings)
            risk_report.executive_summary = "Legacy candidate statistics; the complete caller-policy result is recorded separately."
            ctx.metadata["independent_policy_verification"] = verification
            ctx.metadata["independent_candidate_verification"] = candidate_results
            return AuditReport(
                benchmark_name=ctx.metadata.get("benchmark_name", "unknown"), task_schema=ctx.task_schema,
                risk_report=risk_report, audit_verdict=verification["verdict"],
                audit_policy=policy.model_dump(mode="json"), independent_policy_verification=verification,
                verification_summary=verification["reason"],
                execution_status="completed" if verification["verification_complete"] else "partial",
            ), candidate_results
        if not findings:
            complete = ctx.metadata.get("scan_complete", True)
            risk_report = RiskReport(
                benchmark_name=ctx.metadata.get("benchmark_name", "unknown"),
                executive_summary=("No leakage candidates detected by the available detectors."
                                   if complete else "Audit incomplete: dependency scanning failed or split evidence is missing."),
            )
            ctx.risk_report = risk_report
            return (
                AuditReport(
                    benchmark_name=ctx.metadata.get("benchmark_name", "unknown"),
                    task_schema=ctx.task_schema,
                    risk_report=risk_report,
                    execution_status="completed" if complete else "partial",
                ),
                {},
            )

        verification_results = await self.evidence_verifier.verify(ctx, findings)
        for finding in findings:
            if finding.finding_id not in verification_results:
                continue
            result = verification_results[finding.finding_id]
            finding.status = result.get("final_verdict", "uncertain")
            votes = result.get("votes", {})
            finding.confidence = votes.get("confirmed", 0) / max(sum(votes.values()), 1)

        risk_report = await self.risk_tool.run(ctx)
        ctx.risk_report = risk_report
        audit_report = await self.final_verifier.run(ctx)
        if not ctx.metadata.get("scan_complete", True):
            audit_report.execution_status = "partial"
        return audit_report, verification_results


class BenchmarkRepairAgent:
    """Repair the split when supported and attach the result to the audit report."""

    name = "BenchmarkRepairAgent"
    contract = EvidenceContract(
        agent=name,
        consumes=["risk_report", "audit_report"],
        produces=["repair_result", "final_audit_report"],
        guarantees=[
            "Repair strategies are generated from verified risk evidence and retained in the final report."
        ],
        backend="hybrid",
    )

    def __init__(self, repair_tool: Any) -> None:
        self.repair_tool = repair_tool

    async def run(self, ctx: AgentContext, audit_report: AuditReport) -> tuple[AuditReport, RepairResult | None]:
        if ctx.config.get("audit_policy"):
            # Policy-driven repairs need materialized output and a fresh re-audit;
            # the legacy grouping-only result cannot certify this policy.
            audit_report.repair_reaudit = {"status":"not_requested", "reason":"Use repair_and_reaudit with a new output directory."}
            return audit_report, None
        findings = ctx.metadata.get("all_findings", [])
        if audit_report.execution_status != "completed" or not any(f.status == "confirmed" for f in findings):
            return audit_report, None
        repair_result = await self.repair_tool.run(ctx)
        audit_report.repair_result = repair_result
        return audit_report, repair_result

