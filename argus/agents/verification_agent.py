"""
Verification Agent — cross-validate audit findings to reduce false positives.

Runs an N-ensemble verification (default 5, configurable down to 3)
with a meta-auditor to produce the final audit report.

Analogy: The AI Scientist's Automated Reviewer — 5-ensemble review
+ area chair meta-review for final decision.
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from ..core.agent import BaseAgent, AgentContext
from ..models.report import AuditReport, RiskReport, LeakageFinding, VerificationVote
from ..core.voting import aggregate_votes


class VerificationAgent(BaseAgent):
    """
    Cross-validates audit findings using an ensemble of independent verifiers.

    Each verifier independently reviews findings and produces a vote.
    A meta-auditor aggregates votes and produces the final verdict.
    """

    def __init__(self, n_ensemble: int = 5, **kwargs):
        super().__init__(
            name="VerificationAgent",
            description=(
                "You are an audit verification specialist and meta-auditor. "
                "Your job is to independently review leakage findings, identify "
                "false positives, flag uncertain cases for human review, and "
                "produce a final, verified audit report."
            ),
            **kwargs,
        )
        self.n_ensemble = n_ensemble
        self._verifiers: list[BaseAgent] = []

    async def run(self, ctx: AgentContext) -> AuditReport:
        """
        Run ensemble verification and produce the final AuditReport.
        """
        risk_report: RiskReport = ctx.risk_report
        if risk_report is None:
            raise ValueError("RiskReport required in context.")

        findings = risk_report.findings
        confirmed_findings = [f for f in findings if f.status in ("confirmed", "high", "medium")]

        # 1. Ensemble verification
        votes = await self._ensemble_verify(ctx, confirmed_findings)

        # 2. Aggregate with meta-auditor logic
        for finding in findings:
            if finding.finding_id in votes:
                aggregated = votes[finding.finding_id]
                finding.status = aggregated["final_verdict"]
                finding.verification = [
                    VerificationVote(verifier_id=f"v{i}", verdict=v["verdict"],
                                     reasoning=v.get("reasoning", ""))
                    for i, v in enumerate(aggregated.get("detail_votes", []))
                ]

        # Refresh every derived statistic and graph after final verdict changes.
        from .risk_agent import RiskAgent
        from .evidence_agent import rebuild_confirmed_graph
        ctx.metadata["all_findings"] = findings
        risk_report = await RiskAgent(config=self.config).run(ctx, generate_summary=False)
        rebuild_confirmed_graph(ctx, findings)

        # 3. Meta-auditor summary
        summary = await self._meta_audit(ctx, findings, votes)

        # 4. Build final report
        report = AuditReport(
            benchmark_name=ctx.metadata.get("benchmark_name", "unknown"),
            task_schema=ctx.task_schema,
            risk_report=risk_report,
            verification_summary=summary,
            agent_stats=self._compute_agent_stats(ctx),
        )

        self._log_action("audit_report_complete", {
            "total_findings": len(findings),
            "confirmed": sum(1 for f in findings if f.status == "confirmed"),
            "clean": sum(1 for f in findings if f.status == "clean"),
            "uncertain": sum(1 for f in findings if f.status == "uncertain"),
        })
        return report

    async def _ensemble_verify(
        self, ctx: AgentContext, findings: list[LeakageFinding],
    ) -> dict[str, dict[str, Any]]:
        """
        Run N independent verifications and aggregate by majority vote.
        Each verifier uses the same LLM with different random seeds / prompts.
        """
        if not findings:
            return {}

        # Run N verifications in parallel
        verification_tasks = [
            self._single_verifier_review(ctx, findings, seed=i)
            for i in range(self.n_ensemble)
        ]
        all_votes = await asyncio.gather(*verification_tasks, return_exceptions=True)

        # Aggregate
        aggregated: dict[str, dict[str, Any]] = {}
        for finding in findings:
            fid = finding.finding_id
            f_votes = []
            for task_result in all_votes:
                if isinstance(task_result, dict) and fid in task_result:
                    f_votes.append(task_result[fid])
                elif isinstance(task_result, Exception):
                    f_votes.append({"verdict": "uncertain", "reasoning": f"Verifier error: {task_result}"})

            majority_threshold = ctx.config.get("audit", {}).get("majority_threshold", 0.67)
            # Missing keys must count as abstentions, just like failed calls.
            while len(f_votes) < self.n_ensemble:
                f_votes.append(None)
            aggregated[fid] = aggregate_votes(f_votes, majority_threshold)

        return aggregated

    async def _single_verifier_review(
        self, ctx: AgentContext, findings: list[LeakageFinding], seed: int,
    ) -> dict[str, dict[str, str]]:
        """One verifier's independent review of all findings (batched LLM call)."""
        if self.llm is not None:
            return await self._batched_llm_review(findings, seed)
        else:
            return {f.finding_id: self._rule_based_review(f) for f in findings}

    async def _batched_llm_review(
        self, findings: list[LeakageFinding], seed: int,
    ) -> dict[str, dict[str, str]]:
        """Single batched LLM call to review all findings."""
        lines = []
        for f in findings:
            evidence_str = "; ".join(e.result[:80] for e in f.evidence_chain[:2])
            lines.append(
                f"- {f.finding_id}: {f.leakage_type}/{f.leakage_subtype}, "
                f"desc={f.description[:100]}, risk={f.risk_score:.2f}, "
                f"evidence=[{evidence_str}]"
            )
        summary = "\n".join(lines)

        prompt = f"""Verifier seed {seed}: Independently review these {len(findings)} leakage findings.

For each, determine if the evidence confirms leakage, refutes it, or is uncertain.
Be conservative — prefer "uncertain" if evidence is ambiguous.

Findings:
{summary}

Return a JSON object mapping finding_id → {{"verdict": "confirmed|clean|uncertain", "reasoning": "1-2 sentences"}}."""

        try:
            output = await self._think_structured(prompt, {
                "type": "object",
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "verdict": {"type": "string", "enum": ["confirmed", "clean", "uncertain"]},
                        "reasoning": {"type": "string"},
                    },
                },
            })
            return output if isinstance(output, dict) else {
                f.finding_id: self._rule_based_review(f) for f in findings
            }
        except Exception:
            return {f.finding_id: self._rule_based_review(f) for f in findings}

    @staticmethod
    def _rule_based_review(finding: LeakageFinding) -> dict[str, str]:
        """Rule-based review fallback (no LLM)."""
        evidence_count = len(finding.evidence_chain)
        if finding.risk_score >= 0.8 and evidence_count >= 2:
            verdict = "confirmed"
        elif finding.risk_score >= 0.5 and evidence_count >= 1:
            verdict = "confirmed"
        elif finding.risk_score < 0.3:
            verdict = "clean"
        else:
            verdict = "uncertain"

        return {
            "verdict": verdict,
            "reasoning": f"Rule-based: risk={finding.risk_score}, evidence_steps={evidence_count}",
        }

    # ---- Meta-auditor ----

    async def _meta_audit(
        self, ctx: AgentContext, findings: list[LeakageFinding],
        votes: dict[str, dict[str, Any]],
    ) -> str:
        """Meta-auditor (area chair) produces final summary."""
        confirmed = sum(1 for f in findings if f.status == "confirmed")
        clean = sum(1 for f in findings if f.status == "clean")
        uncertain = sum(1 for f in findings if f.status == "uncertain")

        if self.llm is not None:
            prompt = f"""As meta-auditor, summarize this verification round:

Confirmed findings: {confirmed}
Clean findings: {clean}
Uncertain findings: {uncertain}
Total: {len(findings)}

Write a 2-3 sentence meta-review assessing:
1. Overall reliability of the audit
2. Whether the benchmark has significant integrity issues
3. Key recommendations"""
            try:
                return await self._think(prompt)
            except Exception:
                pass

        return (
            f"Meta-audit: {confirmed} findings confirmed, {clean} dismissed, "
            f"{uncertain} need human review. "
            f"The benchmark {'has' if confirmed > 0 else 'does not have'} "
            f"significant integrity concerns."
        )

    @staticmethod
    def _compute_agent_stats(ctx: AgentContext) -> dict[str, int]:
        """Aggregate stats across all agents."""
        stats = {}
        for key, value in ctx.metadata.items():
            if isinstance(value, (int, float)):
                stats[key] = int(value)
        return stats
