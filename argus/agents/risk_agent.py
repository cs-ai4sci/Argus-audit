"""
Risk Agent — Phase 5: quantify leakage risk at sample, pair, and benchmark levels.

Analogy: The AI Scientist's result analysis and manuscript writing —
synthesizing all experimental results into quantitative, interpretable scores.
"""

from __future__ import annotations

from typing import Any

from ..core.agent import BaseAgent, AgentContext
from ..models.report import RiskReport, LeakageFinding
from ..models.graph import ScientificLeakageGraph
from ..tools.statistics import RiskScorer, SplitEvaluator


class RiskAgent(BaseAgent):
    """
    Quantifies leakage risk at multiple granularities.

    Produces:
    1. Per-finding risk scores
    2. Per-sample risk aggregation
    3. Overall benchmark contamination score
    4. Risk distribution and executive summary
    """

    def __init__(self, **kwargs):
        super().__init__(
            name="RiskAgent",
            description=(
                "You are a risk quantification specialist. Your job is to translate "
                "leakage findings into quantitative risk scores, assess which test samples "
                "are most at risk, and produce an overall benchmark contamination assessment."
            ),
            **kwargs,
        )
        self._scorer = RiskScorer()
        self._split_evaluator = SplitEvaluator()

    async def run(self, ctx: AgentContext, generate_summary: bool = True) -> RiskReport:
        """Phase 5: produce RiskReport."""
        findings: list[LeakageFinding] = ctx.metadata.get("all_findings", [])
        graph: ScientificLeakageGraph = ctx.leakage_graph
        schema = ctx.task_schema

        if schema is None:
            raise ValueError("TaskSchema required in context.")

        # 1. Score each finding
        for finding in findings:
            if finding.status == "confirmed":
                scored = self._scorer.score_finding(
                    leakage_type=finding.leakage_type,
                    evidence_strength=finding.confidence,
                    path_length=len(finding.train_samples) + 1,
                    entity_confidence=finding.confidence,
                )
                finding.risk_score = scored["risk_score"]
                finding.risk_level = scored["risk_level"]
            elif finding.status == "clean":
                finding.risk_score = 0.0
                finding.risk_level = "clean"
            else:
                finding.risk_level = "uncertain"

        # 2. Per-sample aggregation
        sample_risk: dict[str, list[LeakageFinding]] = {}
        for f in findings:
            if f.status == "confirmed" and f.test_sample != "multiple":
                sample_risk.setdefault(f.test_sample, []).append(f)

        high_risk_samples = []
        medium_risk_samples = []
        for sample, sample_findings in sample_risk.items():
            max_risk = max((sf.risk_score for sf in sample_findings), default=0.0)
            if max_risk >= self._scorer.high_threshold:
                high_risk_samples.append(sample)
            elif max_risk >= self._scorer.medium_threshold:
                medium_risk_samples.append(sample)

        # 3. Benchmark-level contamination score
        num_test = schema.num_test or len(set(f.test_sample for f in findings))
        contamination = self._scorer.benchmark_contamination_score(
            [{"test_sample": f.test_sample, "risk_level": f.risk_level, "risk_score": f.risk_score}
             for f in findings if f.status == "confirmed" and f.test_sample != "multiple"],
            num_test,
        )

        # 4. Distribution
        dist = self._scorer.risk_distribution(
            [{"risk_level": f.risk_level} for f in findings]
        )

        # 5. Leakage by type
        by_type: dict[str, int] = {}
        by_subtype: dict[str, int] = {}
        for f in findings:
            if f.status != "confirmed":
                continue
            by_type[f.leakage_type] = by_type.get(f.leakage_type, 0) + 1
            by_subtype[f.leakage_subtype] = by_subtype.get(f.leakage_subtype, 0) + 1

        # 6. Executive summary (via LLM if available)
        summary = ""
        if generate_summary and self.llm is not None:
            summary = await self._generate_summary(findings, contamination, dist, by_type)

        report = RiskReport(
            benchmark_name=ctx.metadata.get("benchmark_name", "unknown"),
            findings=findings,
            num_test_samples=num_test,
            num_test_with_leakage=len(sample_risk),
            benchmark_contamination_score=contamination,
            leakage_by_type=by_type,
            leakage_by_subtype=by_subtype,
            high_risk_samples=high_risk_samples,
            medium_risk_samples=medium_risk_samples,
            risk_distribution=dist,
            executive_summary=summary,
        )

        ctx.risk_report = report
        self._log_action("risk_report_ready", {
            "contamination_score": contamination,
            "high_risk": len(high_risk_samples),
            "total_findings": len(findings),
        })
        return report

    async def _generate_summary(
        self, findings: list[LeakageFinding], contamination: float,
        dist: dict, by_type: dict,
    ) -> str:
        """Generate an executive summary of the risk report."""
        prompt = f"""Summarize this benchmark audit:

Benchmark contamination score: {contamination:.1%}
Risk distribution: {dist}
Leakage by type: {by_type}
Total findings: {len(findings)}

Write a 3-4 sentence executive summary describing:
1. Overall contamination severity
2. Main leakage types found
3. Recommendation for next steps

Be direct and quantitative."""

        try:
            return await self._think(prompt)
        except Exception:
            return (
                f"Benchmark contamination score: {contamination:.1%}. "
                f"Found {len(findings)} leakage findings across {len(by_type)} types. "
                f"Main risks: {', '.join(f'{k}({v})' for k, v in sorted(by_type.items(), key=lambda x: -x[1])[:3])}."
            )
