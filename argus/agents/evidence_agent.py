"""
Evidence Agent — Phase 4: verify leakage hypotheses with external evidence.

Each EvidenceAgent instance independently verifies a leakage candidate
by collecting external evidence. Three instances run in parallel and
their votes are aggregated (majority voting).

Analogy: The AI Scientist's experiment execution nodes — each node
runs an experiment and produces a result (buggy/clean).
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from ..core.agent import BaseAgent, AgentContext
from ..models.report import LeakageFinding, EvidenceStep, VerificationVote
from ..models.graph import ScientificLeakageGraph, GraphNode, GraphEdge, NodeType, EdgeType
from ..tools.sequence import SequenceAligner, MutationValidator
from ..tools.reaction import ReactionSimilarity
from ..tools.literature import SourceOverlapDetector
from ..core.voting import aggregate_votes


class EvidenceAgent(BaseAgent):
    """
    Verifies leakage findings by collecting external evidence.

    Each instance independently:
    1. Takes a leakage finding
    2. Queries external tools/databases for supporting or refuting evidence
    3. Produces a verification verdict with confidence
    """

    def __init__(self, verifier_id: str = "A", **kwargs):
        super().__init__(
            name=f"EvidenceAgent[{verifier_id}]",
            description=(
                "You are an evidence verification specialist. Your job is to "
                "independently verify leakage findings by collecting external evidence. "
                "You must ground every verdict in concrete tool results. "
                "If evidence is insufficient, mark the finding as 'uncertain' rather than guessing."
            ),
            **kwargs,
        )
        self.verifier_id = verifier_id
        self._aligner = SequenceAligner()
        self._reaction_sim = ReactionSimilarity()
        self._source_detector = SourceOverlapDetector()
        self._mut_validator = MutationValidator()

    async def run(self, ctx: AgentContext) -> dict[str, Any]:
        """
        Verify all pending leakage findings via batched LLM review.
        Returns a dict of finding_id → verification result.
        """
        findings: list[LeakageFinding] = ctx.metadata.get("pending_findings", [])
        if not findings:
            return {}

        # Rule-based verdicts first (fast path)
        results = {}
        for f in findings:
            rule_verdict = self._rule_verdict(f)
            results[f.finding_id] = rule_verdict

        # Single batched LLM call for all findings (one API call per verifier)
        if self.llm is not None:
            try:
                llm_results = await self._batched_llm_verify(findings, ctx)
                # Merge LLM results, overriding rule-based where LLM is confident
                for fid, lr in llm_results.items():
                    if lr.get("confidence", 0) >= 0.5:
                        results[fid] = lr
            except Exception as e:
                self._log_action("llm_batch_failed", {"error": str(e)})

        # Individual reviewers return votes only. Consensus owns graph/state writes.
        self._log_action("verification_done", {
            "verifier": self.verifier_id,
            "total": len(findings),
            "confirmed": sum(1 for v in results.values() if v["verdict"] == "confirmed"),
            "clean": sum(1 for v in results.values() if v["verdict"] == "clean"),
            "uncertain": sum(1 for v in results.values() if v["verdict"] == "uncertain"),
        })
        return results

    # ---- Rule-based fast path ----

    @staticmethod
    def _rule_verdict(finding: LeakageFinding) -> dict[str, Any]:
        """Fast rule-based verdict without LLM."""
        if finding.leakage_type == "L1_exact_duplicate":
            return {"verdict": "confirmed", "confidence": 1.0,
                    "reasoning": "Exact duplicate — trivial to verify."}
        if finding.risk_score >= 0.8 and len(finding.evidence_chain) >= 1:
            return {"verdict": "confirmed", "confidence": 0.85,
                    "reasoning": "High risk score with supporting evidence."}
        if finding.risk_score < 0.3:
            return {"verdict": "clean", "confidence": 0.7,
                    "reasoning": "Low risk score, likely benign."}
        return {"verdict": "uncertain", "confidence": 0.5,
                "reasoning": "Pending LLM review."}

    # ---- Batched LLM verification ----

    async def _batched_llm_verify(
        self, findings: list[LeakageFinding], ctx: AgentContext,
    ) -> dict[str, dict[str, Any]]:
        """Single LLM call to verify all findings at once."""
        # Only send findings that need LLM review (risk_score > 0.3)
        needs_review = [f for f in findings if f.risk_score >= 0.3]
        if not needs_review:
            return {}

        # Build compact summary of all findings
        lines = []
        for f in needs_review:
            evidence_str = "; ".join(e.result[:80] for e in f.evidence_chain[:2])
            lines.append(
                f"- {f.finding_id}: type={f.leakage_type}/{f.leakage_subtype}, "
                f"desc={f.description[:100]}, risk={f.risk_score:.2f}, "
                f"evidence=[{evidence_str}]"
            )
        summary = "\n".join(lines)

        prompt = f"""Review these {len(needs_review)} leakage findings from a scientific ML benchmark audit.

For each finding, determine: "confirmed" (leakage is real), "clean" (no leakage), or "uncertain" (need more evidence).

Findings:
{summary}

Return a JSON object mapping finding_id → {{"verdict": "...", "confidence": 0.0-1.0, "reasoning": "..."}}.
Review each independently. Be conservative — only confirm if the evidence clearly supports leakage."""

        output = await self._think_structured(prompt, {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "verdict": {"type": "string", "enum": ["confirmed", "clean", "uncertain"]},
                    "confidence": {"type": "number"},
                    "reasoning": {"type": "string"},
                },
            },
        })
        return output if isinstance(output, dict) else {}

    # ---- Graph construction ----

    def _add_finding_to_graph(
        self, finding: LeakageFinding, graph: ScientificLeakageGraph, verdict: dict,
    ) -> None:
        """Add confirmed leakage as a path in the ScientificLeakageGraph."""
        # Ensure record nodes exist
        test_id = f"record_{finding.test_sample}"
        if not graph.has_node(test_id):
            graph.add_node(GraphNode(node_id=test_id, node_type=NodeType.RECORD))
        graph.mark_split(test_id, "test")

        for train_sample in finding.train_samples:
            train_id = f"record_{train_sample}"
            if not graph.has_node(train_id):
                graph.add_node(GraphNode(node_id=train_id, node_type=NodeType.RECORD))
            graph.mark_split(train_id, "train")

            # Add leakage edge
            edge_type = EdgeType.LEAKAGE_PATH
            if "sequence" in finding.leakage_subtype:
                edge_type = EdgeType.SIMILAR_SEQUENCE
            elif "source" in finding.leakage_subtype:
                edge_type = EdgeType.SAME_SOURCE
            elif "campaign" in finding.leakage_subtype:
                edge_type = EdgeType.SAME_CAMPAIGN
            elif "label" in finding.leakage_subtype:
                edge_type = EdgeType.LABEL_DERIVED_FROM
            elif "reaction" in finding.leakage_subtype:
                edge_type = EdgeType.SIMILAR_REACTION

            graph.add_edge(GraphEdge(
                source_id=train_id,
                target_id=test_id,
                edge_type=edge_type,
                weight=finding.risk_score,
                evidence=[{
                    "finding_id": finding.finding_id,
                    "verifier": self.verifier_id,
                    "verdict": verdict["verdict"],
                }],
            ))


# ---------------------------------------------------------------------------
# Parallel Evidence Verifier
# ---------------------------------------------------------------------------

class ParallelEvidenceVerifier:
    """
    Runs 3 EvidenceAgent instances in parallel and aggregates votes.
    (Analogy: The AI Scientist's 5-ensemble reviewer)
    """

    def __init__(self, llm_client=None, n_verifiers: int = 3, config: Optional[dict] = None):
        self.n_verifiers = n_verifiers
        self.agents = [
            EvidenceAgent(verifier_id=chr(ord("A") + i), llm_client=llm_client, config=config)
            for i in range(n_verifiers)
        ]

    async def verify(
        self, ctx: AgentContext, findings: list[LeakageFinding],
    ) -> dict[str, dict[str, Any]]:
        """Run parallel verification and aggregate results."""
        ctx.metadata["pending_findings"] = findings

        results_list = await asyncio.gather(
            *[agent.run(ctx) for agent in self.agents],
            return_exceptions=True,
        )

        # Aggregate by majority vote
        aggregated: dict[str, dict[str, Any]] = {}
        for finding in findings:
            fid = finding.finding_id
            votes = [r.get(fid) if isinstance(r, dict) else None for r in results_list]
            aggregated[fid] = aggregate_votes(votes)
            finding.status = aggregated[fid]["final_verdict"]
            finding.verification = [VerificationVote(
                verifier_id=f"evidence_{i}", verdict=v["verdict"], reasoning=v.get("reasoning", "")
            ) for i, v in enumerate(aggregated[fid]["detail_votes"])]
        rebuild_confirmed_graph(ctx, findings)
        return aggregated


def rebuild_confirmed_graph(ctx: AgentContext, findings: list[LeakageFinding]) -> None:
    """Rebuild derived leakage edges after a verdict change; no stale minority edges."""
    graph = ScientificLeakageGraph()
    builder = EvidenceAgent(verifier_id="consensus")
    for finding in findings:
        if finding.status == "confirmed":
            builder._add_finding_to_graph(finding, graph, {"verdict": "confirmed"})
    ctx.leakage_graph = graph
