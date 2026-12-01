"""
Audit Tree Search — Best-First Tree Search for leakage exploration.

Core innovation adapted from The AI Scientist's agentic tree search:
- 4-stage progression (Direct Scan → Relational Exploration → Systemic Risk → Repair Verify)
- Best-first node selection based on Risk-Aware Scoring
- Parallel node expansion
- Cross-stage best-node promotion

Analogy: The AI Scientist's agentic tree search, but instead of exploring
ML experiment space, it explores leakage hypothesis space.
"""

from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass, field
from typing import Any, Optional

from .nodes import AuditNode, NodeStatus, NodeType, make_verification_node, make_debug_node
from ..models.report import LeakageFinding

logger = logging.getLogger(__name__)


@dataclass
class AuditTreeConfig:
    """Configuration for the audit tree search."""
    max_parallel_nodes: int = 8
    max_tree_depth: int = 5
    nodes_per_stage: int = 30
    best_first_exploration_ratio: float = 0.3  # p_buggy → prioritize uncertain
    risk_alpha: float = 0.5   # weight for risk score
    uncertainty_beta: float = 0.3   # weight for uncertainty
    impact_gamma: float = 0.2  # weight for impact


class AuditTreeSearch:
    """
    Best-First Tree Search for systematic leakage exploration.

    The tree evolves through 4 stages:
    Stage 1 — Direct Leakage Scan: exact duplicates, trivial overlaps
    Stage 2 — Relational Leakage Exploration: entity similarity, source overlap
    Stage 3 — Systemic Risk Assessment: multi-hop paths, transitive closure
    Stage 4 — Repair Verification: validate repaired splits
    """

    def __init__(self, config: Optional[AuditTreeConfig] = None) -> None:
        self.config = config or AuditTreeConfig()
        self.nodes: dict[str, AuditNode] = {}
        self._root_id: Optional[str] = None
        self._current_stage: int = 1
        self._node_counter: int = 0

    # ---- Tree management ----

    def add_root(self, description: str = "Dataset Split Audit") -> str:
        node = AuditNode(
            node_id="root",
            node_type=NodeType.DUPLICATE,
            description=description,
            depth=0,
            stage=0,
        )
        self.nodes[node.node_id] = node
        self._root_id = node.node_id
        return node.node_id

    def add_node(self, node: AuditNode) -> str:
        self._node_counter += 1
        if not node.node_id:
            node.node_id = f"node_{self._node_counter:06d}"
        self.nodes[node.node_id] = node
        if node.parent_id and node.parent_id in self.nodes:
            self.nodes[node.parent_id].children_ids.append(node.node_id)
        return node.node_id

    # ---- Priority scoring ----

    def compute_priority(self, node: AuditNode) -> float:
        """
        Risk-Aware Scoring Function.

        Priority = α × RiskScore + β × UncertaintyScore + γ × ImpactScore

        Where:
        - RiskScore: prior risk based on node type and entity type
        - UncertaintyScore: 1.0 for UNCERTAIN/ERROR, 0.2 for CONFIRMED, 0.1 for CLEAN
        - ImpactScore: estimated impact on benchmark conclusions
        """
        cfg = self.config

        # Risk score by node type
        type_risk = {
            NodeType.SEQUENCE: 0.75,
            NodeType.REACTION: 0.6,
            NodeType.SOURCE: 0.55,
            NodeType.ASSAY: 0.5,
            NodeType.LABEL: 0.9,
            NodeType.CAMPAIGN: 0.85,
            NodeType.DUPLICATE: 0.95,
            NodeType.TRANSITIVE: 0.7,
            NodeType.VERIFICATION: 0.3,
            NodeType.DEBUG: 0.4,
        }
        risk = type_risk.get(node.node_type, 0.5)

        # Uncertainty: prioritize uncertain nodes
        if node.status == NodeStatus.UNCERTAIN:
            uncertainty = 1.0
        elif node.status == NodeStatus.ERROR:
            uncertainty = 0.9
        elif node.status == NodeStatus.PENDING:
            uncertainty = 0.8
        elif node.status == NodeStatus.CONFIRMED:
            uncertainty = 0.2
        else:
            uncertainty = 0.1

        # Impact: more train samples → higher potential impact
        impact = min(len(node.train_samples) / 10.0, 1.0) if node.train_samples else 0.5
        # Depth bonus: deeper nodes may reveal systemic issues
        depth_bonus = min(node.depth / 5.0, 0.3)

        priority = (
            cfg.risk_alpha * risk
            + cfg.uncertainty_beta * uncertainty
            + cfg.impact_gamma * impact
            + 0.1 * depth_bonus
        )
        return round(priority, 4)

    # ---- Best-First Selection ----

    def select_nodes(self, k: int) -> list[AuditNode]:
        """
        Select k nodes to expand using best-first with exploration.
        With probability p_buggy, select an UNCERTAIN/ERROR node.
        Otherwise, select the highest-priority expandable node.
        """
        expandable = [
            n for n in self.nodes.values()
            if n.is_expandable() and n.stage == self._current_stage
            and n.depth < self.config.max_tree_depth
        ]
        if not expandable:
            return []

        # Separate uncertain/error from clean/confirmed
        uncertain_nodes = [n for n in expandable if n.status in (NodeStatus.UNCERTAIN, NodeStatus.ERROR)]
        confident_nodes = [n for n in expandable if n.status == NodeStatus.CONFIRMED]

        # Compute priorities
        for n in expandable:
            n.priority = self.compute_priority(n)

        selected: list[AuditNode] = []
        for _ in range(min(k, len(expandable))):
            if uncertain_nodes and random.random() < self.config.best_first_exploration_ratio:
                pick = max(uncertain_nodes, key=lambda n: n.priority)
                uncertain_nodes.remove(pick)
            elif confident_nodes:
                pick = max(confident_nodes, key=lambda n: n.priority)
                confident_nodes.remove(pick)
            elif uncertain_nodes:
                pick = max(uncertain_nodes, key=lambda n: n.priority)
                uncertain_nodes.remove(pick)
            else:
                break
            if pick not in selected:
                selected.append(pick)

        return selected

    # ---- Stage management ----

    def advance_stage(self) -> bool:
        """Advance to the next audit stage. Returns False if already at stage 4."""
        if self._current_stage >= 4:
            return False
        self._current_stage += 1

        # Promote best leaf nodes from previous stage to be roots for next stage
        prev_stage_nodes = [
            n for n in self.nodes.values()
            if n.stage == self._current_stage - 1 and n.is_terminal()
        ]
        if prev_stage_nodes:
            # Pick the top confirmed nodes by risk score
            confirmed = [n for n in prev_stage_nodes if n.status == NodeStatus.CONFIRMED]
            confirmed.sort(key=lambda n: n.risk_score, reverse=True)
            for best in confirmed[:3]:
                best.stage = self._current_stage  # carry forward

        logger.info(f"Audit tree advanced to stage {self._current_stage}")
        return True

    # ---- Stage-specific seeding ----

    def seed_stage_1(self, train_samples: list[str], test_samples: list[str]) -> list[str]:
        """Seed Stage 1 with direct leakage checks for all test samples."""
        node_ids = []
        for ts in test_samples[:self.config.nodes_per_stage]:
            node = AuditNode(
                node_id=f"stage1_{ts}",
                node_type=NodeType.DUPLICATE,
                description=f"Direct leakage scan for test sample {ts}",
                test_sample=str(ts),
                train_samples=[str(t) for t in train_samples[:20]],  # batch for efficiency
                hypothesis=f"Test sample {ts} may have exact/near-duplicate in train set",
                evidence_required=["exact_match", "near_duplicate"],
                stage=1,
                depth=1,
            )
            node_ids.append(self.add_node(node))
        return node_ids

    def seed_stage_2(self, stage1_findings: list[AuditNode]) -> list[str]:
        """Seed Stage 2 with relational checks based on Stage 1 confirmed findings."""
        node_ids = []
        confirmed = [n for n in stage1_findings if n.status == NodeStatus.CONFIRMED]
        for parent in confirmed[:self.config.nodes_per_stage]:
            # Expand to sequence similarity
            seq_node = AuditNode(
                node_id=f"stage2_seq_{parent.test_sample}",
                node_type=NodeType.SEQUENCE,
                description=f"Sequence similarity exploration for {parent.test_sample}",
                test_sample=parent.test_sample,
                train_samples=parent.train_samples,
                hypothesis=f"Leakage may extend via sequence homology beyond exact matches",
                evidence_required=["sequence_alignment", "homology_check"],
                parent_id=parent.node_id,
                stage=2,
                depth=parent.depth + 1,
            )
            node_ids.append(self.add_node(seq_node))

            # Expand to source overlap
            src_node = AuditNode(
                node_id=f"stage2_src_{parent.test_sample}",
                node_type=NodeType.SOURCE,
                description=f"Source overlap exploration for {parent.test_sample}",
                test_sample=parent.test_sample,
                train_samples=parent.train_samples,
                hypothesis=f"Leakage may originate from shared data provenance",
                evidence_required=["source_normalization", "overlap_check"],
                parent_id=parent.node_id,
                stage=2,
                depth=parent.depth + 1,
            )
            node_ids.append(self.add_node(src_node))

        return node_ids

    def seed_stage_3(self, stage2_findings: list[AuditNode]) -> list[str]:
        """Seed Stage 3 with multi-hop transitive closure checks."""
        node_ids = []
        confirmed = [n for n in stage2_findings if n.status == NodeStatus.CONFIRMED]
        if confirmed and len(confirmed) >= 2:
            # Create transitive node connecting multiple confirmed findings
            trans_node = AuditNode(
                node_id=f"stage3_transitive",
                node_type=NodeType.TRANSITIVE,
                description="Multi-hop leakage path analysis",
                hypothesis="Multiple confirmed leakage paths may form a systemic contamination network",
                evidence_required=["path_enumeration", "transitive_closure"],
                stage=3,
                depth=3,
            )
            node_ids.append(self.add_node(trans_node))

        return node_ids

    # ---- Stats ----

    @property
    def current_stage(self) -> int:
        return self._current_stage

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    def stage_stats(self) -> dict[str, Any]:
        """Statistics for each stage."""
        stats = {}
        for stage in range(1, 5):
            snodes = [n for n in self.nodes.values() if n.stage == stage]
            stats[f"stage_{stage}"] = {
                "total": len(snodes),
                "confirmed": sum(1 for n in snodes if n.status == NodeStatus.CONFIRMED),
                "clean": sum(1 for n in snodes if n.status == NodeStatus.CLEAN),
                "uncertain": sum(1 for n in snodes if n.status == NodeStatus.UNCERTAIN),
                "error": sum(1 for n in snodes if n.status == NodeStatus.ERROR),
                "pending": sum(1 for n in snodes if n.status == NodeStatus.PENDING),
            }
        return stats

    def to_findings(self) -> list[LeakageFinding]:
        """Convert confirmed audit nodes to LeakageFinding objects."""
        findings = []
        for node in self.nodes.values():
            if node.status == NodeStatus.CONFIRMED and node.test_sample:
                findings.append(LeakageFinding(
                    finding_id=node.node_id,
                    test_sample=node.test_sample,
                    train_samples=node.train_samples,
                    leakage_type=self._map_node_type_to_leakage(node.node_type),
                    leakage_subtype=node.node_type.value,
                    description=node.description,
                    risk_score=node.risk_score,
                    confidence=node.confidence,
                ))
        return findings

    @staticmethod
    def _map_node_type_to_leakage(ntype: NodeType) -> str:
        mapping = {
            NodeType.DUPLICATE: "L1_exact_duplicate",
            NodeType.SEQUENCE: "L3_homology",
            NodeType.REACTION: "L2_near_duplicate",
            NodeType.SOURCE: "L7_literature",
            NodeType.ASSAY: "L6_assay",
            NodeType.LABEL: "L5_label",
            NodeType.CAMPAIGN: "L4_campaign",
            NodeType.TRANSITIVE: "L3_homology",
        }
        return mapping.get(ntype, "L2_near_duplicate")
