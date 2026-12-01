"""
Audit tree node types — each node is a single leakage investigation.

Analogy: The AI Scientist's experiment nodes (regular, hyperparameter,
ablation, replication, aggregation).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class NodeStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    CONFIRMED = "confirmed"    # leakage confirmed
    CLEAN = "clean"           # confirmed clean
    UNCERTAIN = "uncertain"   # insufficient evidence
    ERROR = "error"           # execution error


class NodeType(str, Enum):
    """Types of audit nodes, mirroring leakage categories."""
    DUPLICATE = "duplicate"        # exact/near-duplicate check
    SEQUENCE = "sequence"           # sequence homology check
    REACTION = "reaction"           # reaction similarity check
    SOURCE = "source"               # source provenance check
    ASSAY = "assay"                 # assay context check
    LABEL = "label"                 # label construction check
    CAMPAIGN = "campaign"           # experimental campaign check
    TRANSITIVE = "transitive"       # multi-hop transitive closure
    VERIFICATION = "verification"   # cross-verify existing finding
    DEBUG = "debug"                 # re-investigate uncertain finding


@dataclass
class AuditNode:
    """
    A single node in the audit tree.

    Lifecycle:
    PENDING → RUNNING → CONFIRMED / CLEAN / UNCERTAIN / ERROR

    On ERROR: a DebugNode is created as a child to re-investigate.
    On UNCERTAIN: a DebugNode or deeper dive node may be created.
    On CONFIRMED: may spawn VerificationNodes for cross-validation.
    On CLEAN: terminal (no further expansion).
    """

    node_id: str
    node_type: NodeType
    description: str = ""

    # Investigation target
    test_sample: str = ""
    train_samples: list[str] = field(default_factory=list)
    entity_type: str = ""           # enzyme, substrate, reaction, etc.

    # Hypothesis
    hypothesis: str = ""            # what we suspect
    evidence_required: list[str] = field(default_factory=list)

    # Execution
    status: NodeStatus = NodeStatus.PENDING
    priority: float = 0.0           # best-first priority score
    risk_score: float = 0.0         # computed after execution
    confidence: float = 0.0

    # Results
    evidence_collected: list[dict[str, Any]] = field(default_factory=list)
    error_message: str = ""
    finding_id: str = ""            # linked LeakageFinding ID

    # Tree structure
    parent_id: Optional[str] = None
    children_ids: list[str] = field(default_factory=list)
    depth: int = 0
    stage: int = 1                   # 1-4, which audit stage this belongs to

    def is_terminal(self) -> bool:
        return self.status in (NodeStatus.CONFIRMED, NodeStatus.CLEAN)

    def is_expandable(self) -> bool:
        return self.status in (NodeStatus.CONFIRMED, NodeStatus.UNCERTAIN)

    def summary(self) -> str:
        return (
            f"[{self.node_type.value}] {self.status.value} "
            f"risk={self.risk_score:.2f} priority={self.priority:.2f} "
            f"depth={self.depth} stage={self.stage}"
        )


# ---------------------------------------------------------------------------
# Node factory
# ---------------------------------------------------------------------------

def make_sequence_node(
    test_sample: str, train_samples: list[str], hypothesis: str,
    stage: int = 1, parent_id: Optional[str] = None, depth: int = 0,
) -> AuditNode:
    return AuditNode(
        node_id=f"seq_{test_sample}_{len(train_samples)}",
        node_type=NodeType.SEQUENCE,
        description=f"Sequence homology check: {test_sample} vs {len(train_samples)} train",
        test_sample=test_sample,
        train_samples=train_samples,
        entity_type="enzyme",
        hypothesis=hypothesis,
        evidence_required=["sequence_alignment", "identity_threshold"],
        parent_id=parent_id,
        depth=depth,
        stage=stage,
    )


def make_source_node(
    test_sample: str, train_samples: list[str], hypothesis: str,
    stage: int = 1, parent_id: Optional[str] = None, depth: int = 0,
) -> AuditNode:
    return AuditNode(
        node_id=f"src_{test_sample}_{len(train_samples)}",
        node_type=NodeType.SOURCE,
        description=f"Source overlap check: {test_sample} vs {len(train_samples)} train",
        test_sample=test_sample,
        train_samples=train_samples,
        entity_type="source",
        hypothesis=hypothesis,
        evidence_required=["doi_normalization", "overlap_check"],
        parent_id=parent_id,
        depth=depth,
        stage=stage,
    )


def make_verification_node(
    parent_node: AuditNode,
) -> AuditNode:
    return AuditNode(
        node_id=f"verify_{parent_node.node_id}",
        node_type=NodeType.VERIFICATION,
        description=f"Cross-verify: {parent_node.description}",
        test_sample=parent_node.test_sample,
        train_samples=parent_node.train_samples,
        entity_type=parent_node.entity_type,
        hypothesis=f"Verify: {parent_node.hypothesis}",
        evidence_required=["independent_review"],
        parent_id=parent_node.node_id,
        depth=parent_node.depth + 1,
        stage=parent_node.stage,
    )


def make_debug_node(
    parent_node: AuditNode, error_message: str,
) -> AuditNode:
    return AuditNode(
        node_id=f"debug_{parent_node.node_id}",
        node_type=NodeType.DEBUG,
        description=f"Debug: {error_message[:80]}",
        test_sample=parent_node.test_sample,
        train_samples=parent_node.train_samples,
        entity_type=parent_node.entity_type,
        hypothesis=parent_node.hypothesis,
        evidence_required=parent_node.evidence_required,
        parent_id=parent_node.node_id,
        depth=parent_node.depth + 1,
        stage=parent_node.stage,
    )
