"""
Scientific Leakage Graph — heterogeneous graph modelling leakage paths
through scientific entities, sources, contexts, and labels.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional
from dataclasses import dataclass, field

import networkx as nx


# ---------------------------------------------------------------------------
# Node & Edge types
# ---------------------------------------------------------------------------

class NodeType(str, Enum):
    RECORD = "record"
    ENZYME = "enzyme"
    SEQUENCE = "sequence"
    SUBSTRATE = "substrate"
    REACTION = "reaction"
    SOURCE = "source"
    ASSAY = "assay"
    LABEL = "label"


class EdgeType(str, Enum):
    # Structural edges
    HAS_SEQUENCE = "has_sequence"
    CATALYZES = "catalyzes"
    USES_SUBSTRATE = "uses_substrate"
    HAS_SOURCE = "has_source"
    HAS_ASSAY = "has_assay"
    HAS_LABEL = "has_label"

    # Equivalence edges (post-canonicalization)
    SAME_ENTITY = "same_entity"

    # Similarity / leakage edges
    SIMILAR_SEQUENCE = "similar_sequence"
    SIMILAR_REACTION = "similar_reaction"
    SAME_SOURCE = "same_source"
    SAME_CAMPAIGN = "same_campaign"
    LABEL_DERIVED_FROM = "label_derived_from"

    # Leakage path (train → test)
    LEAKAGE_PATH = "leakage_path"


# ---------------------------------------------------------------------------
# Graph components
# ---------------------------------------------------------------------------

@dataclass
class GraphNode:
    node_id: str
    node_type: NodeType
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge:
    source_id: str
    target_id: str
    edge_type: EdgeType
    weight: float = 1.0
    evidence: list[dict[str, Any]] = field(default_factory=list)
    # evidence: [{"tool": "...", "result": "...", "timestamp": "..."}]


# ---------------------------------------------------------------------------
# Leakage Graph
# ---------------------------------------------------------------------------

class ScientificLeakageGraph:
    """
    Heterogeneous graph capturing scientific entities, their relationships,
    and discovered leakage paths between train and test records.
    """

    def __init__(self) -> None:
        self._graph = nx.MultiDiGraph()
        self._train_nodes: set[str] = set()
        self._test_nodes: set[str] = set()

    # ---- builders ----

    def add_node(self, node: GraphNode) -> None:
        self._graph.add_node(node.node_id, node_type=node.node_type, **node.properties)

    def add_edge(self, edge: GraphEdge) -> None:
        self._graph.add_edge(
            edge.source_id, edge.target_id,
            key=edge.edge_type.value,
            edge_type=edge.edge_type,
            weight=edge.weight,
            evidence=edge.evidence,
        )

    def mark_split(self, record_id: str, split: str) -> None:
        if split == "train":
            self._train_nodes.add(record_id)
        elif split in ("val", "test"):
            self._test_nodes.add(record_id)

    # ---- queries ----

    def has_node(self, node_id: str) -> bool:
        return self._graph.has_node(node_id)

    def get_node(self, node_id: str) -> Optional[GraphNode]:
        if not self._graph.has_node(node_id):
            return None
        attrs = self._graph.nodes[node_id]
        return GraphNode(
            node_id=node_id,
            node_type=attrs.get("node_type", NodeType.RECORD),
            properties={k: v for k, v in attrs.items() if k != "node_type"},
        )

    def find_leakage_paths(
        self, max_length: int = 4, min_risk: float = 0.3
    ) -> list[dict[str, Any]]:
        """Find all paths from any train node to any test node."""
        paths = []
        for src in self._train_nodes:
            for tgt in self._test_nodes:
                try:
                    for path in nx.all_simple_paths(
                        self._graph, src, tgt, cutoff=max_length
                    ):
                        risk = self._score_path(path)
                        if risk >= min_risk:
                            paths.append({
                                "path": path,
                                "length": len(path),
                                "risk_score": risk,
                                "edges": self._path_edges(path),
                            })
                except nx.NetworkXNoPath:
                    continue
        paths.sort(key=lambda p: p["risk_score"], reverse=True)
        return paths

    def _score_path(self, path: list[str]) -> float:
        """Score a leakage path by edge weights and types."""
        if len(path) < 2:
            return 0.0
        total = 0.0
        edge_count = 0
        for i in range(len(path) - 1):
            edges = self._graph.get_edge_data(path[i], path[i + 1])
            if edges:
                for edge_data in edges.values():
                    w = edge_data.get("weight", 1.0)
                    # Boost: similarity edges contribute more to risk
                    etype = edge_data.get("edge_type")
                    if etype in (EdgeType.SIMILAR_SEQUENCE, EdgeType.SAME_SOURCE,
                                 EdgeType.SAME_CAMPAIGN, EdgeType.LABEL_DERIVED_FROM):
                        w *= 1.5
                    total += w
                    edge_count += 1
        return min(total / max(edge_count, 1), 1.0)

    def _path_edges(self, path: list[str]) -> list[dict[str, Any]]:
        result = []
        for i in range(len(path) - 1):
            edges = self._graph.get_edge_data(path[i], path[i + 1])
            if edges:
                for edge_data in edges.values():
                    result.append({
                        "source": path[i],
                        "target": path[i + 1],
                        "type": str(edge_data.get("edge_type", "")),
                        "weight": edge_data.get("weight", 1.0),
                    })
        return result

    # ---- stats ----

    @property
    def num_nodes(self) -> int:
        return self._graph.number_of_nodes()

    @property
    def num_edges(self) -> int:
        return self._graph.number_of_edges()

    @property
    def train_nodes(self) -> set[str]:
        return self._train_nodes

    @property
    def test_nodes(self) -> set[str]:
        return self._test_nodes

    def to_networkx(self) -> nx.MultiDiGraph:
        return self._graph.copy()
