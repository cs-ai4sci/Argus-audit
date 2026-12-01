"""
Tests for Argus core components.
"""

import pandas as pd
import tempfile
import asyncio
from pathlib import Path

from argus.models.schema import TaskSchema, FieldSchema, FieldRole, EntityRegistry, EntityRecord
from argus.models.graph import ScientificLeakageGraph, GraphNode, GraphEdge, NodeType, EdgeType
from argus.models.report import LeakageFinding, RiskReport, EvidenceStep
from argus.tools.sequence import SequenceAligner, MutationValidator
from argus.tools.reaction import ReactionSimilarity, SubstrateNormalizer
from argus.tools.literature import SourceOverlapDetector
from argus.tools.statistics import RiskScorer
from argus.search.nodes import AuditNode, NodeStatus, NodeType as SearchNodeType
from argus.search.tree import AuditTreeSearch, AuditTreeConfig
from argus.llm.client import MockClient
from argus.core.contracts import AgentOutput, EvidenceContract
from argus.core.workflow import AgentWorkflow


# ---------------------------------------------------------------------------
# Data model tests
# ---------------------------------------------------------------------------

class ToyContractAgent:
    name = "ToyContractAgent"
    contract = EvidenceContract(
        agent=name,
        consumes=["toy_input"],
        produces=["toy_output"],
        guarantees=["Toy output is deterministic."],
    )

    def run(self, agent_input: dict):
        return AgentOutput(
            agent=self.name,
            status="completed",
            produced={"value": agent_input["value"] + 1},
            contract=self.contract,
        )


class TestAgentWorkflow:
    def test_run_contract_agent(self):
        workflow = AgentWorkflow("toy_workflow", [ToyContractAgent()])
        run = workflow.run({"value": 1})
        assert run.name == "toy_workflow"
        assert run.status == "completed"
        assert run.contracts[0].agent == "ToyContractAgent"
        assert run.outputs[0].produced["value"] == 2


class TestTaskSchema:
    def test_create_schema(self):
        schema = TaskSchema(
            task_type="enzyme_kinetic_parameter_prediction",
            fields=[
                FieldSchema(name="sequence", dtype="string", role=FieldRole.ENTITY, entity_type="enzyme"),
                FieldSchema(name="kcat_value", dtype="float64", role=FieldRole.LABEL),
            ],
            num_train=300,
            num_test=100,
        )
        assert schema.task_type == "enzyme_kinetic_parameter_prediction"
        assert len(schema.fields) == 2
        assert schema.num_train == 300

    def test_entity_registry(self):
        reg = EntityRegistry()
        rec = EntityRecord(
            entity_id="enzyme_abc",
            entity_type="enzyme",
            canonical_name="test_enzyme",
            aliases=["alt_name"],
            dataset_indices=[0, 1, 2],
        )
        reg.add(rec)
        assert reg.get("enzyme", "enzyme_abc") is not None
        assert len(reg.list_by_type("enzyme")) == 1
        assert "enzyme" in reg.entity_types


# ---------------------------------------------------------------------------
# Graph tests
# ---------------------------------------------------------------------------

class TestLeakageGraph:
    def test_add_nodes_and_edges(self):
        g = ScientificLeakageGraph()
        g.add_node(GraphNode("train_1", NodeType.RECORD))
        g.add_node(GraphNode("test_1", NodeType.RECORD))
        g.mark_split("train_1", "train")
        g.mark_split("test_1", "test")

        g.add_edge(GraphEdge("train_1", "test_1", EdgeType.SIMILAR_SEQUENCE, weight=0.85))

        assert g.num_nodes == 2
        assert g.num_edges == 1

    def test_find_leakage_paths(self):
        g = ScientificLeakageGraph()
        g.add_node(GraphNode("train_1", NodeType.RECORD))
        g.add_node(GraphNode("test_1", NodeType.RECORD))
        g.mark_split("train_1", "train")
        g.mark_split("test_1", "test")
        g.add_edge(GraphEdge("train_1", "test_1", EdgeType.SIMILAR_SEQUENCE, weight=0.9))

        paths = g.find_leakage_paths(max_length=3)
        assert len(paths) == 1
        assert paths[0]["risk_score"] > 0


# ---------------------------------------------------------------------------
# Tool tests
# ---------------------------------------------------------------------------

class TestSequenceAligner:
    def test_identical_sequences(self):
        aligner = SequenceAligner()
        result = aligner.compute_identity("MKTAEL", "MKTAEL")
        assert result["identity"] > 0.99

    def test_different_sequences(self):
        aligner = SequenceAligner()
        result = aligner.compute_identity("MKTAEL" * 10, "XXXXXX" * 10)
        assert result["identity"] < 0.5

    def test_homology_check(self):
        aligner = SequenceAligner(identity_threshold=0.5)
        # Two similar sequences
        seq1 = "MKTAEL" * 20
        seq2 = "MKTAEL" * 19 + "MKTAEM"
        # They should be highly similar
        result = aligner.compute_identity(seq1, seq2)
        assert result["identity"] >= 0.5


class TestMutationValidator:
    def test_parse_single_point(self):
        result = MutationValidator.parse_mutation("A55V")
        assert result["type"] == "single_point"
        assert result["position"] == 55
        assert result["wt_residue"] == "A"
        assert result["mut_residue"] == "V"

    def test_validate_correct_mutation(self):
        result = MutationValidator.validate("M1K", "MKTAEL")
        assert result["valid"] is True

    def test_validate_incorrect_mutation(self):
        result = MutationValidator.validate("A1K", "MKTAEL")
        assert result["valid"] is False


class TestSourceOverlapDetector:
    def test_normalize_doi(self):
        detector = SourceOverlapDetector()
        assert detector.normalize_doi("10.1234/test") == "10.1234/test"
        assert detector.normalize_doi("https://doi.org/10.1234/test") == "10.1234/test"

    def test_detect_overlap(self):
        detector = SourceOverlapDetector()
        result = detector.detect_overlap(
            ["10.1234/a", "10.1234/b"],
            ["10.1234/a", "10.1234/c"],
        )
        assert result["overlapping_sources"] == 1
        assert "10.1234/a" in result["overlapping_dois"]


class TestRiskScorer:
    def test_score_finding(self):
        scorer = RiskScorer()
        result = scorer.score_finding(
            leakage_type="L3_homology",
            evidence_strength=0.9,
            path_length=2,
            entity_confidence=0.85,
        )
        assert 0 <= result["risk_score"] <= 1.0
        assert result["risk_level"] in ("high", "medium", "low")

    def test_benchmark_contamination(self):
        scorer = RiskScorer()
        findings = [
            {"test_sample": "t1", "risk_level": "high"},
            {"test_sample": "t2", "risk_level": "low"},
            {"test_sample": "t1", "risk_level": "medium"},
        ]
        score = scorer.benchmark_contamination_score(findings, 3)
        assert 0 <= score <= 1.0


# ---------------------------------------------------------------------------
# Audit Tree Search tests
# ---------------------------------------------------------------------------

class TestAuditTreeSearch:
    def test_create_tree(self):
        tree = AuditTreeSearch()
        tree.add_root()
        assert tree.num_nodes == 1

    def test_add_and_select_nodes(self):
        config = AuditTreeConfig(max_parallel_nodes=3)
        tree = AuditTreeSearch(config)

        n1 = AuditNode(
            node_id="n1", node_type=SearchNodeType.SEQUENCE,
            status=NodeStatus.UNCERTAIN, risk_score=0.8, stage=1, depth=1,
        )
        n2 = AuditNode(
            node_id="n2", node_type=SearchNodeType.SOURCE,
            status=NodeStatus.CONFIRMED, risk_score=0.6, stage=1, depth=1,
        )
        tree.add_node(n1)
        tree.add_node(n2)

        selected = tree.select_nodes(2)
        assert len(selected) > 0

    def test_stage_advance(self):
        tree = AuditTreeSearch()
        assert tree.current_stage == 1
        tree.advance_stage()
        assert tree.current_stage == 2

    def test_stage_stats(self):
        tree = AuditTreeSearch()
        tree.add_node(AuditNode(
            node_id="n1", node_type=SearchNodeType.SEQUENCE,
            status=NodeStatus.CONFIRMED, stage=1, depth=1,
        ))
        tree.add_node(AuditNode(
            node_id="n2", node_type=SearchNodeType.SEQUENCE,
            status=NodeStatus.CLEAN, stage=1, depth=1,
        ))
        stats = tree.stage_stats()
        assert stats["stage_1"]["confirmed"] == 1
        assert stats["stage_1"]["clean"] == 1


# ---------------------------------------------------------------------------
# LLM client tests
# ---------------------------------------------------------------------------

class TestMockClient:
    async def test_complete(self):
        client = MockClient(responses=["Hello from mock!"])
        result = await client.complete([{"role": "user", "content": "Hi"}])
        assert result == "Hello from mock!"
        assert len(client.calls) == 1


# ---------------------------------------------------------------------------
# Integration: full pipeline with mock LLM
# ---------------------------------------------------------------------------

class TestPipelineIntegration:
    async def test_run_pipeline(self):
        """Test the full pipeline with a tiny synthetic dataset."""
        import tempfile, os

        # Create a minimal dataset
        df = pd.DataFrame({
            "record_id": [f"R{i:04d}" for i in range(20)],
            "uniprot_id": [f"P{10000 + i % 3:05d}" for i in range(20)],
            "sequence": ["MKTA" + "A" * 20 for _ in range(20)],
            "ec_number": [f"1.1.{i % 3}" for i in range(20)],
            "substrate_name": ["glucose", "fructose", "ATP", "NADH", "pyruvate"] * 4,
            "ph": [7.0] * 20,
            "temperature": [30] * 20,
            "kcat_value": [float(i) for i in range(20)],
            "reference_doi": [f"10.1234/paper_{i % 2}" for i in range(20)],
            "split": ["train"] * 14 + ["test"] * 6,
        })

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            df.to_csv(f.name, index=False)
            dataset_path = f.name

        try:
            from argus.core.orchestrator import ArgusPipeline

            pipeline = ArgusPipeline(config={"llm": {"provider": "mock"}})
            report = await pipeline.run(dataset_path, benchmark_name="test_benchmark")

            assert report is not None
            assert report.benchmark_name == "test_benchmark"
            assert report.task_schema is not None
            assert report.risk_report is not None
            print(f"\nPipeline test passed! Contamination score: {report.risk_report.benchmark_contamination_score}")
            print(f"Findings: {len(report.risk_report.findings)}")
        finally:
            os.unlink(dataset_path)
