"""Tests for the new paper experiment engineering."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from argus.core.contracts import AgentTrace as CoreAgentTrace
from argus.core.contracts import EvidenceContract as CoreEvidenceContract
from argus.core.orchestrator import ArgusPipeline
from argus_experiments import AgentTrace as ExperimentAgentTrace
from argus_experiments import EvidenceContract as ExperimentEvidenceContract
from argus_experiments.case_agents import CaseAgentStep, write_case_agent_artifacts
from argus_experiments.case_study import audit_csv_case_study
from argus_experiments.pipeline import ExperimentConfig, run_synthetic_experiment
from argus_experiments.synthetic import SyntheticBenchmarkConfig, generate_synthetic_benchmark


def test_experiments_reuse_core_agent_contracts() -> None:
    assert ExperimentAgentTrace is CoreAgentTrace
    assert ExperimentEvidenceContract is CoreEvidenceContract


def test_core_pipeline_exposes_four_top_level_agents() -> None:
    pipeline = ArgusPipeline(config={"llm": {"provider": "mock"}})
    assert [
        pipeline.evidence_reconstruction_agent.name,
        pipeline.dependency_analysis_agent.name,
        pipeline.evidence_critic_agent.name,
        pipeline.benchmark_repair_agent.name,
    ] == [
        "EvidenceReconstructionAgent",
        "DependencyAnalysisAgent",
        "EvidenceCriticAgent",
        "BenchmarkRepairAgent",
    ]


def test_generate_synthetic_benchmark(tmp_path: Path) -> None:
    result = generate_synthetic_benchmark(
        tmp_path,
        SyntheticBenchmarkConfig(n_records=120, train_ratio=0.75, seed=7),
    )
    df = result["dataset"]
    gold = result["gold"]
    assert len(df) == 120
    assert (df["split"] == "train").sum() == 90
    assert (df["split"] == "test").sum() == 30
    assert len(gold) > 0
    assert result["dataset_path"].exists()
    assert result["gold_path"].exists()


def test_run_synthetic_experiment(tmp_path: Path) -> None:
    report = run_synthetic_experiment(
        ExperimentConfig(
            output_dir=str(tmp_path),
            n_records=160,
            train_ratio=0.75,
            seed=11,
            max_train_matches_per_test_type=2,
        )
    )
    assert Path(report["artifacts"]["detection_summary"]).exists()
    assert Path(report["artifacts"]["repair_summary"]).exists()
    assert report["best_detection"]["f1"] >= 0.5
    assert report["best_repair"]["leakage_reduction"] >= 0.0


def test_write_case_agent_artifacts(tmp_path: Path) -> None:
    artifact = tmp_path / "summary.csv"
    artifact.write_text("metric,value\nrecords,2\n", encoding="utf-8")

    paths = write_case_agent_artifacts(
        benchmark_name="ToyBenchmark",
        output_dir=tmp_path,
        steps=[
            CaseAgentStep(
                agent="ToyAgent",
                action="write_summary",
                consumes=["toy_input"],
                produces=["toy_summary"],
                guarantees=["Toy summary is recorded."],
                artifacts={"summary": artifact},
                metrics={"records": 2},
            )
        ],
    )

    assert Path(paths["agent_contracts"]).exists()
    assert Path(paths["agent_outputs"]).exists()
    assert Path(paths["agent_trace"]).exists()

    contracts = json.loads(Path(paths["agent_contracts"]).read_text(encoding="utf-8"))
    assert contracts[0]["agent"] == "ToyAgent"
    assert contracts[0]["backend"] == "deterministic"

    trace_rows = [
        json.loads(line)
        for line in Path(paths["agent_trace"]).read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert trace_rows[0]["agent"] == "ToyAgent"
    assert trace_rows[0]["status"] == "completed"


def test_csv_case_study_writes_agent_trace(tmp_path: Path) -> None:
    dataset = tmp_path / "toy_argus.csv"
    pd.DataFrame(
        {
            "record_id": ["R1", "R2", "R3", "R4"],
            "split": ["train", "train", "test", "test"],
            "enzyme_id": ["E1", "E2", "E1", "E4"],
            "substrate_id": ["S1", "S2", "S1", "S4"],
            "reaction_id": ["RX1", "RX2", "RX1", "RX4"],
            "sequence_cluster": ["C1", "C2", "C1", "C4"],
            "source_doi": ["10/toy1", "10/toy2", "10/toy1", "10/toy4"],
            "campaign_id": ["A1", "A2", "A1", "A4"],
            "assay_id": ["PH7", "PH8", "PH7", "PH9"],
            "label_pipeline_id": ["P1", "P2", "P1", "P4"],
            "log_kcat": [1.0, 2.0, 1.1, 3.0],
        }
    ).to_csv(dataset, index=False)

    output_dir = tmp_path / "case"
    report = audit_csv_case_study(
        dataset_path=dataset,
        output_dir=output_dir,
        benchmark_name="ToyBenchmark",
        max_train_matches_per_test_type=2,
    )

    assert Path(report["artifacts"]["agent_contracts"]).exists()
    assert Path(report["artifacts"]["agent_outputs"]).exists()
    assert Path(report["artifacts"]["agent_trace"]).exists()
    assert report["argus_findings"] > 0

    contracts = json.loads(Path(report["artifacts"]["agent_contracts"]).read_text(encoding="utf-8"))
    assert [item["agent"] for item in contracts] == [
        "EvidenceReconstructionAgent",
        "DependencyAnalysisAgent",
        "EvidenceCriticAgent",
        "BenchmarkRepairAgent",
    ]

    trace_rows = [
        json.loads(line)
        for line in Path(report["artifacts"]["agent_trace"]).read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert {row["agent"] for row in trace_rows} == {
        "EvidenceReconstructionAgent",
        "DependencyAnalysisAgent",
        "EvidenceCriticAgent",
        "BenchmarkRepairAgent",
    }
    assert all("tool" in row["detail"] for row in trace_rows)

    workflow_report = json.loads(
        Path(report["artifacts"]["agent_workflow_report"]).read_text(encoding="utf-8")
    )
    assert workflow_report["agent_count"] == 4
    assert workflow_report["tool_count"] == 6
