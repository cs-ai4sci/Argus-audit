"""Tests for held-out benchmark adaptation experiment scaffolding."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from argus_experiments.adaptation import (
    AdaptationConfig,
    build_default_adaptation_agents,
    run_adaptation_experiment,
)


def test_run_mpek_adaptation_experiment(tmp_path: Path) -> None:
    raw_dir = tmp_path / "mpek_raw"
    raw_dir.mkdir()
    output_dir = tmp_path / "adaptation"

    df = pd.DataFrame(
        {
            "EntryID": ["R1", "R2", "R3", "R4"],
            "Split": ["train", "train", "test", "test"],
            "UniProt": ["P00001", "P00002", "P00001", "P00003"],
            "Sequence": ["MAAA", "MBBB", "MAAA", "MCCC"],
            "Substrate": ["ATP", "NADH", "ATP", "FAD"],
            "SMILES": ["C1", "C2", "C1", "C3"],
            "ECNumber": ["1.1.1.1", "1.1.1.2", "1.1.1.1", "1.1.1.3"],
            "Organism": ["E. coli", "Yeast", "E. coli", "Human"],
            "PMID": ["123", "456", "123", "789"],
            "kcat": [1.2, 2.3, 1.1, 4.5],
        }
    )
    df.to_csv(raw_dir / "mpek_release.csv", index=False)

    report = run_adaptation_experiment(
        AdaptationConfig(
            benchmark_name="MPEK",
            raw_dir=str(raw_dir),
            output_dir=str(output_dir),
        )
    )

    assert report["status"] == "completed"
    assert Path(report["artifacts"]["source_inventory"]).exists()
    assert Path(report["artifacts"]["schema_mapping_pred"]).exists()
    assert Path(report["artifacts"]["protocol_card_pred"]).exists()
    assert Path(report["artifacts"]["argus_standard_evidence_table"]).exists()
    assert Path(report["artifacts"]["agent_contracts"]).exists()
    assert Path(report["artifacts"]["agent_outputs"]).exists()
    assert Path(report["artifacts"]["agent_trace"]).exists()
    assert Path(report["artifacts"]["evidence_review"]).exists()
    assert Path(report["artifacts"]["repair_decision"]).exists()
    assert report["workflow"]["agent_count"] == 4

    evidence = pd.read_csv(report["artifacts"]["argus_standard_evidence_table"])
    assert len(evidence) == 4
    assert {"record_id", "split", "enzyme_id", "substrate_id", "sequence_cluster"}.issubset(evidence.columns)
    assert set(evidence["split"]) == {"train", "test"}

    contracts = json.loads(Path(report["artifacts"]["agent_contracts"]).read_text(encoding="utf-8"))
    assert [item["agent"] for item in contracts] == [agent.name for agent in build_default_adaptation_agents()]
    assert all(item["consumes"] is not None and item["produces"] for item in contracts)

    outputs = json.loads(Path(report["artifacts"]["agent_outputs"]).read_text(encoding="utf-8"))
    assert [item["agent"] for item in outputs] == [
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
    assert {row["agent"] for row in trace_rows}.issubset({item["agent"] for item in contracts})
    assert any(row["agent"] == "EvidenceCriticAgent" for row in trace_rows)


def test_mpek_adaptation_missing_raw_dir(tmp_path: Path) -> None:
    output_dir = tmp_path / "adaptation"
    report = run_adaptation_experiment(
        AdaptationConfig(
            benchmark_name="MPEK",
            raw_dir=str(tmp_path / "missing"),
            output_dir=str(output_dir),
        )
    )

    assert report["status"] == "blocked"
    assert Path(report["artifacts"]["adaptation_report"]).exists()
    assert Path(report["artifacts"]["agent_trace"]).exists()


def test_protocol_ignores_metric_history_split_tokens(tmp_path: Path) -> None:
    raw_dir = tmp_path / "mpek_raw"
    raw_dir.mkdir()
    output_dir = tmp_path / "adaptation"

    pd.DataFrame(
        {
            "ECNumber": ["1.1.1.1", "1.1.1.2"],
            "Organism": ["E. coli", "Yeast"],
            "Substrate": ["ATP", "NADH"],
            "Smiles": ["C1", "C2"],
            "Sequence": ["MAAA", "MBBB"],
            "kcat": [1.2, 2.3],
        }
    ).to_csv(raw_dir / "main_dataset.csv", index=False)

    history_dir = raw_dir / "Source data" / "test" / "_1st time"
    history_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "log_Kcat_loss": [1.0, 0.8],
            "log_Kcat_rmse": [0.4, 0.3],
            "log_Kcat_r2": [0.1, 0.2],
        }
    ).to_pickle(history_dir / "test_history_0.pkl")

    report = run_adaptation_experiment(
        AdaptationConfig(
            benchmark_name="MPEK",
            raw_dir=str(raw_dir),
            output_dir=str(output_dir),
        )
    )

    protocol = json.loads(Path(report["artifacts"]["protocol_card_pred"]).read_text(encoding="utf-8"))
    audit_plan = json.loads(Path(report["artifacts"]["audit_plan"]).read_text(encoding="utf-8"))

    assert protocol["protocol_type"] == "no_explicit_split_detected"
    assert protocol["split_file_signals"] == []
    assert protocol["ignored_history_signals"]
    assert audit_plan["audit_execution_status"] == "blocked_no_split_assignments"
    assert audit_plan["enabled_rules"] == []
