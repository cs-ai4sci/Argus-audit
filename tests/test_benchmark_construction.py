"""Tests for condition-controlled benchmark construction."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from argus_experiments.benchmark_construction import (
    ConstructionConfig,
    build_default_construction_agents,
    run_condition_controlled_construction,
)


def test_condition_controlled_construction_writes_subset_cards(tmp_path: Path) -> None:
    input_table = tmp_path / "toy_kinetics.csv"
    rows = []
    for idx, sequence in enumerate(["MAAA", "MAAC", "MAAD", "MAAE", "MAAF"], start=1):
        rows.append(
            {
                "EntryID": f"A{idx}",
                "Sequence": sequence,
                "Substrate": "ATP",
                "ECNumber": "1.1.1.1",
                "Organism": "E. coli",
                "pH": 7.0,
                "Temp": 30,
                "DOI": "10/toy/a",
                "kcat": 1.0 + idx,
            }
        )
    for idx, sequence in enumerate(["MBBB", "MBBC", "MBBD"], start=1):
        rows.append(
            {
                "EntryID": f"B{idx}",
                "Sequence": sequence,
                "Substrate": "NADH",
                "ECNumber": "1.1.1.2",
                "Organism": "Yeast",
                "pH": 8.0,
                "Temp": 37,
                "DOI": "10/toy/b",
                "kcat": 2.0 + idx,
            }
        )
    pd.DataFrame(rows).to_csv(input_table, index=False)

    output_dir = tmp_path / "construction"
    report = run_condition_controlled_construction(
        ConstructionConfig(
            benchmark_name="ToyKinetics",
            input_table=str(input_table),
            output_dir=str(output_dir),
            min_subset_records=4,
            min_unique_variants=4,
        )
    )

    assert report["status"] == "completed"
    assert report["metrics"]["candidate_subsets"] == 2
    assert report["metrics"]["retained_subsets"] == 1
    assert report["metrics"]["retained_records"] == 5

    subset_rows = pd.read_csv(report["artifacts"]["condition_controlled_subsets"])
    subset_cards = pd.read_csv(report["artifacts"]["subset_cards"])
    assert len(subset_rows) == 5
    assert set(subset_rows["Substrate"] if "Substrate" in subset_rows else subset_rows["substrate_name"]) == {"ATP"}
    assert set(subset_cards["retained"]) == {True, False}
    rejected = subset_cards[subset_cards["retained"] == False].iloc[0]  # noqa: E712
    assert "below_min_subset_records" in rejected["rejection_reasons"]

    contracts = json.loads(Path(report["artifacts"]["agent_contracts"]).read_text(encoding="utf-8"))
    assert [item["agent"] for item in contracts] == [agent.name for agent in build_default_construction_agents()]

    trace_rows = [
        json.loads(line)
        for line in Path(report["artifacts"]["agent_trace"]).read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert trace_rows[-1]["agent"] == "ConstructionReportingAgent"


def test_condition_controlled_construction_can_use_custom_grouping_fields(tmp_path: Path) -> None:
    input_table = tmp_path / "toy_custom.csv"
    pd.DataFrame(
        {
            "record_id": ["R1", "R2", "R3", "R4"],
            "sequence": ["S1", "S2", "S3", "S4"],
            "assay_id": ["campaign_a", "campaign_a", "campaign_b", "campaign_b"],
            "label_value": [1.0, 1.2, 2.0, 2.2],
        }
    ).to_csv(input_table, index=False)

    report = run_condition_controlled_construction(
        ConstructionConfig(
            benchmark_name="ToyCustom",
            input_table=str(input_table),
            output_dir=str(tmp_path / "custom_out"),
            min_subset_records=2,
            min_unique_variants=2,
            grouping_fields=["assay_id"],
        )
    )

    assert report["metrics"]["grouping_fields"] == "assay_id"
    assert report["metrics"]["retained_subsets"] == 2
