"""One-call experiment pipeline for the paper experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .auditors import audit_many, build_default_auditors
from .io_utils import ensure_dir, write_json, write_jsonl
from .metrics import evaluate_all
from .repair import evaluate_repair_strategies
from .reporting import write_paper_tables
from .synthetic import SyntheticBenchmarkConfig, generate_synthetic_benchmark


@dataclass
class ExperimentConfig:
    output_dir: str = "outputs/synthetic"
    n_records: int = 1000
    train_ratio: float = 0.8
    seed: int = 42
    max_train_matches_per_test_type: int = 3
    test_ratio_after_repair: float = 0.2


def run_synthetic_experiment(config: ExperimentConfig) -> dict:
    output_dir = ensure_dir(config.output_dir)
    data_dir = ensure_dir(output_dir / "data")
    prediction_dir = ensure_dir(output_dir / "predictions")
    table_dir = ensure_dir(output_dir / "tables")

    synthetic = generate_synthetic_benchmark(
        data_dir,
        SyntheticBenchmarkConfig(
            n_records=config.n_records,
            train_ratio=config.train_ratio,
            seed=config.seed,
            max_gold_train_matches_per_test_type=config.max_train_matches_per_test_type,
        ),
    )

    df = synthetic["dataset"]
    gold = synthetic["gold"]
    auditors = build_default_auditors(
        max_train_matches_per_test_type=config.max_train_matches_per_test_type
    )
    predictions = audit_many(df, auditors)

    for auditor, findings in predictions.items():
        write_jsonl(prediction_dir / f"{auditor}.jsonl", [item.to_dict() for item in findings])

    detection_summary, detection_by_type = evaluate_all(predictions, gold)
    detection_summary = detection_summary.sort_values("f1", ascending=False)
    detection_summary.to_csv(output_dir / "detection_summary.csv", index=False)
    detection_by_type.to_csv(output_dir / "detection_by_type.csv", index=False)

    repair_summary, assignments = evaluate_repair_strategies(
        df,
        original_gold_pairs=len(gold),
        test_ratio=config.test_ratio_after_repair,
        seed=config.seed,
        max_train_matches_per_test_type=config.max_train_matches_per_test_type,
    )
    repair_summary.to_csv(output_dir / "repair_summary.csv", index=False)

    repaired_splits = df[["record_id", "split"]].copy()
    for strategy, assignment in assignments.items():
        repaired_splits[strategy] = assignment.values
    repaired_splits.to_csv(output_dir / "repaired_splits.csv", index=False)

    write_paper_tables(detection_summary, detection_by_type, repair_summary, table_dir)

    report = {
        "config": asdict(config),
        "synthetic_metadata": synthetic["metadata"],
        "artifacts": {
            "dataset": str(synthetic["dataset_path"]),
            "gold": str(synthetic["gold_path"]),
            "detection_summary": str(output_dir / "detection_summary.csv"),
            "detection_by_type": str(output_dir / "detection_by_type.csv"),
            "repair_summary": str(output_dir / "repair_summary.csv"),
            "repaired_splits": str(output_dir / "repaired_splits.csv"),
            "tables": str(table_dir),
        },
        "best_detection": detection_summary.iloc[0].to_dict(),
        "best_repair": repair_summary.iloc[0].to_dict(),
    }
    write_json(output_dir / "experiment_report.json", report)
    return report


def load_results(output_dir: str | Path) -> dict[str, pd.DataFrame]:
    out = Path(output_dir)
    return {
        "detection_summary": pd.read_csv(out / "detection_summary.csv"),
        "detection_by_type": pd.read_csv(out / "detection_by_type.csv"),
        "repair_summary": pd.read_csv(out / "repair_summary.csv"),
    }

