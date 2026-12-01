#!/usr/bin/env python3
"""Run the Argus synthetic benchmark experiment end to end."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from argus_experiments.pipeline import ExperimentConfig, run_synthetic_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Argus-AuditBench synthetic experiments.")
    parser.add_argument("--output-dir", default="outputs/synthetic", help="Artifact output directory.")
    parser.add_argument("--records", type=int, default=1000, help="Number of synthetic records.")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Original train split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--max-matches",
        type=int,
        default=3,
        help="Max gold/predicted train matches per test record and leakage type.",
    )
    parser.add_argument("--repair-test-ratio", type=float, default=0.2, help="Target test ratio after repair.")
    args = parser.parse_args()

    report = run_synthetic_experiment(
        ExperimentConfig(
            output_dir=args.output_dir,
            n_records=args.records,
            train_ratio=args.train_ratio,
            seed=args.seed,
            max_train_matches_per_test_type=args.max_matches,
            test_ratio_after_repair=args.repair_test_ratio,
        )
    )

    print("Argus synthetic experiment complete.")
    print(f"Dataset: {report['artifacts']['dataset']}")
    print(f"Gold labels: {report['artifacts']['gold']}")
    print(f"Detection summary: {report['artifacts']['detection_summary']}")
    print(f"Repair summary: {report['artifacts']['repair_summary']}")
    print(f"Paper tables: {report['artifacts']['tables']}")
    print("")
    best = report["best_detection"]
    print(
        "Best detector: "
        f"{best['auditor']} "
        f"(P={best['precision']:.3f}, R={best['recall']:.3f}, F1={best['f1']:.3f})"
    )
    repair = report["best_repair"]
    print(
        "Best repair: "
        f"{repair['strategy']} "
        f"(reduction={repair['leakage_reduction']:.3f}, residual={repair['residual_gold_pairs']})"
    )


if __name__ == "__main__":
    main()

