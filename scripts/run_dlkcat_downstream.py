#!/usr/bin/env python3
"""Run DLKcat original-vs-repaired downstream performance experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from argus_experiments.downstream import DownstreamConfig, run_dlkcat_downstream


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DLKcat performance under original and repaired splits.")
    parser.add_argument("--dataset", default="data/processed/dlkcat/dlkcat_argus.csv")
    parser.add_argument("--output-dir", default="outputs/downstream/dlkcat")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-col", default="log10_label_value")
    parser.add_argument("--max-matches", type=int, default=3)
    parser.add_argument("--train-with-val", action="store_true", default=True)
    parser.add_argument("--train-without-val", action="store_false", dest="train_with_val")
    args = parser.parse_args()

    report = run_dlkcat_downstream(
        DownstreamConfig(
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            target_col=args.target_col,
            random_seed=args.seed,
            max_train_matches_per_test_type=args.max_matches,
            include_val_in_train=args.train_with_val,
        )
    )

    best = report["best_official_random"]
    drop = report["largest_rmse_increase"]
    print("DLKcat downstream experiment complete.")
    print(f"Metrics: {report['artifacts']['metrics']}")
    print(f"Comparison: {report['artifacts']['comparison']}")
    print(f"Tables: {report['artifacts']['tables']}")
    print(
        "Best official-random model: "
        f"{best['model']} RMSE={best['rmse']:.3f} MAE={best['mae']:.3f} R2={best['r2']:.3f}"
    )
    if drop:
        print(
            "Largest repaired-split RMSE increase: "
            f"{drop['model']} on {drop['split']} "
            f"+{drop['rmse_increase_vs_official']:.3f}"
        )


if __name__ == "__main__":
    main()

