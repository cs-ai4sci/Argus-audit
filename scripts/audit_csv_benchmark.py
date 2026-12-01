#!/usr/bin/env python3
"""Run Argus case-study diagnostics on a user-provided CSV benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from argus_experiments.case_study import audit_csv_case_study


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a real CSV benchmark with Argus rules.")
    parser.add_argument("--dataset", required=True, help="Input CSV benchmark.")
    parser.add_argument("--output-dir", required=True, help="Output artifact directory.")
    parser.add_argument("--split-col", default="split", help="Split column name.")
    parser.add_argument("--max-matches", type=int, default=3, help="Max train matches per test/type.")
    parser.add_argument("--benchmark-name", default=None, help="Optional benchmark name for agent trace artifacts.")
    args = parser.parse_args()

    report = audit_csv_case_study(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        split_col=args.split_col,
        max_train_matches_per_test_type=args.max_matches,
        benchmark_name=args.benchmark_name,
    )

    print("Argus CSV case study complete.")
    print(f"Records: {report['n_records']} train={report['n_train']} test={report['n_test']}")
    print(
        "Findings: "
        f"{report['argus_findings']} "
        f"(affected test records={report['affected_test_records']}, "
        f"proxy={report['contamination_proxy']:.3f})"
    )
    if report["missing_recommended_columns"]:
        print("Missing recommended columns:")
        for column in report["missing_recommended_columns"]:
            print(f"  - {column}")
    print(f"Report artifacts: {args.output_dir}")


if __name__ == "__main__":
    main()
