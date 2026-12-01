#!/usr/bin/env python3
"""Build EnzyArena-style condition-controlled benchmark subsets.

The command is deterministic and offline. It is meant to demonstrate Argus as
an agentic curation layer for fairer enzyme kinetic-parameter benchmarking,
without changing the released-benchmark audit pipeline.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from argus_experiments.benchmark_construction import (  # noqa: E402
    ConstructionConfig,
    run_condition_controlled_construction,
)


def parse_grouping_fields(value: str) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build condition-controlled enzyme benchmark subsets with Argus agents."
    )
    parser.add_argument("--input-table", required=True, help="CSV/TSV/Excel/JSON/Pickle table to construct from.")
    parser.add_argument("--output-dir", default="outputs/construction/enzyme_kinetics")
    parser.add_argument("--benchmark-name", default="enzyme_kinetics")
    parser.add_argument("--sheet-name", default="", help="Excel sheet name; defaults to first readable sheet.")
    parser.add_argument("--min-subset-records", type=int, default=6)
    parser.add_argument("--min-unique-variants", type=int, default=3)
    parser.add_argument(
        "--grouping-fields",
        default="",
        help="Comma-separated canonical fields. Defaults to EnzyArena-style condition fields.",
    )
    parser.add_argument("--require-wildtype", action="store_true")
    args = parser.parse_args()

    report = run_condition_controlled_construction(
        ConstructionConfig(
            benchmark_name=args.benchmark_name,
            input_table=args.input_table,
            output_dir=args.output_dir,
            sheet_name=args.sheet_name,
            min_subset_records=args.min_subset_records,
            min_unique_variants=args.min_unique_variants,
            grouping_fields=parse_grouping_fields(args.grouping_fields),
            require_wildtype=args.require_wildtype,
        )
    )

    print("Condition-controlled benchmark construction complete.")
    print(f"Status: {report['status']}")
    print(f"Input table: {report['input_table']}")
    print(f"Output dir: {report['output_dir']}")
    print(f"Retained subsets: {report['metrics'].get('retained_subsets', 0)}")
    print(f"Retained records: {report['metrics'].get('retained_records', 0)}")
    print("Artifacts:")
    for name, path in report["artifacts"].items():
        print(f"  - {name}: {path}")


if __name__ == "__main__":
    main()
