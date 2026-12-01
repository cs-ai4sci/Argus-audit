#!/usr/bin/env python3
"""Run the held-out MPEK benchmark adaptation experiment.

This command does not require an external LLM. It instantiates Argus agent
roles as deterministic evidence operations and writes the artifacts needed to
evaluate automatic benchmark adaptation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from argus_experiments.adaptation import AdaptationConfig, run_adaptation_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MPEK held-out adaptation experiment.")
    parser.add_argument(
        "--raw-dir",
        default="data/raw/MPEK/Supplementary Materials",
        help="MPEK extracted benchmark directory.",
    )
    parser.add_argument("--output-dir", default="outputs/adaptation/mpek", help="Artifact output directory.")
    parser.add_argument("--benchmark-name", default="MPEK", help="Benchmark label for reports.")
    parser.add_argument("--max-preview-rows", type=int, default=5)
    parser.add_argument("--max-files", type=int, default=200)
    args = parser.parse_args()

    report = run_adaptation_experiment(
        AdaptationConfig(
            benchmark_name=args.benchmark_name,
            raw_dir=args.raw_dir,
            output_dir=args.output_dir,
            max_preview_rows=args.max_preview_rows,
            max_files=args.max_files,
        )
    )

    print("MPEK adaptation experiment complete.")
    print(f"Status: {report['status']}")
    print(f"Raw dir: {report['raw_dir']}")
    print(f"Output dir: {report['output_dir']}")
    print("Artifacts:")
    for name, path in report["artifacts"].items():
        print(f"  - {name}: {path}")


if __name__ == "__main__":
    main()
