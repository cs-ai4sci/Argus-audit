"""Prepare validated splits or run the unchanged Ridge diagnostic."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.downstream_evaluation.pipeline import prepare, run_ridge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "ridge"])
    parser.add_argument("--config", default="experiments/downstream_evaluation/configs/experiment.json")
    parser.add_argument("--output-dir", required=True, help="New directory for prepare; existing prepared directory for ridge")
    args = parser.parse_args()
    if args.phase == "prepare":
        manifest = prepare(json.loads(Path(args.config).read_text()), args.output_dir)
        print(json.dumps({"status": manifest["status"], "n_protocol_splits": len(manifest["protocols"])}))
    else:
        print(json.dumps({"actual_ridge_fits": len(run_ridge(args.output_dir))}))


if __name__ == "__main__":
    main()
