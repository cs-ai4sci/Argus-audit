#!/usr/bin/env python3
"""Repeat an existing experiment-two runner with a new training seed."""

import argparse
import importlib
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("unikp", "catapro", "dlkcat", "mpek"))
    parser.add_argument("seed", type=int, choices=(1, 2))
    parser.add_argument("--original-run", type=Path, required=True)
    args, forwarded = parser.parse_known_args()
    sys.path.insert(0, str(args.original_run.resolve()))
    runner = importlib.import_module(f"fit_{args.model}")
    sys.argv = [str(runner.__file__), *forwarded]
    if args.model == "unikp":
        import sklearn.ensemble
        from sklearn.ensemble import ExtraTreesRegressor

        cache = args.original_run / "fitted" / "features"
        design = json.loads((cache / "inputs.json").read_text())
        if runner.digest(Path(runner.__file__)) != design["runner_sha256"]:
            raise ValueError("UniKP feature cache belongs to a different runner")
        index = forwarded.index("--output")
        target = Path(forwarded[index + 1]) / "features"
        target.mkdir(parents=True, exist_ok=False)
        (target / "inputs.json").symlink_to((cache / "inputs.json").resolve())
        for prefix, size, stride in (
            ("protein", design["unique_protein_inputs"], runner.SHARD_SIZE),
            ("smiles-train", design["smiles_inputs_by_split"]["train"], runner.SMILES_BATCH_SIZE),
            ("smiles-test", design["smiles_inputs_by_split"]["raw_test"], runner.SMILES_BATCH_SIZE),
        ):
            for start in range(0, size, stride):
                shard = cache / f"{prefix}-{start:05d}.npy"
                if not shard.is_file():
                    raise FileNotFoundError(shard)
                (target / shard.name).symlink_to(shard.resolve())

        def seeded_extra_trees(**kwargs):
            kwargs["random_state"] = args.seed
            return ExtraTreesRegressor(**kwargs)

        sklearn.ensemble.ExtraTreesRegressor = seeded_extra_trees
    else:
        runner.SEED = args.seed
    print(f"Repeating {args.model} using training seed {args.seed}", flush=True)
    runner.main()


if __name__ == "__main__":
    main()
