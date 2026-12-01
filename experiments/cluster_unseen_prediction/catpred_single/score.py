#!/usr/bin/env python3
"""Score a single CatPred test prediction at the four published sequence-cluster cutoffs."""

import argparse
import csv
import hashlib
import json
import math
from functools import cache
from pathlib import Path
from statistics import mean

from rdkit import Chem, RDLogger

TARGET = "log10kcat_max"
THRESHOLDS = (99, 80, 60, 40)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@cache
def parse_molecule(smiles):
    return Chem.MolFromSmiles(smiles) if smiles else None


def valid_for_catpred(row):
    molecule = parse_molecule(row["reactant_smiles"])
    return molecule is not None and molecule.GetNumHeavyAtoms() > 0


@cache
def components(smiles):
    molecule = parse_molecule(smiles)
    if molecule is None or not molecule.GetNumAtoms():
        raise ValueError(f"Invalid reactant SMILES: {smiles}")
    fragments = Chem.GetMolFrags(molecule, asMols=True)
    return tuple(sorted(Chem.MolToSmiles(part, isomericSmiles=True) for part in fragments))


def key(row):
    return row["sequence"], row["reactant_smiles"]


def metrics(rows):
    if not rows:
        return {"n": 0, "mae": None, "r2": None, "p1mag_pct": None}
    errors = [r["absolute_error"] for r in rows]
    label_mean = mean(r["actual_log10_kcat"] for r in rows)
    variation = sum((r["actual_log10_kcat"] - label_mean) ** 2 for r in rows)
    return {"n": len(rows), "mae": mean(errors),
            "r2": 1 - sum(e**2 for e in errors) / variation if variation else None,
            "p1mag_pct": 100 * sum(e < 1 for e in errors) / len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.warning")
    raw_train, raw_test, predictions = map(read_csv, (args.train, args.test, args.predictions))
    train = [row for row in raw_train if valid_for_catpred(row)]
    test = [row for row in raw_test if valid_for_catpred(row)]
    indexed = {key(row): float(row[TARGET]) for row in predictions}
    if len(indexed) != len(predictions) or len(indexed) != len(test) or set(indexed) != {key(r) for r in test}:
        raise ValueError("Prediction keys do not match the CatPred-valid held-out split exactly once")
    if set(indexed) & {key(row) for row in train}:
        raise ValueError("An identical input pair crosses the published train/test boundary")

    known_sets = {components(row["reactant_smiles"]) for row in train}
    known_fragments = {fragment for group in known_sets for fragment in group}
    known_sequences = {row["sequence"] for row in train}
    known_pairs = {(row["sequence"], components(row["reactant_smiles"])) for row in train}
    columns = {n: f"sequence_{n}cluster" for n in THRESHOLDS}
    known_clusters = {n: {row[column] for row in train} for n, column in columns.items()}
    test_rows = []
    for row in test:
        sequence, smiles = key(row)
        actual, predicted = float(row[TARGET]), indexed[sequence, smiles]
        if not (math.isfinite(actual) and math.isfinite(predicted)):
            raise ValueError("A held-out label or prediction is nonfinite")
        group = components(smiles)
        test_rows.append({"record_id": row.get("Unnamed: 0", ""), "sequence": sequence, "reactant_smiles": smiles,
                          "actual_log10_kcat": actual, "predicted_log10_kcat": predicted,
                          "absolute_error": abs(actual - predicted),
                          "exact_sequence_seen": sequence in known_sequences,
                          "exact_pair_seen": (sequence, group) in known_pairs,
                          "reactant_set_seen": group in known_sets,
                          "any_reactant_seen": any(part in known_fragments for part in group),
                          **{f"ood_{n}": row[column] not in known_clusters[n] for n, column in columns.items()}})
    strata = {"held_out": test_rows}
    strata.update({f"ood_{n}": [r for r in test_rows if r[f"ood_{n}"]] for n in THRESHOLDS})
    summary = []
    for stratum, rows in strata.items():
        entry = {"test_set": stratum, **metrics(rows),
                 "exact_sequence_seen_n": sum(r["exact_sequence_seen"] for r in rows),
                 "exact_pair_seen_n": sum(r["exact_pair_seen"] for r in rows)}
        for column in ("reactant_set_seen", "any_reactant_seen"):
            seen = [r for r in rows if r[column]]
            unseen = [r for r in rows if not r[column]]
            entry.update({f"{column}_n": len(seen), f"{column}_pct": 100 * len(seen) / len(rows) if rows else None,
                          f"{column}_mae": metrics(seen)["mae"], f"{column}_unseen_n": len(unseen),
                          f"{column}_unseen_mae": metrics(unseen)["mae"]})
        summary.append(entry)
    args.output.mkdir()
    write_csv(args.output / "per_test.csv", test_rows)
    write_csv(args.output / "by_threshold.csv", summary)
    inputs = {"training_records": len(train), "raw_training_records": len(raw_train),
              "test_records": len(test), "raw_test_records": len(raw_test),
              "excluded_test": [{"record_id": row.get("Unnamed: 0", ""), "reactant_smiles": row["reactant_smiles"]}
                                for row in raw_test if not valid_for_catpred(row)]}
    for name in ("train", "test", "predictions"):
        path = getattr(args, name)
        with path.open("rb") as stream:
            inputs[f"{name}_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    (args.output / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
