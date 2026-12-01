"""Contract tests, runnable without pytest: python -m unittest ..."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from experiments.downstream_evaluation.pipeline import (
    SIDES, check_assignment, fit_ridge, grouped_split, load_dataset,
    matched_random, metrics, prepare, random_split, reaudit,
    run_ridge,
)
from experiments.downstream_evaluation.audit_repository import require_unikp_assets


def fixture():
    n = 90
    return pd.DataFrame({"record_id": [f"id{i}" for i in range(n)], "original_index": range(n),
        "sequence": ["M" + "A" * (i // 3 + 1) for i in range(n)],
        "normalized_sequence": ["M" + "A" * (i // 3 + 1) for i in range(n)],
        "substrate_smiles": ["C" * (i // 3 + 1) for i in range(n)],
        "canonical_smiles": ["C" * (i // 3 + 1) for i in range(n)],
        "label_value": np.power(10., np.linspace(-2, 2, n)), "label_unit": "s^(-1)",
        "log10_label_value": np.linspace(-2, 2, n), "sequence_length": np.arange(n) + 2,
        "sequence_cluster": [f"group{i // 3}" for i in range(n)], "ec_number": "1.1.1.1",
        "substrate_id": [f"s{i // 3}" for i in range(n)], "split": ["train"] * 72 + ["val"] * 9 + ["test"] * 9})


class ProtocolTests(unittest.TestCase):
    def test_reproducible_random_and_no_record_overlap(self):
        df = fixture()
        a = random_split(df, 11)
        self.assertTrue(a.equals(random_split(df, 11)))
        self.assertFalse(a.equals(random_split(df, 22)))
        check_assignment(df, a)
        self.assertEqual(a.value_counts().to_dict(), {"train": 72, "val": 9, "test": 9})

    def test_sequence_isolation_on_every_boundary(self):
        df = fixture()
        a, _ = grouped_split(df, ["exact_sequence"], 11, [.8, .1, .1])
        check_assignment(df, a)
        for i, left in enumerate(SIDES):
            for right in SIDES[i + 1:]:
                self.assertFalse(set(df.loc[a.eq(left), "normalized_sequence"]) & set(df.loc[a.eq(right), "normalized_sequence"]))

    def test_multi_all_rules_independently_reaudited(self):
        df = fixture()
        a, _ = grouped_split(df, ["exact_sequence", "exact_substrate"], 11, [.8, .1, .1])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "split.csv"
            df.assign(split=a).to_csv(p, index=False)
            results = reaudit(p, ["exact_sequence", "exact_substrate"])
            self.assertEqual(len(results), 6)
            self.assertTrue(all(x["verification"]["pair_count"] == 0 for x in results))
            df.assign(split=random_split(df, 11)).to_csv(p, index=False)
            with self.assertRaisesRegex(ValueError, "re-audit failed"):
                reaudit(p, ["exact_sequence"])

    def test_matched_retention_sizes_bins_with_unassigned(self):
        df = fixture()
        ref = random_split(df, 22)
        ref.iloc[:7] = "unassigned"
        a = matched_random(df, ref, 11, "log10_label_value", .5)
        self.assertTrue(a.equals(matched_random(df, ref, 11, "log10_label_value", .5)))
        self.assertEqual(set(df.loc[a.isin(SIDES), "record_id"]), set(df.loc[ref.isin(SIDES), "record_id"]))
        bins = np.floor(df.log10_label_value / .5)
        for side in SIDES:
            self.assertEqual(int(a.eq(side).sum()), int(ref.eq(side).sum()))
            self.assertEqual(bins[a.eq(side)].value_counts().to_dict(), bins[ref.eq(side)].value_counts().to_dict())

    def test_unknown_rules_never_silently_skipped(self):
        with self.assertRaises(ValueError):
            grouped_split(fixture(), ["sequence_cluster"], 11, [.8, .1, .1])
        with self.assertRaises(ValueError):
            grouped_split(fixture(), ["campaign"], 11, [.8, .1, .1])

    def test_grouped_assignment_independent_of_labels(self):
        df = fixture()
        a, _ = grouped_split(df, ["exact_sequence"], 11, [.8, .1, .1])
        df["log10_label_value"] = np.arange(len(df))[::-1]
        b, _ = grouped_split(df, ["exact_sequence"], 11, [.8, .1, .1])
        self.assertTrue(a.equals(b))

    def test_infeasible_largest_component_reported_without_removal(self):
        df = fixture()
        df.loc[:81, "normalized_sequence"] = "GIANT"
        a, info = grouped_split(df, ["exact_sequence"], 11, [.8, .1, .1])
        check_assignment(df, a)
        self.assertTrue(info["target_infeasible_largest_component"])
        self.assertEqual(sum(info["actual_counts"]), len(df))

    def test_label_validation_and_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.csv"
            df = fixture()
            df.loc[0, "sequence"] = " m a \n"
            df.to_csv(path, index=False)
            self.assertEqual(load_dataset(path).normalized_sequence.iloc[0], "MA")
            for column, bad in [("label_value", 0), ("log10_label_value", np.inf), ("log10_label_value", 99), ("label_unit", "min^-1")]:
                broken = df.copy()
                broken.loc[0, column] = bad
                broken.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    load_dataset(path)

    def test_missing_data_is_error(self):
        with self.assertRaises(FileNotFoundError):
            load_dataset("/this/file/does/not/exist.csv")

    def test_missing_weights_are_explicit_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "UniKP blocked.*encoder artifacts"):
                require_unikp_assets(tmp, Path(tmp) / "prot_t5")

    def test_duplicate_record_id_is_error(self):
        df = fixture()
        df.loc[1, "record_id"] = df.record_id.iloc[0]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "duplicate.csv"
            df.to_csv(p, index=False)
            with self.assertRaisesRegex(ValueError, "unique"):
                load_dataset(p)

    def test_test_labels_cannot_affect_ridge_fit_or_prediction(self):
        df = fixture()
        train, val, test = (df.loc[df.split.eq(s)].copy() for s in SIDES)
        _, _, first = fit_ridge(train, val, test, "log10_label_value")
        test["log10_label_value"] = -1000
        val["log10_label_value"] = 1000
        _, _, second = fit_ridge(train, val, test, "log10_label_value")
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(first), len(test.record_id))

    def test_metrics_and_invalid_prediction_length(self):
        m = metrics([0, 1, 2], [0, 1, 2])
        self.assertEqual(m["rmse"], 0)
        self.assertEqual(m["r2"], 1)
        self.assertIsNone(metrics([1, 1], [0, 0])["pcc"])
        with self.assertRaises(ValueError):
            metrics([1, 2], [1])

    def test_existing_output_never_overwritten(self):
        config = json.loads((Path(__file__).parent / "configs/experiment.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            sentinel = Path(tmp) / "keep.json"
            sentinel.write_text("keep")
            with self.assertRaises(FileExistsError):
                prepare(config, tmp)
            self.assertEqual(sentinel.read_text(), "keep")

    def test_pipeline_saves_ids_seeds_predictions_and_checks_hashes(self):
        config = json.loads((Path(__file__).parent / "configs/experiment.json").read_text())
        config["split_seeds"] = [11]
        with tempfile.TemporaryDirectory() as tmp:
            data = fixture()
            data["split"] = random_split(data, 1234)
            config["dataset"] = str(Path(tmp) / "data.csv")
            data.to_csv(config["dataset"], index=False)
            root = Path(tmp) / "run"
            manifest = prepare(config, root)
            self.assertEqual(manifest["status"], "splits_verified")
            self.assertEqual(len(manifest["protocols"]), 5)
            rows = run_ridge(root)
            self.assertEqual(len(rows), 5)
            for entry in manifest["protocols"]:
                assignment = pd.read_csv(entry["file"])
                predictions = pd.read_csv(root / "hashed_ridge" / f"{entry['protocol']}_{entry['split_seed']}_101_predictions.csv")
                self.assertEqual(list(predictions.record_id), list(assignment.loc[assignment.split.eq("test"), "record_id"]))
                self.assertTrue(predictions.split_seed.eq(entry["split_seed"]).all())
                self.assertTrue(predictions.training_seed.eq(101).all())
            with self.assertRaises(FileExistsError):
                run_ridge(root)


if __name__ == "__main__":
    unittest.main()
