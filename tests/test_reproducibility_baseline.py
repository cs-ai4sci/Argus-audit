"""Fixture-only diagnostics tests: no scientific data, API, or experiments."""
from importlib import metadata
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.check_reproducibility_baseline import (
    build_report, check_requirements, compare_hashes, main, sha256, write_report_exclusive,
)


class FakeSpecifier:
    def __str__(self):
        return ">=2.0"

    def contains(self, version, prereleases=None):
        return tuple(map(int, version.split("."))) >= (2, 0)


class FakeRequirement:
    """A controlled parser stand-in; tests do not depend on packaging installation."""
    def __init__(self, line):
        self.name = line.split(">=")[0]
        self.specifier = FakeSpecifier()
        self.marker = None
        self.url = None


class ReproducibilityBaselineTests(unittest.TestCase):
    def test_missing_and_wrong_versions_are_not_passes(self):
        versions = {"right": "2.1", "wrong": "1.8"}

        def lookup(name):
            if name not in versions:
                raise metadata.PackageNotFoundError(name)
            return versions[name]

        results = check_requirements("# deps\nright>=2.0\nwrong>=2.0\nmissing>=2.0\n", lookup, FakeRequirement)
        self.assertEqual([r["status"] for r in results], ["satisfied", "wrong_version", "missing"])
        self.assertEqual(results[1]["installed_version"], "1.8")

    def test_output_exclusive_preserves_previous_bytes(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "report.json"
            write_report_exclusive(path, {"test": 1})
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                write_report_exclusive(path, {"test": 2})
            self.assertEqual(path.read_bytes(), original)

    def test_cli_refuses_existing_output_before_diagnostic(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "report.json"
            path.write_text("preserve")
            with self.assertRaises(SystemExit) as error:
                main(["--project-root", str(Path(temp) / "missing"), "--output", str(path)])
            self.assertEqual(error.exception.code, 2)
            self.assertEqual(path.read_text(), "preserve")

    def test_hash_comparison_has_missing_changed_and_escape_states(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "unchanged.py").write_text("original")
            (root / "changed.py").write_text("new")
            result = compare_hashes(root, {"unchanged.py": sha256(root / "unchanged.py"),
                "changed.py": "old_hash", "missing.py": "absent", "../escape": "forbidden"})
            self.assertEqual(result["counts"], {"matched": 1, "changed": 1, "missing": 1, "invalid_path": 1})

    def test_report_separates_recorded_metrics_from_current_checks(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "project"
            historical = root / "outputs/downstream/dlkcat/downstream_report.json"
            historical.parent.mkdir(parents=True)
            historical.write_text(json.dumps({"best_official_random": {"model": "fake",
                "residual_findings": 7, "affected_test_fraction": 0.1, "r2": 0.2}}))
            before = historical.read_bytes()
            report = build_report(root)
            self.assertFalse(report["dlkcat_recorded_evidence"]["fresh_scientific_recomputation"])
            self.assertEqual(report["dlkcat_recorded_evidence"]["root_cause"], "unresolved")
            self.assertEqual(report["dlkcat_recorded_evidence"]["claims"][0]["kind"], "historical_saved_metrics")
            self.assertEqual(report["git"]["status"], "unavailable")
            self.assertEqual(historical.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
