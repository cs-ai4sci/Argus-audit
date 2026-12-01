#!/usr/bin/env python3
"""Read existing provenance and environment; never rerun a scientific experiment.

Only --output writes a file, using exclusive creation. No project code, credentials,
LLM client, model, or scientific dataset parser is imported.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
from typing import Callable


ROOT = Path(__file__).resolve().parents[1]
BASELINE = "outputs/engineering/20261022_reliability_round1/baseline_manifest.json"
RUNS = (
    "outputs/agent_comparison/operational_test_v1_repeat1/manifest.json",
    "outputs/agent_comparison/boundary_control_v1_repeat3/manifest.json",
)
ARTIFACTS = (
    "data/processed/dlkcat/dlkcat_argus.csv",
    "data/processed/dlkcat/dlkcat_metadata.json",
    "argus_experiments/downstream.py",
    "argus_experiments/oracle.py",
    "outputs/downstream/dlkcat/downstream_report.json",
    "outputs/downstream/dlkcat/downstream_paper_table.csv",
    "outputs/downstream/dlkcat/paper_result_summary.md",
    "README_SERVER_DEPLOYMENT.md",
    "outputs/deployment/server_5090/deploy-and-reproduce.log",
    "outputs/deployment/server_5090/runtime.txt",
    "outputs/deployment/server_5090/requirements.resolved.txt",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_requirements(
    text: str,
    version_lookup: Callable = metadata.version,
    requirement_parser: Callable | None = None,
) -> list[dict]:
    """Use distribution metadata, not imports; unknown syntax stays unparsed."""
    if requirement_parser is None:
        try:
            from packaging.requirements import Requirement
        except ImportError:
            Requirement = None
        requirement_parser = Requirement
    checks = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split(" #", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        item = {"line": number, "requirement": line}
        if requirement_parser is None:
            match = re.match(r"^([A-Za-z0-9][A-Za-z0-9_.-]*)", line)
            if match:
                item["name"] = match.group(1)
                try:
                    item["installed_version"] = version_lookup(item["name"])
                except metadata.PackageNotFoundError:
                    item.update(status="missing", installed_version=None)
                    checks.append(item)
                    continue
            item.update(status="unparsed", reason="Optional packaging parser unavailable; version constraint not evaluated")
            checks.append(item)
            continue
        try:
            requirement = requirement_parser(line)
            item.update(name=requirement.name, specifier=str(requirement.specifier))
            if requirement.marker and not requirement.marker.evaluate():
                item.update(status="not_applicable", reason="Environment marker is false")
                checks.append(item)
                continue
            installed = version_lookup(requirement.name)
            item["installed_version"] = installed
            if getattr(requirement, "url", None):
                item.update(status="unparsed", reason="Installed version does not prove direct-URL provenance")
            else:
                item["status"] = "satisfied" if requirement.specifier.contains(installed, prereleases=None) else "wrong_version"
        except metadata.PackageNotFoundError:
            item.update(status="missing", installed_version=None)
        except (ValueError, TypeError) as exc:
            item.update(status="unparsed", reason=str(exc))
        checks.append(item)
    return checks


def compare_hashes(root: Path, expected: dict[str, str]) -> dict:
    """Refuse escaping paths; report differences without modifying snapshots."""
    rows = []
    root = root.resolve()
    for relative, recorded in sorted(expected.items()):
        path = (root / relative).resolve()
        row = {"path": relative, "recorded_sha256": recorded}
        if not path.is_relative_to(root):
            row["status"] = "invalid_path"
        elif not path.is_file():
            row["status"] = "missing"
        else:
            actual = sha256(path)
            row.update(current_sha256=actual, status="matched" if actual == recorded else "changed")
        rows.append(row)
    return {"counts": {status: sum(r["status"] == status for r in rows)
                       for status in ("matched", "changed", "missing", "invalid_path")}, "files": rows}


def git_provenance(root: Path) -> dict:
    # Only inspect this project and its workspace, never search unrelated parents.
    candidates = [root, root.parent]
    git_root = next((p for p in candidates if (p / ".git").exists()), None)
    if git_root is None:
        return {"status": "unavailable", "commit": None,
                "reason": "No .git entry in project or its immediate workspace; Git not invoked"}
    try:
        def git(*args):
            result = subprocess.run(["git", "-C", str(git_root), *args],
                                    capture_output=True, text=True, timeout=5, check=False)
            if result.returncode:
                raise RuntimeError((result.stderr or result.stdout).strip()[:500])
            return result.stdout.strip()
        return {"status": "available", "commit": git("rev-parse", "HEAD"),
                "working_tree_porcelain": git("status", "--porcelain")}
    except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
        return {"status": "unavailable", "commit": None, "reason": str(exc)}


def recorded_evidence(root: Path) -> dict:
    """Extract claims from files, not fresh experimental measurements."""
    evidence = {"status": "recorded_claims_only", "fresh_scientific_recomputation": False,
                "root_cause": "unresolved", "claims": []}
    report = root / "outputs/downstream/dlkcat/downstream_report.json"
    if report.is_file():
        try:
            official = json.loads(report.read_text())["best_official_random"]
            evidence["claims"].append({"source": str(report.relative_to(root)),
                "kind": "historical_saved_metrics", "model": official.get("model"),
                "values": {k: official.get(k) for k in ("residual_findings", "affected_test_fraction", "r2")}})
        except (ValueError, KeyError, TypeError) as exc:
            evidence["claims"].append({"source": str(report.relative_to(root)), "parse_error": str(exc)})
    readme = root / "README_SERVER_DEPLOYMENT.md"
    if readme.is_file():
        lines = readme.read_text().splitlines()
        start = next((i for i, line in enumerate(lines) if line == "## Historical-result discrepancy"), None)
        if start is not None:
            end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
            evidence["claims"].append({"source": str(readme.relative_to(root)), "line": start + 1,
                "kind": "deployment_documented_discrepancy",
                "excerpt": "\n".join(lines[start:end]),
                "status": "Historical documentation; hash-equality and metric claims not rerun by this diagnostic"})
    log = root / "outputs/deployment/server_5090/deploy-and-reproduce.log"
    if log.is_file():
        evidence["claims"].extend({"source": str(log.relative_to(root)), "line": i,
            "kind": "deployment_execution_log", "excerpt": line}
            for i, line in enumerate(log.read_text().splitlines(), 1)
            if line.startswith(("Best official-random model:", "Findings:")))
    return evidence


def build_report(root: Path) -> dict:
    root = root.resolve()
    requirements = root / "requirements.txt"
    checks = check_requirements(requirements.read_text()) if requirements.is_file() else []
    report = {
        "schema_version": "reproducibility_baseline_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(root), "diagnostic_kind": "read_only_provenance_and_environment",
        "performed": {"scientific_experiments": False, "llm_api_calls": 0,
                      "downloads": False, "dependency_installation": False},
        "environment": {"python": sys.version, "executable": sys.executable,
                        "platform": platform.platform(), "pythonpath_entries": sys.path},
        "git": git_provenance(root),
        "requirements": {"path": "requirements.txt", "present": requirements.is_file(),
            "checks": checks, "counts": {s: sum(c["status"] == s for c in checks)
                for s in ("satisfied", "missing", "wrong_version", "unparsed", "not_applicable")},
            "limitation": "Installed metadata does not verify binary importability or scientific output reproducibility"},
        "artifact_hashes_computed_now": [{"path": rel, "status": "present" if (root / rel).is_file() else "missing",
            **({"sha256": sha256(root / rel)} if (root / rel).is_file() else {})} for rel in ARTIFACTS],
        "source_baselines": [], "dlkcat_recorded_evidence": recorded_evidence(root),
        "limitations": ["No full scientific rerun; metric agreement has not been established",
            "Current hashes cannot reconstruct absent historical code/data hashes or independently verify remote files",
            "Historical deployment claims remain historical; discrepancy root cause is unresolved",
            "No credentials or local provider configuration are read"],
    }
    for relative in (BASELINE, *RUNS):
        path = root / relative
        item = {"manifest": relative, "status": "missing"}
        if path.is_file():
            try:
                data = json.loads(path.read_text())
                expected = data.get("source_hashes", data.get("implementation_hashes", {}))
                item.update(status="checked", manifest_sha256=sha256(path),
                            comparison=compare_hashes(root, expected),
                            scope="Only paths recorded in manifest; added files are not implicitly covered")
            except (ValueError, TypeError) as exc:
                item.update(status="invalid_manifest", reason=str(exc))
        report["source_baselines"].append(item)
    return report


def write_report_exclusive(path: Path, report: dict) -> None:
    """No mkdir and no overwriting: caller chooses an existing destination folder."""
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, help="New JSON file only; existing paths are refused")
    args = parser.parse_args(argv)
    if args.output is not None and args.output.exists():
        parser.error(f"Refusing to overwrite existing output: {args.output}")
    report = build_report(args.project_root)
    if args.output is None:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        try:
            write_report_exclusive(args.output, report)
        except OSError as exc:
            parser.error(str(exc))
        print(f"Wrote diagnostic to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
