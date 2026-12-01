#!/usr/bin/env python3
"""Verify a publication candidate's integrity and explicitly externalized inputs.

Python 3.11+; standard library only. This does not approve redistribution rights
or establish scientific reproducibility. Scientific metric checks are separate.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tomllib


HASH = re.compile(r"[0-9a-f]{64}\Z")
IGNORED_DIRS = {"__pycache__", ".pytest_cache"}
INDEX_FILES = {"manifest.csv", "checksums.sha256"}
INPUT_FIELDS = ("raw_file", "processed_file", "direct_input", "selection_file")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Verification:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.errors: list[str] = []
        self.counts: Counter[str] = Counter()
        self.inventory: dict[str, dict[str, dict[str, str]]] = {}
        self.excluded: dict[str, dict[str, str]] = {}
        self.references: dict[str, set[str]] = {"included": set(), "external": set()}
        self.versions: dict[str, str] = {}

    def error(self, message: str) -> None:
        self.errors.append(message)

    def safe(self, name: str, context: str) -> bool:
        parts = name.split("/")
        okay = bool(name) and not PurePosixPath(name).is_absolute()
        okay = okay and all(p not in ("", ".", "..") for p in parts)
        okay = okay and not any(c in name for c in ("\\", "\0", "\r", "\n"))
        okay = okay and not re.match(r"^[A-Za-z]:", name)
        if not okay:
            self.error(f"Unsafe relative path in {context}: {name!r}")
        return bool(okay)

    def rows(self, path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                missing = set(required) - set(reader.fieldnames or ())
                if missing:
                    self.error(f"Missing columns in {path.relative_to(self.root)}: {sorted(missing)}")
                    return []
                return list(reader)
        except (OSError, UnicodeError, csv.Error) as exc:
            self.error(f"Cannot read {path.relative_to(self.root)}: {exc}")
            return []

    def scan_tree(self) -> None:
        if not self.root.is_dir():
            self.error("Candidate root does not exist")
            return
        for directory, dirs, files in os.walk(self.root, followlinks=False):
            for name in dirs + files:
                path = Path(directory) / name
                rel = path.relative_to(self.root).as_posix()
                if path.is_symlink():
                    self.error(f"Symlink is not allowed: {rel}")
                if not path.resolve().is_relative_to(self.root):
                    self.error(f"Path escapes candidate root: {rel}")

    def manifests(self) -> None:
        for group in ("github", "archive"):
            base = self.root / group
            inventory: dict[str, dict[str, str]] = {}
            self.inventory[group] = inventory
            rows = self.rows(base / "manifest.csv", ("relative_path", "size_bytes", "sha256"))
            for row in rows:
                name = row.get("relative_path", "")
                if not self.safe(name, f"{group}/manifest.csv"):
                    continue
                if name in inventory:
                    self.error(f"Duplicate manifest path: {group}/{name}")
                    continue
                inventory[name] = row
                path = base / name
                if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(base.resolve()):
                    self.error(f"Missing or unsafe manifest payload: {group}/{name}")
                    continue
                try:
                    size = int(row["size_bytes"])
                    if size < 0 or path.stat().st_size != size:
                        self.error(f"Size mismatch: {group}/{name}")
                except (ValueError, TypeError):
                    self.error(f"Invalid manifest size: {group}/{name}")
                expected = row.get("sha256", "")
                if not HASH.fullmatch(expected) or sha256(path) != expected:
                    self.error(f"SHA256 mismatch: {group}/{name}")
                self.counts[f"{group}_payload_files_checked"] += 1
            for path in base.rglob("*"):
                if not path.is_file() or path.is_symlink():
                    continue
                name = path.relative_to(base).as_posix()
                if path.name == ".DS_Store" or any(part in IGNORED_DIRS for part in path.relative_to(base).parts):
                    self.counts["ignored_runtime_files"] += 1
                elif name not in inventory and name not in INDEX_FILES:
                    self.error(f"Payload absent from manifest: {group}/{name}")
            checksums = base / "checksums.sha256"
            if checksums.is_file():
                seen = set()
                for number, line in enumerate(checksums.read_text().splitlines(), 1):
                    match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
                    if not match:
                        self.error(f"Invalid checksum entry: {group}/checksums.sha256:{number}")
                        continue
                    expected, name = match.groups()
                    if not self.safe(name, f"{group}/checksums.sha256"):
                        continue
                    if name in seen:
                        self.error(f"Duplicate checksum path: {group}/{name}")
                    seen.add(name)
                    path = base / name
                    if not path.is_file() or path.is_symlink() or sha256(path) != expected:
                        self.error(f"Checksum file mismatch: {group}/{name}")
                required = set(inventory) | {"manifest.csv"}
                if seen != required:
                    self.error(f"Checksum inventory mismatch for {group}: missing={sorted(required-seen)}, extra={sorted(seen-required)}")

    def exclusions(self) -> None:
        path = self.root / "archive/EXCLUDED_ASSETS.csv"
        for row in self.rows(path, ("archive_path", "sha256", "reason")):
            name = row.get("archive_path", "")
            if not self.safe(name, "archive/EXCLUDED_ASSETS.csv"):
                continue
            if name in self.excluded:
                self.error(f"Duplicate excluded path: {name}")
            self.excluded[name] = row
            if not HASH.fullmatch(row.get("sha256", "")):
                self.error(f"Invalid excluded SHA256: {name}")
            if not row.get("reason", "").strip():
                self.error(f"Excluded path has no reason: {name}")
            target = self.root / "archive" / name
            if target.exists() or target.is_symlink():
                self.error(f"Excluded asset is present: {name}")
            if name in self.inventory.get("archive", {}):
                self.error(f"Excluded asset remains in payload manifest: {name}")
        self.counts["excluded_assets_registered"] = len(self.excluded)

    def reference(self, value: str, context: str, expected: str = "") -> None:
        if not value:
            return
        if not self.safe(value, context):
            return
        path = self.root / "archive" / value
        row = self.inventory.get("archive", {}).get(value)
        if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to((self.root / "archive").resolve()):
            self.counts["included_reference_occurrences"] += 1
            self.references["included"].add(value)
            if row is None:
                self.error(f"Referenced file absent from manifest in {context}: {value}")
            elif expected and expected != row.get("sha256"):
                self.error(f"Reference SHA256 mismatch in {context}: {value}")
        elif value in self.excluded:
            self.counts["external_reference_occurrences"] += 1
            self.references["external"].add(value)
            if expected and expected != self.excluded[value].get("sha256"):
                self.error(f"Excluded reference SHA256 mismatch in {context}: {value}")
        else:
            self.error(f"Unregistered missing or unsafe reference in {context}: {value}")

    def crossrefs(self) -> None:
        archive = self.root / "archive"
        rows = self.rows(archive / "result_data_map.csv", ("result_file",) + INPUT_FIELDS)
        self.counts["result_data_map_rows"] = len(rows)
        artifact_rows = self.rows(archive / "input_artifacts.csv", ("relative_path", "source_id", "sha256"))
        ids = {row["source_id"] for row in artifact_rows}
        for i, row in enumerate(rows, 2):
            if row.get("source_id") and row["source_id"] not in ids:
                self.error(f"Unknown source_id in result_data_map.csv:{i}: {row['source_id']}")
            for field in ("result_file",) + INPUT_FIELDS:
                expected = row.get("raw_sha256", "") if field == "raw_file" else ""
                self.reference(row.get(field, ""), f"result_data_map.csv:{i}:{field}", expected)
        for i, row in enumerate(artifact_rows, 2):
            self.reference(row.get("relative_path", ""), f"input_artifacts.csv:{i}", row.get("sha256", ""))
        for i, row in enumerate(self.rows(archive / "sources.csv", ("archive_path", "sha256")), 2):
            self.reference(row.get("archive_path", ""), f"sources.csv:{i}", row.get("sha256", ""))
        for i, row in enumerate(self.rows(archive / "figures/figure_data_index.csv", ("archive_relative_path",)), 2):
            self.reference(row.get("archive_relative_path", ""), f"figures/figure_data_index.csv:{i}")
        for manifest in sorted(archive.rglob("input_manifest.csv")):
            self.counts["per_run_input_manifests"] += 1
            for i, row in enumerate(self.rows(manifest, INPUT_FIELDS), 2):
                for field in INPUT_FIELDS:
                    self.reference(row.get(field, ""), f"{manifest.relative_to(archive)}:{i}:{field}")
        for path in sorted(archive.glob("results/*/*/run.json")):
            self.counts["run_metadata_files"] += 1
            try:
                meta = json.loads(path.read_text())
                self.reference(meta.get("input_manifest", ""), f"{path.relative_to(archive)}:input_manifest")
                for key in ("raw_data_dir", "processed_data_dir"):
                    value = meta.get(key, "")
                    if not self.safe(value, f"{path.relative_to(archive)}:{key}"):
                        continue
                    if not (archive / value).is_dir():
                        self.error(f"Missing run directory in {path.relative_to(archive)}:{key}: {value}")
            except (OSError, ValueError, TypeError) as exc:
                self.error(f"Invalid run metadata {path.relative_to(archive)}: {exc}")

    def version(self) -> None:
        base = self.root / "github"
        try:
            with (base / "pyproject.toml").open("rb") as stream:
                self.versions["pyproject"] = tomllib.load(stream)["project"]["version"]
            tree = ast.parse((base / "argus/__init__.py").read_text())
            assignments = [n.value for n in tree.body if isinstance(n, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == "__version__" for t in n.targets)]
            if len(assignments) != 1:
                raise ValueError("Expected one literal __version__ assignment")
            self.versions["python"] = ast.literal_eval(assignments[0])
            matches = re.findall(r'^version:\s*[\"\']?([^\"\'\s#]+)[\"\']?\s*$',
                                 (base / "CITATION.cff").read_text(), re.MULTILINE)
            if len(matches) != 1:
                raise ValueError("Expected one scalar CFF version")
            self.versions["citation"] = matches[0]
            if len(set(self.versions.values())) != 1:
                self.error(f"Version mismatch: {self.versions}")
        except (OSError, ValueError, KeyError, SyntaxError, TypeError) as exc:
            self.error(f"Cannot verify versions: {exc}")

    def run(self) -> dict:
        self.scan_tree()
        self.manifests()
        self.exclusions()
        self.crossrefs()
        self.version()
        return {"passed": not self.errors,
                "status": "passed" if not self.errors else "failed",
                "counts": dict(self.counts), "versions": self.versions,
                "unique_included_references": len(self.references["included"]),
                "unique_intentionally_external_references": len(self.references["external"]),
                "excluded_assets_without_index_references": sorted(set(self.excluded)-self.references["external"]),
                "errors": sorted(set(self.errors)),
                "scope": "Manifest bytes and sizes, path safety, explicit absent-asset registration, cross-reference resolution, and version consistency. This does not clear redistribution rights, verify scientific metrics, or establish full retraining reproducibility."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = Verification(args.root).run()
    encoded = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    print(encoded, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
