#!/usr/bin/env python3
"""Create separate, non-destructive post-submission archives for Argus.

The source project is treated as read-only. By default the command only prints
a plan. Passing ``--execute`` creates:

1. ``PUBLIC_CANDIDATE``: paper, code, data, and results with obvious private
   paths/content removed. This is a review candidate, not an automatic release.
2. ``PRIVATE_ARCHIVE``: a fuller internal archive that may contain private
   information.

Both bundles contain SHA-256 manifests and privacy/review reports. The output
directory must be outside the source project, and an existing archive is never
overwritten.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable


DEFAULT_ENTRIES = ("1_paper", "2_project", "AGENTS.md", "CLAUDE.md")

# Files that do not help reproduce or preserve the project.
SKIP_DIR_NAMES = {
    ".git",
    ".hg",
    ".svn",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "0A_FileOutput",
    "matplotlib_cache",
    "node_modules",
    "xdg_cache",
}
SKIP_FILE_NAMES = {".DS_Store"}
SKIP_SUFFIXES = {
    ".aux",
    ".blg",
    ".fdb_latexmk",
    ".fls",
    ".lof",
    ".log",
    ".lot",
    ".out",
    ".pyc",
    ".pyo",
    ".synctex.gz",
    ".toc",
}

# The public candidate excludes these internal/history locations by default.
PRIVATE_DIR_TOKENS = {
    "0timemachine",
    "confidential",
    "internal",
    "notes",
    "personal",
    "private",
    "trash",
}
PRIVATE_FILE_GLOBS = (
    ".env",
    ".env.*",
    "*.key",
    "*.pem",
    "*.p12",
    "*.pfx",
    "*credential*",
    "*private*",
    "*secret*",
    "*token*",
    "AGENTS.md",
    "CLAUDE.md",
)

TEXT_SUFFIXES = {
    "",
    ".cfg",
    ".csv",
    ".ini",
    ".ipynb",
    ".json",
    ".jsonl",
    ".md",
    ".py",
    ".rst",
    ".sh",
    ".tex",
    ".toml",
    ".tsv",
    ".txt",
    ".yaml",
    ".yml",
}
MANUAL_REVIEW_SUFFIXES = {
    ".7z",
    ".ai",
    ".doc",
    ".docx",
    ".gz",
    ".mat",
    ".pdf",
    ".pkl",
    ".ppt",
    ".pptx",
    ".pt",
    ".pth",
    ".rar",
    ".xls",
    ".xlsx",
    ".zip",
}
MAX_TEXT_SCAN_BYTES = 20 * 1024 * 1024

# Only rule names, never matched values, are written to the report.
CONTENT_RULES = {
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "openai_key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "github_token": re.compile(r"\bgh(?:p|o|u|s|r)_[A-Za-z0-9]{20,}\b"),
    "credential_assignment": re.compile(
        r"""(?ix)
        \b(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|
        password|passwd)\b\s*[:=]\s*["'][^"' \t\r\n]{8,}["']
        """
    ),
    "email_address": re.compile(
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE
    ),
    "absolute_home_path": re.compile(r"/(?:Users|home)/[^/\s\"']+/"),
}


@dataclass(frozen=True)
class FileRecord:
    relative_path: str
    size_bytes: int
    sha256: str = ""


@dataclass(frozen=True)
class Finding:
    relative_path: str
    reason: str


@dataclass
class ArchivePlan:
    private_files: list[Path]
    public_files: list[Path]
    skipped: list[Finding]
    public_excluded: list[Finding]
    manual_review: list[Finding]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    script_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Build separate public-candidate and private Argus archives."
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=script_root,
        help="Argus workspace root (default: inferred from this script).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Parent directory for the new archive; must be outside source-root.",
    )
    parser.add_argument(
        "--name",
        help="Archive folder name (default: Argus_submission_archive_YYYYMMDD_HHMMSS).",
    )
    parser.add_argument(
        "--mode",
        choices=("both", "public", "private"),
        default="both",
        help="Which bundle(s) to create (default: both).",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually copy files. Without this flag, only print the plan.",
    )
    parser.add_argument(
        "--allow-inside-source",
        action="store_true",
        help=(
            "Allow output below source-root. The whole output-dir is then "
            "automatically excluded from collection to prevent recursion."
        ),
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="GLOB",
        help="Extra project-relative glob to exclude from both bundles; repeatable.",
    )
    parser.add_argument(
        "--private-pattern",
        action="append",
        default=[],
        metavar="GLOB",
        help="Extra project-relative glob to exclude only from public candidate; repeatable.",
    )
    return parser.parse_args(argv)


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def validate_locations(
    source_root: Path,
    output_dir: Path,
    name: str,
    allow_inside_source: bool = False,
) -> Path:
    source_root = source_root.resolve()
    output_dir = output_dir.expanduser().resolve()
    if not source_root.is_dir():
        raise ValueError(f"Source root does not exist: {source_root}")
    if (
        output_dir == source_root
        or is_within(output_dir, source_root)
    ) and not allow_inside_source:
        raise ValueError(
            "Output directory must be outside the source project so the original "
            "project cannot be changed or recursively archived. Use "
            "--allow-inside-source only for an explicitly chosen in-project "
            "submission folder."
        )
    if not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError("--name must be one safe folder name, not a path.")
    archive_root = output_dir / name
    if archive_root.exists():
        raise FileExistsError(
            f"Archive already exists and will not be overwritten: {archive_root}"
        )
    return archive_root


def normalized_suffix(path: Path) -> str:
    lower = path.name.lower()
    if lower.endswith(".synctex.gz"):
        return ".synctex.gz"
    return path.suffix.lower()


def matches_any(relative: str, patterns: Iterable[str]) -> bool:
    normalized = relative.replace(os.sep, "/")
    return any(fnmatch.fnmatch(normalized, pattern) for pattern in patterns)


def skip_reason(relative_path: Path, extra_excludes: Iterable[str]) -> str | None:
    parts = relative_path.parts
    if any(part in SKIP_DIR_NAMES for part in parts[:-1]):
        return "generated/cache/version-control directory"
    if relative_path.name in SKIP_FILE_NAMES:
        return "operating-system metadata"
    if normalized_suffix(relative_path) in SKIP_SUFFIXES:
        return "generated build/cache file"
    if matches_any(relative_path.as_posix(), extra_excludes):
        return "matched user --exclude rule"
    return None


def public_path_reason(relative_path: Path, private_patterns: Iterable[str]) -> str | None:
    lower_parts = tuple(part.lower() for part in relative_path.parts)
    if any(part in PRIVATE_DIR_TOKENS for part in lower_parts[:-1]):
        return "internal/private/history directory"
    lower_name = relative_path.name.lower()
    if any(fnmatch.fnmatch(lower_name, pattern.lower()) for pattern in PRIVATE_FILE_GLOBS):
        return "sensitive filename pattern"
    if matches_any(relative_path.as_posix(), private_patterns):
        return "matched user --private-pattern rule"
    return None


def scan_text_file(path: Path) -> set[str]:
    findings: set[str] = set()
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), ""):
            if not chunk:
                break
            for rule_name, pattern in CONTENT_RULES.items():
                if rule_name not in findings and pattern.search(chunk):
                    findings.add(rule_name)
    return findings


def privacy_content_reasons(path: Path) -> tuple[list[str], str | None]:
    suffix = normalized_suffix(path)
    size = path.stat().st_size
    if suffix in TEXT_SUFFIXES and size <= MAX_TEXT_SCAN_BYTES:
        return sorted(scan_text_file(path)), None
    if suffix in TEXT_SUFFIXES:
        return [], "large text file was not content-scanned"
    if suffix in MANUAL_REVIEW_SUFFIXES:
        return [], f"binary/archive format requires manual review ({suffix or 'no suffix'})"
    return [], "unrecognized binary format requires manual review"


def collect_plan(
    source_root: Path,
    extra_excludes: Iterable[str],
    private_patterns: Iterable[str],
) -> ArchivePlan:
    private_files: list[Path] = []
    public_files: list[Path] = []
    skipped: list[Finding] = []
    public_excluded: list[Finding] = []
    manual_review: list[Finding] = []

    for entry_name in DEFAULT_ENTRIES:
        entry = source_root / entry_name
        if not entry.exists():
            skipped.append(Finding(entry_name, "default entry is absent"))
            continue
        paths = [entry] if entry.is_file() else entry.rglob("*")
        for path in paths:
            if path.is_dir():
                continue
            relative = path.relative_to(source_root)
            if path.is_symlink():
                skipped.append(Finding(relative.as_posix(), "symbolic link was not followed"))
                continue
            reason = skip_reason(relative, extra_excludes)
            if reason:
                skipped.append(Finding(relative.as_posix(), reason))
                continue

            private_files.append(path)
            path_reason = public_path_reason(relative, private_patterns)
            if path_reason:
                public_excluded.append(Finding(relative.as_posix(), path_reason))
                continue

            content_reasons, review_reason = privacy_content_reasons(path)
            if content_reasons:
                public_excluded.append(
                    Finding(
                        relative.as_posix(),
                        "content rule(s): " + ", ".join(content_reasons),
                    )
                )
                continue
            public_files.append(path)
            if review_reason:
                manual_review.append(Finding(relative.as_posix(), review_reason))

    private_files.sort(key=lambda item: item.relative_to(source_root).as_posix())
    public_files.sort(key=lambda item: item.relative_to(source_root).as_posix())
    return ArchivePlan(
        private_files=private_files,
        public_files=public_files,
        skipped=sorted(skipped, key=lambda item: item.relative_path),
        public_excluded=sorted(public_excluded, key=lambda item: item.relative_path),
        manual_review=sorted(manual_review, key=lambda item: item.relative_path),
    )


def total_size(paths: Iterable[Path]) -> int:
    return sum(path.stat().st_size for path in paths)


def human_size(size: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def copy_with_sha256(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with source.open("rb") as src, destination.open("wb") as dst:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
            dst.write(chunk)
    shutil.copystat(source, destination, follow_symlinks=False)
    return digest.hexdigest()


def copy_bundle(
    source_root: Path,
    bundle_root: Path,
    paths: Iterable[Path],
) -> list[FileRecord]:
    records: list[FileRecord] = []
    for source in paths:
        relative = source.relative_to(source_root)
        destination = bundle_root / "project" / relative
        checksum = copy_with_sha256(source, destination)
        records.append(
            FileRecord(
                relative_path=relative.as_posix(),
                size_bytes=source.stat().st_size,
                sha256=checksum,
            )
        )
    return records


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_manifest(path: Path, records: Iterable[FileRecord]) -> None:
    lines = [f"{record.sha256}  project/{record.relative_path}" for record in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_overview(
    path: Path,
    bundle_name: str,
    file_count: int,
    byte_count: int,
    public_candidate: bool,
) -> None:
    warning = (
        "\n## Release warning\n\n"
        "This is a **PUBLIC CANDIDATE**, not a certified anonymized release. "
        "Review `PRIVACY_REPORT.json`, especially every `manual_review` entry, "
        "and check data/model licenses before publishing.\n"
        if public_candidate
        else "\n## Privacy warning\n\n"
        "This private archive may contain personal information, credentials, "
        "internal notes, and non-redistributable data. Store it securely and do "
        "not publish it.\n"
    )
    path.write_text(
        f"# {bundle_name}\n\n"
        f"- Files: {file_count:,}\n"
        f"- Size: {human_size(byte_count)}\n"
        "- Original project: read-only during archive creation\n"
        "- Preserved layout: `project/1_paper/` and `project/2_project/`\n"
        "- Integrity list: `SHA256SUMS.txt`\n"
        f"{warning}"
        "\n## Suggested checks\n\n"
        "1. Confirm the final submitted paper and supplementary files are present.\n"
        "2. Run the commands in `project/2_project/README_REPRODUCE.md`.\n"
        "3. Confirm every dataset and pretrained model permits redistribution.\n"
        "4. Verify hashes with `shasum -a 256 -c SHA256SUMS.txt` from this folder.\n",
        encoding="utf-8",
    )


def execute_archive(
    source_root: Path,
    archive_root: Path,
    plan: ArchivePlan,
    mode: str,
) -> None:
    archive_root.mkdir(parents=True)
    report_root = archive_root / "REPORTS"
    report_root.mkdir()

    write_json(report_root / "SKIPPED_FILES.json", [asdict(item) for item in plan.skipped])
    write_json(
        report_root / "PUBLIC_EXCLUDED_FILES.json",
        [asdict(item) for item in plan.public_excluded],
    )
    write_json(
        report_root / "PUBLIC_MANUAL_REVIEW.json",
        [asdict(item) for item in plan.manual_review],
    )

    if mode in {"both", "public"}:
        public_root = archive_root / "PUBLIC_CANDIDATE"
        public_root.mkdir()
        records = copy_bundle(source_root, public_root, plan.public_files)
        write_manifest(public_root / "SHA256SUMS.txt", records)
        write_json(public_root / "FILE_MANIFEST.json", [asdict(item) for item in records])
        write_json(
            public_root / "PRIVACY_REPORT.json",
            {
                "status": "manual_review_required" if plan.manual_review else "automated_scan_complete",
                "excluded": [asdict(item) for item in plan.public_excluded],
                "manual_review": [asdict(item) for item in plan.manual_review],
                "limitations": [
                    "Automated scanning cannot prove that a bundle is anonymous or safe to release.",
                    "Binary/archive files and large text files require manual inspection.",
                    "Licensing and third-party redistribution rights are not inferred.",
                ],
            },
        )
        write_overview(
            public_root / "README_FIRST.md",
            "Argus public release candidate",
            len(records),
            sum(item.size_bytes for item in records),
            public_candidate=True,
        )

    if mode in {"both", "private"}:
        private_root = archive_root / "PRIVATE_ARCHIVE"
        private_root.mkdir()
        records = copy_bundle(source_root, private_root, plan.private_files)
        write_manifest(private_root / "SHA256SUMS.txt", records)
        write_json(private_root / "FILE_MANIFEST.json", [asdict(item) for item in records])
        write_overview(
            private_root / "README_FIRST.md",
            "Argus private complete archive",
            len(records),
            sum(item.size_bytes for item in records),
            public_candidate=False,
        )

    write_json(
        report_root / "ARCHIVE_SUMMARY.json",
        {
            "created_at": datetime.now().astimezone().isoformat(),
            "source_root": str(source_root),
            "mode": mode,
            "private_file_count": len(plan.private_files),
            "private_size_bytes": total_size(plan.private_files),
            "public_file_count": len(plan.public_files),
            "public_size_bytes": total_size(plan.public_files),
            "public_excluded_count": len(plan.public_excluded),
            "public_manual_review_count": len(plan.manual_review),
            "skipped_count": len(plan.skipped),
        },
    )


def print_plan(plan: ArchivePlan, archive_root: Path, mode: str, execute: bool) -> None:
    print(f"Source files for private archive: {len(plan.private_files):,} "
          f"({human_size(total_size(plan.private_files))})")
    print(f"Files in public candidate: {len(plan.public_files):,} "
          f"({human_size(total_size(plan.public_files))})")
    print(f"Excluded from public candidate: {len(plan.public_excluded):,}")
    print(f"Public files requiring manual review: {len(plan.manual_review):,}")
    print(f"Generated/cache/symlink files skipped: {len(plan.skipped):,}")
    print(f"Mode: {mode}")
    print(f"Destination: {archive_root}")
    if not execute:
        print("Dry run only. Add --execute to create the archive.")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source_root = args.source_root.expanduser().resolve()
    name = args.name or f"Argus_submission_archive_{datetime.now():%Y%m%d_%H%M%S}"
    try:
        output_dir = args.output_dir.expanduser().resolve()
        archive_root = validate_locations(
            source_root,
            output_dir,
            name,
            allow_inside_source=args.allow_inside_source,
        )
        extra_excludes = list(args.exclude)
        if output_dir == source_root:
            raise ValueError("The workspace root itself cannot be used as output-dir.")
        if is_within(output_dir, source_root):
            output_relative = output_dir.relative_to(source_root).as_posix()
            extra_excludes.extend((output_relative, f"{output_relative}/**"))
        plan = collect_plan(source_root, extra_excludes, args.private_pattern)
        print_plan(plan, archive_root, args.mode, args.execute)
        if args.execute:
            execute_archive(source_root, archive_root, plan, args.mode)
            print(f"Archive created: {archive_root}")
        return 0
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
