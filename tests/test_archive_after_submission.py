"""Tests for the non-destructive post-submission archive script."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "archive_after_submission.py"


def make_sample_project(root: Path) -> None:
    (root / "1_paper").mkdir(parents=True)
    (root / "2_project" / "argus").mkdir(parents=True)
    (root / "2_project" / "data").mkdir(parents=True)
    (root / "2_project" / "__pycache__").mkdir(parents=True)
    (root / "1_paper" / "manuscript.tex").write_text("Public paper.\n", encoding="utf-8")
    (root / "2_project" / "argus" / "main.py").write_text("print('ok')\n", encoding="utf-8")
    (root / "2_project" / "data" / "table.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    (root / "2_project" / ".env").write_text("API_KEY='private-value'\n", encoding="utf-8")
    (root / "2_project" / "contact.txt").write_text(
        "Contact: anonymous@example.invalid\n", encoding="utf-8"
    )
    (root / "2_project" / "__pycache__" / "cache.pyc").write_bytes(b"cache")
    (root / "AGENTS.md").write_text("Internal workflow notes.\n", encoding="utf-8")
    (root / "CLAUDE.md").write_text("Internal workflow notes.\n", encoding="utf-8")


def test_builds_separate_public_and_private_archives(tmp_path: Path) -> None:
    source = tmp_path / "source"
    output = tmp_path / "archives"
    make_sample_project(source)

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--source-root",
            str(source),
            "--output-dir",
            str(output),
            "--name",
            "test_archive",
            "--mode",
            "both",
            "--execute",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    root = output / "test_archive"
    public = root / "PUBLIC_CANDIDATE" / "project"
    private = root / "PRIVATE_ARCHIVE" / "project"

    assert (public / "1_paper" / "manuscript.tex").exists()
    assert (public / "2_project" / "argus" / "main.py").exists()
    assert (public / "2_project" / "data" / "table.csv").exists()
    assert not (public / "2_project" / ".env").exists()
    assert not (public / "2_project" / "contact.txt").exists()
    assert not (public / "AGENTS.md").exists()

    assert (private / "2_project" / ".env").exists()
    assert (private / "2_project" / "contact.txt").exists()
    assert (private / "AGENTS.md").exists()
    assert not (private / "2_project" / "__pycache__" / "cache.pyc").exists()

    assert (root / "PUBLIC_CANDIDATE" / "SHA256SUMS.txt").exists()
    assert (root / "PRIVATE_ARCHIVE" / "SHA256SUMS.txt").exists()
    assert (root / "PUBLIC_CANDIDATE" / "PRIVACY_REPORT.json").exists()


def test_rejects_output_inside_source_project(tmp_path: Path) -> None:
    source = tmp_path / "source"
    make_sample_project(source)

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--source-root",
            str(source),
            "--output-dir",
            str(source / "archive"),
            "--name",
            "unsafe",
            "--execute",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "outside the source project" in result.stderr
    assert not (source / "archive").exists()


def test_allows_explicit_in_project_output_without_recursion(tmp_path: Path) -> None:
    source = tmp_path / "source"
    output = source / "1_paper" / "submission_package"
    make_sample_project(source)
    output.mkdir(parents=True)
    (output / "old_file.txt").write_text("Do not archive this folder.\n", encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--source-root",
            str(source),
            "--output-dir",
            str(output),
            "--name",
            "safe_inside",
            "--mode",
            "public",
            "--allow-inside-source",
            "--execute",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    public_project = output / "safe_inside" / "PUBLIC_CANDIDATE" / "project"
    assert (public_project / "1_paper" / "manuscript.tex").exists()
    assert not (public_project / "1_paper" / "submission_package").exists()
