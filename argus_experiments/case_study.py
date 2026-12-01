"""Utilities for real benchmark case studies without gold labels."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .auditors import ArgusFullAuditor, AuditorConfig, build_default_auditors, audit_many
from .case_agents import released_case_steps, write_case_agent_artifacts
from .io_utils import ensure_dir, write_json, write_jsonl
from .repair import evaluate_repair_strategies


REQUIRED_COLUMNS = {
    "record_id",
    "split",
    "enzyme_id",
    "substrate_id",
    "reaction_id",
    "sequence_cluster",
    "source_doi",
    "campaign_id",
    "assay_id",
    "label_pipeline_id",
}


def audit_csv_case_study(
    dataset_path: str | Path,
    output_dir: str | Path,
    split_col: str = "split",
    max_train_matches_per_test_type: int = 3,
    benchmark_name: str | None = None,
) -> dict:
    """Run rule-based Argus audit diagnostics on a real CSV benchmark.

    This function does not compute precision/recall because real benchmarks do
    not ship with pair-level gold labels. It exports inspectable findings,
    leakage type counts, affected-test coverage, and repair diagnostics.
    """

    output = ensure_dir(output_dir)
    prediction_dir = ensure_dir(output / "predictions")

    df = pd.read_csv(dataset_path, low_memory=False)
    df = _normalize_case_study_df(df, split_col=split_col)
    normalized_path = output / "normalized_input.csv"
    df.to_csv(normalized_path, index=False)

    auditors = build_default_auditors(max_train_matches_per_test_type=max_train_matches_per_test_type)
    predictions = audit_many(df, auditors, split_col="split")
    for auditor, findings in predictions.items():
        write_jsonl(prediction_dir / f"{auditor}.jsonl", [item.to_dict() for item in findings])

    argus_findings = predictions[ArgusFullAuditor.name]
    finding_rows = [item.to_dict() for item in argus_findings]
    findings_df = pd.DataFrame(finding_rows)
    if not findings_df.empty:
        findings_df.to_csv(output / "argus_findings.csv", index=False)
        by_type = findings_df.groupby("leakage_type").size().reset_index(name="findings")
        by_type = by_type.sort_values("findings", ascending=False)
    else:
        by_type = pd.DataFrame(columns=["leakage_type", "findings"])
    by_type.to_csv(output / "argus_findings_by_type.csv", index=False)

    affected_tests = sorted({item.test_record_id for item in argus_findings})
    n_test = int((df["split"] == "test").sum())
    contamination_proxy = len(affected_tests) / max(n_test, 1)

    repair_summary, assignments = evaluate_repair_strategies(
        df,
        original_gold_pairs=len(argus_findings),
        test_ratio=max(n_test / max(len(df), 1), 0.2),
        max_train_matches_per_test_type=max_train_matches_per_test_type,
        leakage_types={item.leakage_type for item in argus_findings},
    )
    repair_summary.to_csv(output / "repair_diagnostics.csv", index=False)

    repaired_splits = df[["record_id", "split"]].copy()
    for strategy, assignment in assignments.items():
        repaired_splits[strategy] = assignment.values
    repaired_splits.to_csv(output / "repaired_splits.csv", index=False)

    report = {
        "benchmark_name": benchmark_name or infer_benchmark_name(dataset_path, output_dir),
        "dataset_path": str(dataset_path),
        "normalized_input": str(normalized_path),
        "n_records": int(len(df)),
        "n_train": int((df["split"] == "train").sum()),
        "n_test": n_test,
        "argus_findings": len(argus_findings),
        "affected_test_records": len(affected_tests),
        "contamination_proxy": contamination_proxy,
        "missing_recommended_columns": sorted(REQUIRED_COLUMNS - set(df.columns)),
        "artifacts": {
            "argus_findings": str(output / "argus_findings.csv"),
            "argus_findings_by_type": str(output / "argus_findings_by_type.csv"),
            "repair_diagnostics": str(output / "repair_diagnostics.csv"),
            "repaired_splits": str(output / "repaired_splits.csv"),
        },
    }
    write_json(output / "case_study_report.json", report)
    agent_artifacts = write_case_agent_artifacts(
        benchmark_name=report["benchmark_name"],
        output_dir=output,
        steps=released_case_steps(
            benchmark_name=report["benchmark_name"],
            inventory_artifacts={
                "source_dataset": dataset_path,
            },
            schema_artifacts={
                "normalized_input": normalized_path,
            },
            protocol_artifacts={
                "case_study_report": output / "case_study_report.json",
            },
            dependency_artifacts={
                "argus_findings": output / "argus_findings.csv",
                "argus_findings_by_type": output / "argus_findings_by_type.csv",
                "predictions": prediction_dir,
            },
            diagnostic_artifacts={
                "repair_diagnostics": output / "repair_diagnostics.csv",
                "repaired_splits": output / "repaired_splits.csv",
            },
            reporting_artifacts={
                "case_study_report": output / "case_study_report.json",
            },
            metrics={
                "records": report["n_records"],
                "tasks": 1,
                "argus_findings": report["argus_findings"],
                "affected_test_fraction": report["contamination_proxy"],
                "protocol_status": "released_or_reconstructed_record_split",
            },
            protocol_detail={
                "split_column": "split",
                "n_train": report["n_train"],
                "n_test": report["n_test"],
            },
            dependency_detail={
                "affected_test_records": report["affected_test_records"],
                "missing_recommended_columns": report["missing_recommended_columns"],
            },
            diagnostic_detail={
                "repair_strategies": list(assignments),
            },
        ),
    )
    report["artifacts"].update(agent_artifacts)
    write_json(output / "case_study_report.json", report)
    return report


def _normalize_case_study_df(df: pd.DataFrame, split_col: str) -> pd.DataFrame:
    normalized = df.copy()
    if split_col != "split":
        normalized["split"] = normalized[split_col]
    if "record_id" not in normalized.columns:
        normalized.insert(0, "record_id", [f"R{i:05d}" for i in range(len(normalized))])
    normalized["split"] = normalized["split"].astype(str).str.lower()
    normalized["split"] = normalized["split"].replace({"validation": "val", "dev": "val"})
    normalized = normalized[normalized["split"].isin({"train", "test", "val"})].reset_index(drop=True)
    return normalized


def infer_benchmark_name(dataset_path: str | Path, output_dir: str | Path) -> str:
    candidates = [Path(output_dir).name, Path(dataset_path).stem]
    known = {
        "dlkcat": "DLKcat",
        "dlkcat_argus": "DLKcat",
        "unikp": "UniKP",
        "catpred": "CatPred",
        "catapro": "CataPro",
    }
    for candidate in candidates:
        key = candidate.lower()
        if key in known:
            return known[key]
    return candidates[0]
