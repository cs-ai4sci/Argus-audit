#!/usr/bin/env python3
"""Build benchmark-quality diagnostics for Argus condition-controlled subsets.

The experiment compares three benchmark candidates for each evidence table:

1. the original pooled evidence table,
2. size-matched random subsets with the same subset-size distribution as Argus,
3. Argus condition-controlled subsets.

The goal is to test whether Argus improves benchmark *quality* for fair
comparison, not whether it increases model scores.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONSTRUCTION_DIR = PROJECT_ROOT / "outputs" / "construction" / "condition_controlled_experiment"
SUMMARY_PATH = CONSTRUCTION_DIR / "condition_controlled_construction_summary.csv"
DEFAULT_OUTPUT_DIR = CONSTRUCTION_DIR / "benchmark_quality_diagnostics"
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "outputs" / "matplotlib_cache"))

PLACEHOLDERS = {
    "",
    "nan",
    "none",
    "null",
    "na",
    "n/a",
    "unknown",
    "source_unknown",
    "unknown_source",
    "assay_unknown",
}

COHORT_ORDER = ["Original pooled table", "Size-matched random subsets", "Argus condition-controlled subsets"]
COHORT_SHORT = {
    "Original pooled table": "Original",
    "Size-matched random subsets": "Random",
    "Argus condition-controlled subsets": "Argus",
}
COHORT_COLORS = {
    "Original pooled table": "#9e9e9e",
    "Size-matched random subsets": "#d55e00",
    "Argus condition-controlled subsets": "#2f5597",
}


@dataclass(frozen=True)
class CaseArtifacts:
    case_id: str
    benchmark: str
    case_dir: Path
    canonical: pd.DataFrame
    subset_rows: pd.DataFrame
    subset_cards: pd.DataFrame
    grouping_fields: list[str]
    variant_field: str
    min_subset_records: int
    min_unique_variants: int


def main() -> None:
    parser = argparse.ArgumentParser(description="Build original/random/Argus benchmark-quality diagnostics.")
    parser.add_argument("--summary", default=str(SUMMARY_PATH), help="Construction summary CSV.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Diagnostics output directory.")
    parser.add_argument("--random-repeats", type=int, default=50, help="Number of size-matched random repeats.")
    parser.add_argument("--seed", type=int, default=20260706, help="Deterministic random seed.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    package = run_quality_diagnostics(
        summary_path=Path(args.summary),
        output_dir=output_dir,
        random_repeats=args.random_repeats,
        seed=args.seed,
    )

    print("Benchmark-quality diagnostics complete.")
    for key in [
        "summary_csv",
        "unit_metrics_csv",
        "random_replicate_csv",
        "paper_table_md",
        "paper_table_tex",
        "figure_png",
        "figure_svg",
        "figure_pdf",
        "report_json",
    ]:
        print(f"Wrote {package[key]}")


def run_quality_diagnostics(summary_path: Path, output_dir: Path, random_repeats: int, seed: int) -> dict[str, str]:
    summary = pd.read_csv(summary_path)
    all_units: list[pd.DataFrame] = []
    all_random_replicates: list[pd.DataFrame] = []
    all_summaries: list[dict[str, Any]] = []

    for _, row in summary.iterrows():
        case = load_case_artifacts(row)
        unit_metrics, cohort_summary, random_replicate_summary = evaluate_case(case, random_repeats, seed)
        all_units.append(unit_metrics)
        all_summaries.extend(cohort_summary)
        all_random_replicates.append(random_replicate_summary)

    unit_df = pd.concat(all_units, ignore_index=True)
    summary_df = pd.DataFrame(all_summaries)
    random_df = pd.concat(all_random_replicates, ignore_index=True)
    paper_df = build_paper_summary(summary_df)

    summary_csv = output_dir / "benchmark_quality_summary.csv"
    unit_csv = output_dir / "benchmark_quality_unit_metrics.csv"
    random_csv = output_dir / "benchmark_quality_random_replicates.csv"
    paper_csv = output_dir / "benchmark_quality_paper_summary.csv"
    paper_md = output_dir / "table_benchmark_quality_diagnostics.md"
    paper_tex = output_dir / "table_benchmark_quality_diagnostics.tex"
    fig_png = output_dir / "fig_benchmark_quality_diagnostics.png"
    fig_svg = output_dir / "fig_benchmark_quality_diagnostics.svg"
    fig_pdf = output_dir / "fig_benchmark_quality_diagnostics.pdf"
    report_json = output_dir / "benchmark_quality_report.json"

    summary_df.to_csv(summary_csv, index=False)
    unit_df.to_csv(unit_csv, index=False)
    random_df.to_csv(random_csv, index=False)
    paper_df.to_csv(paper_csv, index=False)
    paper_md.write_text(make_markdown_table(paper_df), encoding="utf-8")
    paper_tex.write_text(make_latex_table(paper_df), encoding="utf-8")
    make_figure(summary_df, png_path=fig_png, svg_path=fig_svg, pdf_path=fig_pdf)

    report = {
        "summary_csv": str(summary_csv),
        "unit_metrics_csv": str(unit_csv),
        "random_replicate_csv": str(random_csv),
        "paper_summary_csv": str(paper_csv),
        "paper_table_md": str(paper_md),
        "paper_table_tex": str(paper_tex),
        "figure_png": str(fig_png),
        "figure_svg": str(fig_svg),
        "figure_pdf": str(fig_pdf),
        "random_repeats": random_repeats,
        "seed": seed,
        "interpretation": [
            "The random baseline is size-matched to Argus: each repeat samples the same total number of records and partitions them into the same subset-size distribution.",
            "Matched-context consistency measures whether records within a benchmark unit share the grouping fields used by Argus.",
            "Context values per field is a lower-is-better heterogeneity diagnostic; Argus should approach one because each retained unit is condition-controlled.",
            "Valid benchmark unit rate requires enough records, enough unique variants, enough numeric labels, and full matched-context consistency.",
            "The experiment evaluates benchmark-quality diagnostics rather than model performance superiority.",
        ],
    }
    report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_json"] = str(report_json)
    return report


def load_case_artifacts(summary_row: pd.Series) -> CaseArtifacts:
    case_dir = Path(str(summary_row["case_output_dir"]))
    canonical = pd.read_csv(case_dir / "canonical_construction_table.csv")
    subset_rows = pd.read_csv(case_dir / "condition_controlled_subsets.csv")
    subset_cards = pd.read_csv(case_dir / "condition_controlled_subset_cards.csv")
    metrics = pd.read_csv(case_dir / "construction_metrics.csv").iloc[0]
    grouping_fields = [
        field
        for field in str(metrics.get("grouping_fields", "")).split(";")
        if field and field in canonical.columns
    ]
    variant_field = str(metrics.get("variant_field", ""))
    if not variant_field or variant_field not in canonical.columns:
        variant_field = select_variant_field(canonical)
    canonical, subset_rows, variant_field = add_variant_key(canonical, subset_rows, variant_field)
    return CaseArtifacts(
        case_id=str(summary_row["case_id"]),
        benchmark=str(summary_row["benchmark"]),
        case_dir=case_dir,
        canonical=canonical,
        subset_rows=subset_rows,
        subset_cards=subset_cards,
        grouping_fields=grouping_fields,
        variant_field=variant_field,
        min_subset_records=int(metrics.get("min_subset_records", 6)),
        min_unique_variants=int(metrics.get("min_unique_variants", 3)),
    )


def evaluate_case(
    case: CaseArtifacts,
    random_repeats: int,
    seed: int,
) -> tuple[pd.DataFrame, list[dict[str, Any]], pd.DataFrame]:
    unit_frames: list[pd.DataFrame] = []
    cohort_summaries: list[dict[str, Any]] = []
    random_replicates: list[dict[str, Any]] = []

    original_units = compute_original_units(case)
    unit_frames.append(original_units)
    cohort_summaries.append(summarize_units(original_units, case, "Original pooled table", random_repeats=0))

    argus_units = compute_argus_units(case)
    unit_frames.append(argus_units)
    cohort_summaries.append(
        summarize_units(argus_units, case, "Argus condition-controlled subsets", random_repeats=0)
    )

    random_unit_frames = []
    rng = np.random.default_rng(seed + stable_int(case.case_id))
    subset_sizes = argus_units["n_records"].astype(int).tolist()
    for repeat in range(random_repeats):
        repeat_units = compute_random_units(case, subset_sizes, rng, repeat)
        random_unit_frames.append(repeat_units)
        random_replicates.append(
            summarize_units(
                repeat_units,
                case,
                "Size-matched random subsets",
                random_repeats=random_repeats,
                replicate=repeat,
            )
        )

    random_units = pd.concat(random_unit_frames, ignore_index=True) if random_unit_frames else empty_unit_frame()
    unit_frames.append(random_units)
    random_replicate_df = pd.DataFrame(random_replicates)
    cohort_summaries.append(summarize_random_replicates(random_replicate_df, case, random_repeats))

    units = pd.concat(unit_frames, ignore_index=True)
    return units, cohort_summaries, random_replicate_df


def compute_original_units(case: CaseArtifacts) -> pd.DataFrame:
    working = case.canonical[analysis_columns(case)].copy()
    unit_ids = pd.Series(f"{case.case_id}_pooled", index=working.index)
    return compute_units_by_assignment(
        df=working,
        unit_ids=unit_ids,
        case=case,
        cohort="Original pooled table",
        replicate=-1,
    )


def compute_argus_units(case: CaseArtifacts) -> pd.DataFrame:
    if case.subset_rows.empty:
        return empty_unit_frame()
    working = case.subset_rows[["subset_id", *analysis_columns(case)]].copy()
    unit_ids = working["subset_id"].astype(str).copy()
    working = working.drop(columns=["subset_id"], errors="ignore")
    return compute_units_by_assignment(
        df=working,
        unit_ids=unit_ids,
        case=case,
        cohort="Argus condition-controlled subsets",
        replicate=-1,
    )


def compute_random_units(
    case: CaseArtifacts,
    subset_sizes: list[int],
    rng: np.random.Generator,
    repeat: int,
) -> pd.DataFrame:
    if not subset_sizes:
        return empty_unit_frame()
    total = int(sum(subset_sizes))
    if total > len(case.canonical):
        raise ValueError(f"Cannot sample {total} records from {len(case.canonical)} rows for {case.case_id}")
    shuffled = rng.permutation(len(case.canonical))[:total]
    rows = []
    start = 0
    for unit_index, size in enumerate(subset_sizes, start=1):
        _ = shuffled[start : start + size]
        start += size
        rows.extend([f"random_{repeat:03d}_{unit_index:04d}"] * size)
    working = case.canonical.iloc[shuffled][analysis_columns(case)].copy().reset_index(drop=True)
    unit_ids = pd.Series(rows, index=working.index)
    return compute_units_by_assignment(
        df=working,
        unit_ids=unit_ids,
        case=case,
        cohort="Size-matched random subsets",
        replicate=repeat,
    )


def compute_units_by_assignment(
    df: pd.DataFrame,
    unit_ids: pd.Series,
    case: CaseArtifacts,
    cohort: str,
    replicate: int,
) -> pd.DataFrame:
    if df.empty:
        return empty_unit_frame()
    working = df.copy()
    working["_unit_id"] = unit_ids.astype(str).to_numpy()
    grouped = working.groupby("_unit_id", sort=False, dropna=False)
    result = grouped.size().rename("n_records").to_frame()

    if case.variant_field and case.variant_field in working.columns:
        result["n_unique_variants"] = grouped[case.variant_field].nunique(dropna=False).astype(int)
    else:
        result["n_unique_variants"] = result["n_records"].astype(int)

    labels = pd.to_numeric(
        working["label_value"] if "label_value" in working.columns else pd.Series(np.nan, index=working.index),
        errors="coerce",
    )
    result["numeric_label_records"] = labels.notna().groupby(working["_unit_id"]).sum().astype(int)
    result["numeric_label_fraction"] = result["numeric_label_records"] / result["n_records"].replace(0, np.nan)

    context_fields = [field for field in case.grouping_fields if field in working.columns]
    if context_fields:
        present = pd.DataFrame(
            {field: clean_series(working[field]).map(is_present).astype(float) for field in context_fields},
            index=working.index,
        )
        result["record_context_completeness"] = present.mean(axis=1).groupby(working["_unit_id"]).mean()
        unique_counts = []
        consistency = []
        for field in context_fields:
            n_unique = clean_series(working[field]).groupby(working["_unit_id"], sort=False).nunique(dropna=False)
            unique_counts.append(n_unique.rename(field))
            consistency.append((n_unique == 1).astype(float).rename(field))
        unique_df = pd.concat(unique_counts, axis=1)
        consistency_df = pd.concat(consistency, axis=1)
        result["matched_context_consistency"] = consistency_df.mean(axis=1)
        result["mean_context_values_per_field"] = unique_df.mean(axis=1)
        result["max_context_values_per_field"] = unique_df.max(axis=1)
    else:
        result["record_context_completeness"] = np.nan
        result["matched_context_consistency"] = np.nan
        result["mean_context_values_per_field"] = np.nan
        result["max_context_values_per_field"] = np.nan

    for field, output in [("ph", "ph_range"), ("temperature", "temperature_range")]:
        values = extract_numeric_context(working, field)
        grouped_values = values.groupby(working["_unit_id"], sort=False)
        result[output] = grouped_values.max() - grouped_values.min()

    if "assay_id" in working.columns:
        result["assay_entropy"] = grouped["assay_id"].agg(categorical_entropy)
    else:
        result["assay_entropy"] = np.nan

    result["valid_benchmark_unit"] = (
        (result["n_records"] >= case.min_subset_records)
        & (result["n_unique_variants"] >= case.min_unique_variants)
        & (result["numeric_label_records"] >= case.min_subset_records)
        & (result["matched_context_consistency"] >= 1.0)
    )
    result = result.reset_index().rename(columns={"_unit_id": "unit_id"})
    result.insert(0, "replicate", replicate)
    result.insert(0, "cohort", cohort)
    result.insert(0, "benchmark", case.benchmark)
    result.insert(0, "case_id", case.case_id)
    result["context_fields"] = ";".join(context_fields)
    result["n_context_fields"] = len(context_fields)
    return result


def compute_unit_metric(
    df: pd.DataFrame,
    case: CaseArtifacts,
    cohort: str,
    unit_id: str,
    replicate: int,
) -> dict[str, Any]:
    context_fields = [field for field in case.grouping_fields if field in df.columns]
    n_records = int(len(df))
    n_unique_variants = int(clean_series(df[case.variant_field]).nunique(dropna=False)) if case.variant_field else n_records
    numeric_labels = pd.to_numeric(df.get("label_value", pd.Series(dtype=str)), errors="coerce")
    numeric_label_records = int(numeric_labels.notna().sum())

    completeness = context_completeness(df, context_fields)
    context_stats = context_consistency(df, context_fields)
    ph_range = numeric_range(extract_numeric_context(df, "ph"))
    temperature_range = numeric_range(extract_numeric_context(df, "temperature"))
    assay_entropy = categorical_entropy(df["assay_id"]) if "assay_id" in df.columns else np.nan

    valid = (
        n_records >= case.min_subset_records
        and n_unique_variants >= case.min_unique_variants
        and numeric_label_records >= case.min_subset_records
        and context_stats["matched_context_consistency"] >= 1.0
    )

    return {
        "case_id": case.case_id,
        "benchmark": case.benchmark,
        "cohort": cohort,
        "unit_id": unit_id,
        "replicate": replicate,
        "n_records": n_records,
        "n_unique_variants": n_unique_variants,
        "numeric_label_records": numeric_label_records,
        "numeric_label_fraction": safe_divide(numeric_label_records, n_records),
        "context_fields": ";".join(context_fields),
        "n_context_fields": len(context_fields),
        "record_context_completeness": completeness,
        "matched_context_consistency": context_stats["matched_context_consistency"],
        "mean_context_values_per_field": context_stats["mean_context_values_per_field"],
        "max_context_values_per_field": context_stats["max_context_values_per_field"],
        "ph_range": ph_range,
        "temperature_range": temperature_range,
        "assay_entropy": assay_entropy,
        "valid_benchmark_unit": bool(valid),
    }


def summarize_units(
    units: pd.DataFrame,
    case: CaseArtifacts,
    cohort: str,
    random_repeats: int,
    replicate: int | None = None,
) -> dict[str, Any]:
    if units.empty:
        return {
            "case_id": case.case_id,
            "benchmark": case.benchmark,
            "cohort": cohort,
            "replicate": -1 if replicate is None else replicate,
            "random_repeats": random_repeats,
            "records": 0,
            "benchmark_units": 0,
            "valid_units": 0,
            "valid_unit_rate": 0.0,
            "weighted_record_context_completeness": np.nan,
            "median_matched_context_consistency": np.nan,
            "median_context_values_per_field": np.nan,
            "median_ph_range": np.nan,
            "median_temperature_range": np.nan,
            "median_assay_entropy": np.nan,
            "median_numeric_label_fraction": np.nan,
        }

    weights = units["n_records"].astype(float)
    return {
        "case_id": case.case_id,
        "benchmark": case.benchmark,
        "cohort": cohort,
        "replicate": -1 if replicate is None else replicate,
        "random_repeats": random_repeats,
        "records": int(units["n_records"].sum()),
        "benchmark_units": int(len(units)),
        "valid_units": int(units["valid_benchmark_unit"].sum()),
        "valid_unit_rate": float(units["valid_benchmark_unit"].mean()),
        "weighted_record_context_completeness": weighted_mean(units["record_context_completeness"], weights),
        "median_matched_context_consistency": safe_median(units["matched_context_consistency"]),
        "median_context_values_per_field": safe_median(units["mean_context_values_per_field"]),
        "median_ph_range": safe_median(units["ph_range"]),
        "median_temperature_range": safe_median(units["temperature_range"]),
        "median_assay_entropy": safe_median(units["assay_entropy"]),
        "median_numeric_label_fraction": safe_median(units["numeric_label_fraction"]),
    }


def summarize_random_replicates(random_df: pd.DataFrame, case: CaseArtifacts, random_repeats: int) -> dict[str, Any]:
    if random_df.empty:
        return summarize_units(empty_unit_frame(), case, "Size-matched random subsets", random_repeats=random_repeats)
    numeric_cols = [
        "records",
        "benchmark_units",
        "valid_units",
        "valid_unit_rate",
        "weighted_record_context_completeness",
        "median_matched_context_consistency",
        "median_context_values_per_field",
        "median_ph_range",
        "median_temperature_range",
        "median_assay_entropy",
        "median_numeric_label_fraction",
    ]
    row: dict[str, Any] = {
        "case_id": case.case_id,
        "benchmark": case.benchmark,
        "cohort": "Size-matched random subsets",
        "replicate": -1,
        "random_repeats": random_repeats,
    }
    for col in numeric_cols:
        row[col] = safe_median(random_df[col])
    row["records"] = int(row["records"])
    row["benchmark_units"] = int(row["benchmark_units"])
    row["valid_units"] = int(round(float(row["valid_units"])))
    return row


def build_paper_summary(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case_id, group in summary.groupby("case_id", sort=False):
        row_by_cohort = {row["cohort"]: row for _, row in group.iterrows()}
        original = row_by_cohort["Original pooled table"]
        random = row_by_cohort["Size-matched random subsets"]
        argus = row_by_cohort["Argus condition-controlled subsets"]
        rows.append(
            {
                "case_id": case_id,
                "benchmark": argus["benchmark"],
                "records": int(argus["records"]),
                "units": int(argus["benchmark_units"]),
                "matched_context_consistency": format_triplet(
                    original["median_matched_context_consistency"],
                    random["median_matched_context_consistency"],
                    argus["median_matched_context_consistency"],
                    digits=2,
                ),
                "context_values_per_field": format_triplet(
                    original["median_context_values_per_field"],
                    random["median_context_values_per_field"],
                    argus["median_context_values_per_field"],
                    digits=1,
                ),
                "valid_unit_rate": format_triplet(
                    original["valid_unit_rate"],
                    random["valid_unit_rate"],
                    argus["valid_unit_rate"],
                    percent=True,
                ),
                "ph_range": format_triplet(
                    original["median_ph_range"],
                    random["median_ph_range"],
                    argus["median_ph_range"],
                    digits=1,
                    na_text="n/a",
                ),
                "temperature_range": format_triplet(
                    original["median_temperature_range"],
                    random["median_temperature_range"],
                    argus["median_temperature_range"],
                    digits=1,
                    na_text="n/a",
                ),
                "quality_interpretation": interpret_quality(original, random, argus),
            }
        )
    return pd.DataFrame(rows)


def interpret_quality(original: pd.Series, random: pd.Series, argus: pd.Series) -> str:
    valid_gain = float(argus["valid_unit_rate"]) - float(random["valid_unit_rate"])
    consistency_gain = float(argus["median_matched_context_consistency"]) - float(
        random["median_matched_context_consistency"]
    )
    random_values = float(random["median_context_values_per_field"])
    argus_values = float(argus["median_context_values_per_field"])
    if consistency_gain >= 0.5 and valid_gain >= 0.5:
        return "Argus converts size-matched records into valid matched-context benchmark units."
    if argus_values < random_values:
        return "Argus reduces within-unit context heterogeneity relative to size-matched random subsets."
    return "Argus provides explicit subset cards, but this case remains evidence-limited."


def context_completeness(df: pd.DataFrame, context_fields: list[str]) -> float:
    if not context_fields or df.empty:
        return np.nan
    present = pd.DataFrame({field: clean_series(df[field]).map(is_present) for field in context_fields})
    return float(present.mean(axis=1).mean())


def context_consistency(df: pd.DataFrame, context_fields: list[str]) -> dict[str, float]:
    if not context_fields or df.empty:
        return {
            "matched_context_consistency": np.nan,
            "mean_context_values_per_field": np.nan,
            "max_context_values_per_field": np.nan,
        }
    unique_counts = []
    consistent = []
    for field in context_fields:
        values = clean_series(df[field])
        n_unique = int(values.nunique(dropna=False))
        unique_counts.append(n_unique)
        consistent.append(1.0 if n_unique == 1 else 0.0)
    return {
        "matched_context_consistency": float(np.mean(consistent)),
        "mean_context_values_per_field": float(np.mean(unique_counts)),
        "max_context_values_per_field": float(max(unique_counts)),
    }


def extract_numeric_context(df: pd.DataFrame, field: str) -> pd.Series:
    if field in df.columns:
        values = pd.to_numeric(df[field], errors="coerce")
        if values.notna().any():
            return values
    if "assay_id" in df.columns:
        pattern = r"ph::([^:]+)" if field == "ph" else r"temp::([^:]+)"
        extracted = df["assay_id"].fillna("").astype(str).str.extract(pattern, expand=False)
        return pd.to_numeric(extracted, errors="coerce")
    return pd.Series(np.nan, index=df.index)


def numeric_range(values: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return np.nan
    return float(numeric.max() - numeric.min())


def categorical_entropy(values: pd.Series) -> float:
    clean = clean_series(values)
    clean = clean[clean.map(is_present)]
    if clean.empty:
        return np.nan
    proportions = clean.value_counts(normalize=True)
    return float(-(proportions * np.log2(proportions)).sum())


def clean_series(values: pd.Series) -> pd.Series:
    return values.fillna("").astype(str).str.strip()


def is_present(value: object) -> bool:
    return str(value).strip().lower() not in PLACEHOLDERS


def select_variant_field(df: pd.DataFrame) -> str:
    for field in ["sequence", "mutation", "enzyme_id", "sequence_cluster", "record_id"]:
        if field in df.columns and clean_series(df[field]).nunique(dropna=False) > 1:
            return field
    return "record_id" if "record_id" in df.columns else ""


def add_variant_key(
    canonical: pd.DataFrame,
    subset_rows: pd.DataFrame,
    variant_field: str,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    if not variant_field or variant_field not in canonical.columns:
        return canonical, subset_rows, variant_field
    canonical = canonical.copy()
    subset_rows = subset_rows.copy()
    subset_values = (
        subset_rows[variant_field].fillna("").astype(str)
        if variant_field in subset_rows.columns
        else pd.Series(dtype=str)
    )
    all_values = pd.concat(
        [canonical[variant_field].fillna("").astype(str), subset_values],
        ignore_index=True,
    )
    codes, _ = pd.factorize(all_values, sort=False)
    canonical["_argus_variant_key"] = codes[: len(canonical)]
    if not subset_rows.empty and variant_field in subset_rows.columns:
        subset_rows["_argus_variant_key"] = codes[len(canonical) :]
    return canonical, subset_rows, "_argus_variant_key"


def analysis_columns(case: CaseArtifacts) -> list[str]:
    columns = [
        *case.grouping_fields,
        case.variant_field,
        "label_value",
        "ph",
        "temperature",
        "assay_id",
    ]
    seen = set()
    selected = []
    for column in columns:
        if column and column in case.canonical.columns and column not in seen:
            selected.append(column)
            seen.add(column)
    return selected


def stable_int(text: str) -> int:
    total = 0
    for char in text:
        total = (total * 131 + ord(char)) % 1_000_000_007
    return total


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce")
    valid = numeric.notna() & pd.to_numeric(weights, errors="coerce").notna()
    if not valid.any():
        return np.nan
    return float(np.average(numeric[valid], weights=weights[valid]))


def safe_median(values: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return np.nan
    return float(numeric.median())


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return np.nan
    return float(numerator / denominator)


def format_triplet(
    original: object,
    random: object,
    argus: object,
    digits: int = 2,
    percent: bool = False,
    na_text: str = "-",
) -> str:
    return " / ".join(format_value(value, digits=digits, percent=percent, na_text=na_text) for value in [original, random, argus])


def format_value(value: object, digits: int, percent: bool, na_text: str) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return na_text
    if math.isnan(number):
        return na_text
    if percent:
        return f"{100 * number:.0f}%"
    return f"{number:.{digits}f}"


def make_markdown_table(df: pd.DataFrame) -> str:
    lines = [
        "| Evidence table | Argus records / units | Matched-context consistency (Orig/Rand/Argus) | Context values/field (Orig/Rand/Argus) | Valid units (Orig/Rand/Argus) | pH range | Temp range | Interpretation |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, row in df.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["benchmark"]),
                    f"{int(row['records']):,} / {int(row['units']):,}",
                    str(row["matched_context_consistency"]),
                    str(row["context_values_per_field"]),
                    str(row["valid_unit_rate"]),
                    str(row["ph_range"]),
                    str(row["temperature_range"]),
                    str(row["quality_interpretation"]),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def make_latex_table(df: pd.DataFrame) -> str:
    lines = [
        "% Generated by 2_project/scripts/build_benchmark_quality_diagnostics.py",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\caption{Benchmark-quality diagnostics for original pooled evidence tables, size-matched random subsets, and Argus condition-controlled subsets. Values are reported as Original/Random/Argus. The random baseline uses the same number of records and the same subset-size distribution as Argus, repeated with deterministic random seeds.}",
        "\\label{tab:benchmark-quality-diagnostics}",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}p{2.2cm}rcccccl@{}}",
        "\\toprule",
        "Evidence table & Argus records/units & Matched context & Context values/field & Valid units & pH range & Temp range & Interpretation \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(
            " & ".join(
                [
                    str(row["benchmark"]),
                    f"{int(row['records']):,}/{int(row['units']):,}",
                    latex_escape(row["matched_context_consistency"]),
                    latex_escape(row["context_values_per_field"]),
                    latex_escape(row["valid_unit_rate"]),
                    latex_escape(row["ph_range"]),
                    latex_escape(row["temperature_range"]),
                    latex_escape(row["quality_interpretation"]),
                ]
            )
            + " \\\\"
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "}",
            "\\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def make_figure(summary: pd.DataFrame, png_path: Path, svg_path: Path, pdf_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pivot = {
        metric: summary.pivot(index="benchmark", columns="cohort", values=metric).reindex(columns=COHORT_ORDER)
        for metric in [
            "median_matched_context_consistency",
            "valid_unit_rate",
            "median_context_values_per_field",
        ]
    }
    labels = [plain_label(label) for label in pivot["valid_unit_rate"].index.tolist()]
    x = np.arange(len(labels))
    width = 0.24

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    fig.suptitle("Benchmark quality diagnostics: original vs. size-matched random vs. Argus subsets", fontsize=13, fontweight="bold")

    panel_specs = [
        ("median_matched_context_consistency", "A. Matched-context consistency", "Median unit score", False, (0, 1.08)),
        ("valid_unit_rate", "B. Valid benchmark unit rate", "Valid units (%)", True, (0, 108)),
        ("median_context_values_per_field", "C. Context diversity", "Values per matched field", False, None),
    ]
    for ax, (metric, title, ylabel, as_percent, ylim) in zip(axes, panel_specs):
        data = pivot[metric]
        for offset, cohort in zip([-width, 0, width], COHORT_ORDER):
            values = data[cohort].astype(float).to_numpy()
            plot_values = values * 100 if as_percent else values
            ax.bar(x + offset, plot_values, width, label=COHORT_SHORT[cohort], color=COHORT_COLORS[cohort])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
        ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
        ax.set_axisbelow(True)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if metric == "median_context_values_per_field":
            ax.set_yscale("log")
            ax.set_ylabel("Values per matched field (log)")
        for xpos, value in zip(x + width, (data["Argus condition-controlled subsets"].astype(float).to_numpy())):
            label = f"{100 * value:.0f}%" if as_percent else f"{value:.2g}"
            y_value = 100 * value if as_percent else value
            ax.text(xpos, y_value * (1.05 if metric == "median_context_values_per_field" else 1) + (2 if as_percent else 0.03), label, ha="center", fontsize=7.5)

    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(png_path, dpi=220)
    fig.savefig(svg_path)
    fig.savefig(pdf_path)
    plt.close(fig)


def plain_label(value: object) -> str:
    text = str(value)
    replacements = {
        "$k_{\\mathrm{cat}}$": "kcat",
        "$K_{\\mathrm{m}}$": "Km",
        "\\mathrm": "",
        "$": "",
        "{": "",
        "}": "",
        "_": "",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def latex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "&": "\\&",
        "%": "\\%",
        "#": "\\#",
        "_": "\\_",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def empty_unit_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "case_id",
            "benchmark",
            "cohort",
            "unit_id",
            "replicate",
            "n_records",
            "n_unique_variants",
            "numeric_label_records",
            "numeric_label_fraction",
            "context_fields",
            "n_context_fields",
            "record_context_completeness",
            "matched_context_consistency",
            "mean_context_values_per_field",
            "max_context_values_per_field",
            "ph_range",
            "temperature_range",
            "assay_entropy",
            "valid_benchmark_unit",
        ]
    )


if __name__ == "__main__":
    main()
