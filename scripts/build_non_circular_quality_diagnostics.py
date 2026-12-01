#!/usr/bin/env python3
"""Build non-circular quality diagnostics for constructed benchmark subsets.

This script deliberately avoids using the matched-context fields that Argus uses
for construction as the main scoring signal. Instead, it asks whether the
constructed units remain useful as benchmark tasks under independent diagnostics:

- label dynamic range and non-degeneracy,
- label and variant diversity,
- label outlier burden,
- shortcut/memorization baseline sensitivity.

The comparison cohorts are the original pooled table, size-matched random
subsets, and Argus condition-controlled subsets.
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
DEFAULT_OUTPUT_DIR = CONSTRUCTION_DIR / "non_circular_quality_diagnostics"
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "outputs" / "matplotlib_cache"))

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
    variant_field: str


@dataclass(frozen=True)
class LabelReference:
    original_iqr: float
    nondegenerate_iqr_threshold: float
    lower_fence: float
    upper_fence: float
    transformed: bool


def main() -> None:
    parser = argparse.ArgumentParser(description="Build non-circular benchmark-quality diagnostics.")
    parser.add_argument("--summary", default=str(SUMMARY_PATH), help="Construction summary CSV.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Diagnostics output directory.")
    parser.add_argument("--random-repeats", type=int, default=50, help="Number of size-matched random repeats.")
    parser.add_argument("--model-repeats", type=int, default=10, help="Shortcut baseline split repeats.")
    parser.add_argument("--seed", type=int, default=20260706, help="Deterministic random seed.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    package = run_non_circular_diagnostics(
        summary_path=Path(args.summary),
        output_dir=output_dir,
        random_repeats=args.random_repeats,
        model_repeats=args.model_repeats,
        seed=args.seed,
    )

    print("Non-circular benchmark-quality diagnostics complete.")
    for key in [
        "summary_csv",
        "unit_metrics_csv",
        "paper_table_md",
        "paper_table_tex",
        "figure_png",
        "figure_svg",
        "figure_pdf",
        "report_json",
    ]:
        print(f"Wrote {package[key]}")


def run_non_circular_diagnostics(
    summary_path: Path,
    output_dir: Path,
    random_repeats: int,
    model_repeats: int,
    seed: int,
) -> dict[str, str]:
    summary = pd.read_csv(summary_path)
    all_units: list[pd.DataFrame] = []
    all_summaries: list[dict[str, Any]] = []

    for _, row in summary.iterrows():
        case = load_case_artifacts(row)
        unit_df, summary_rows = evaluate_case(case, random_repeats, model_repeats, seed)
        all_units.append(unit_df)
        all_summaries.extend(summary_rows)

    unit_metrics = pd.concat(all_units, ignore_index=True)
    summary_df = pd.DataFrame(all_summaries)
    paper_df = build_paper_summary(summary_df)

    summary_csv = output_dir / "non_circular_quality_summary.csv"
    unit_csv = output_dir / "non_circular_quality_unit_metrics.csv"
    paper_csv = output_dir / "non_circular_quality_paper_summary.csv"
    paper_md = output_dir / "table_non_circular_quality_diagnostics.md"
    paper_tex = output_dir / "table_non_circular_quality_diagnostics.tex"
    fig_png = output_dir / "fig_non_circular_quality_diagnostics.png"
    fig_svg = output_dir / "fig_non_circular_quality_diagnostics.svg"
    fig_pdf = output_dir / "fig_non_circular_quality_diagnostics.pdf"
    report_json = output_dir / "non_circular_quality_report.json"

    summary_df.to_csv(summary_csv, index=False)
    unit_metrics.to_csv(unit_csv, index=False)
    paper_df.to_csv(paper_csv, index=False)
    paper_md.write_text(make_markdown_table(paper_df), encoding="utf-8")
    paper_tex.write_text(make_latex_table(paper_df), encoding="utf-8")
    make_figure(summary_df, png_path=fig_png, svg_path=fig_svg, pdf_path=fig_pdf)

    report = {
        "summary_csv": str(summary_csv),
        "unit_metrics_csv": str(unit_csv),
        "paper_summary_csv": str(paper_csv),
        "paper_table_md": str(paper_md),
        "paper_table_tex": str(paper_tex),
        "figure_png": str(fig_png),
        "figure_svg": str(fig_svg),
        "figure_pdf": str(fig_pdf),
        "random_repeats": random_repeats,
        "model_repeats": model_repeats,
        "seed": seed,
        "interpretation": [
            "This package is non-circular with respect to condition-controlled construction: the main metrics do not score whether the original grouping fields are identical within a subset.",
            "Label non-degeneracy uses a data-driven threshold equal to 5% of the original table label IQR after an automatic log transform for raw positive kinetic labels.",
            "Outlier burden is measured against robust Tukey fences from the original table rather than against Argus grouping criteria.",
            "The shortcut baseline is a lightweight group-mean predictor over enzyme, substrate, reaction, campaign, assay, and sequence-cluster keys; high R2 indicates residual shortcut predictability rather than benchmark superiority.",
        ],
    }
    report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_json"] = str(report_json)
    return report


def load_case_artifacts(summary_row: pd.Series) -> CaseArtifacts:
    case_dir = Path(str(summary_row["case_output_dir"]))
    canonical = pd.read_csv(case_dir / "canonical_construction_table.csv")
    subset_rows = pd.read_csv(case_dir / "condition_controlled_subsets.csv")
    metrics = pd.read_csv(case_dir / "construction_metrics.csv").iloc[0]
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
        variant_field=variant_field,
    )


def evaluate_case(
    case: CaseArtifacts,
    random_repeats: int,
    model_repeats: int,
    seed: int,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    label_ref = make_label_reference(case.canonical["label_value"])
    rng = np.random.default_rng(seed + stable_int(case.case_id))
    subset_sizes = case.subset_rows.groupby("subset_id", sort=False).size().astype(int).tolist()

    frames = []
    summaries = []

    original_df = case.canonical[analysis_columns(case)].copy()
    original_units = compute_independent_unit_metrics(
        original_df,
        unit_ids=pd.Series(f"{case.case_id}_pooled", index=original_df.index),
        case=case,
        cohort="Original pooled table",
        replicate=-1,
        label_ref=label_ref,
    )
    frames.append(original_units)
    summaries.append(
        summarize_cohort(
            original_units,
            case=case,
            cohort="Original pooled table",
            replicate=-1,
            shortcut_r2=median_shortcut_r2(
                original_df,
                unit_ids=None,
                repeats=model_repeats,
                seed=seed + stable_int(case.case_id) + 11,
            ),
        )
    )

    argus_df = case.subset_rows[["subset_id", *analysis_columns(case)]].copy()
    argus_unit_ids = argus_df["subset_id"].astype(str)
    argus_working = argus_df.drop(columns=["subset_id"], errors="ignore")
    argus_units = compute_independent_unit_metrics(
        argus_working,
        unit_ids=argus_unit_ids,
        case=case,
        cohort="Argus condition-controlled subsets",
        replicate=-1,
        label_ref=label_ref,
    )
    frames.append(argus_units)
    summaries.append(
        summarize_cohort(
            argus_units,
            case=case,
            cohort="Argus condition-controlled subsets",
            replicate=-1,
            shortcut_r2=median_shortcut_r2(
                argus_working,
                unit_ids=argus_unit_ids,
                repeats=model_repeats,
                seed=seed + stable_int(case.case_id) + 29,
            ),
        )
    )

    random_summaries = []
    random_units_all = []
    for repeat in range(random_repeats):
        random_df, random_ids = sample_size_matched_random_units(case, subset_sizes, rng, repeat)
        random_units = compute_independent_unit_metrics(
            random_df,
            unit_ids=random_ids,
            case=case,
            cohort="Size-matched random subsets",
            replicate=repeat,
            label_ref=label_ref,
        )
        random_units_all.append(random_units)
        random_summaries.append(
            summarize_cohort(
                random_units,
                case=case,
                cohort="Size-matched random subsets",
                replicate=repeat,
                shortcut_r2=median_shortcut_r2(
                    random_df,
                    unit_ids=random_ids,
                    repeats=max(1, min(3, model_repeats)),
                    seed=seed + stable_int(case.case_id) + repeat,
                ),
            )
        )
    random_units_concat = pd.concat(random_units_all, ignore_index=True) if random_units_all else empty_unit_frame()
    frames.append(random_units_concat)
    summaries.append(summarize_random_repeats(pd.DataFrame(random_summaries), case, random_repeats))

    return pd.concat(frames, ignore_index=True), summaries


def sample_size_matched_random_units(
    case: CaseArtifacts,
    subset_sizes: list[int],
    rng: np.random.Generator,
    repeat: int,
) -> tuple[pd.DataFrame, pd.Series]:
    total = int(sum(subset_sizes))
    sampled = rng.permutation(len(case.canonical))[:total]
    rows = []
    for unit_index, size in enumerate(subset_sizes, start=1):
        rows.extend([f"random_{repeat:03d}_{unit_index:04d}"] * size)
    working = case.canonical.iloc[sampled][analysis_columns(case)].copy().reset_index(drop=True)
    return working, pd.Series(rows, index=working.index)


def compute_independent_unit_metrics(
    df: pd.DataFrame,
    unit_ids: pd.Series,
    case: CaseArtifacts,
    cohort: str,
    replicate: int,
    label_ref: LabelReference,
) -> pd.DataFrame:
    working = df.copy().reset_index(drop=True)
    working["_unit_id"] = unit_ids.astype(str).to_numpy()
    labels = transform_labels(working["label_value"])
    working["_label"] = labels
    working["_label_outlier"] = (labels < label_ref.lower_fence) | (labels > label_ref.upper_fence)
    working["_label_key"] = labels.round(6).astype(str)

    grouped = working.groupby("_unit_id", sort=False, dropna=False)
    result = grouped.size().rename("n_records").to_frame()
    label_group = grouped["_label"]
    result["numeric_label_records"] = label_group.count()
    result["unique_label_values"] = grouped["_label_key"].nunique(dropna=False)
    result["unique_label_fraction"] = result["unique_label_values"] / result["numeric_label_records"].replace(0, np.nan)
    result["label_iqr"] = label_group.quantile(0.75) - label_group.quantile(0.25)
    result["label_std"] = label_group.std().fillna(0.0)
    result["label_range"] = label_group.max() - label_group.min()
    result["label_outlier_fraction"] = grouped["_label_outlier"].mean()

    if case.variant_field and case.variant_field in working.columns:
        result["unique_variants"] = grouped[case.variant_field].nunique(dropna=False)
        dominant_variant = grouped[case.variant_field].agg(lambda series: series.value_counts(dropna=False).iloc[0])
    else:
        result["unique_variants"] = result["n_records"]
        dominant_variant = pd.Series(1, index=result.index)
    result["variant_uniqueness_ratio"] = result["unique_variants"] / result["n_records"].replace(0, np.nan)
    result["dominant_variant_fraction"] = dominant_variant / result["n_records"].replace(0, np.nan)
    result["nondegenerate_label_unit"] = (
        (result["numeric_label_records"] >= 5)
        & (result["unique_label_values"] >= 3)
        & (result["label_iqr"] >= label_ref.nondegenerate_iqr_threshold)
    )

    result = result.reset_index().rename(columns={"_unit_id": "unit_id"})
    result.insert(0, "replicate", replicate)
    result.insert(0, "cohort", cohort)
    result.insert(0, "benchmark", case.benchmark)
    result.insert(0, "case_id", case.case_id)
    result["label_iqr_threshold"] = label_ref.nondegenerate_iqr_threshold
    result["label_transform"] = "log10_positive_raw" if label_ref.transformed else "native"
    return result


def summarize_cohort(
    units: pd.DataFrame,
    case: CaseArtifacts,
    cohort: str,
    replicate: int,
    shortcut_r2: float,
) -> dict[str, Any]:
    weights = units["n_records"].astype(float) if not units.empty else pd.Series(dtype=float)
    return {
        "case_id": case.case_id,
        "benchmark": case.benchmark,
        "cohort": cohort,
        "replicate": replicate,
        "records": int(units["n_records"].sum()) if not units.empty else 0,
        "units": int(len(units)),
        "nondegenerate_label_unit_rate": float(units["nondegenerate_label_unit"].mean()) if not units.empty else np.nan,
        "median_label_iqr": safe_median(units.get("label_iqr", pd.Series(dtype=float))),
        "median_unique_label_fraction": safe_median(units.get("unique_label_fraction", pd.Series(dtype=float))),
        "median_variant_uniqueness_ratio": safe_median(units.get("variant_uniqueness_ratio", pd.Series(dtype=float))),
        "median_dominant_variant_fraction": safe_median(units.get("dominant_variant_fraction", pd.Series(dtype=float))),
        "weighted_outlier_fraction": weighted_mean(units.get("label_outlier_fraction", pd.Series(dtype=float)), weights),
        "shortcut_baseline_r2": shortcut_r2,
    }


def summarize_random_repeats(random_summary: pd.DataFrame, case: CaseArtifacts, random_repeats: int) -> dict[str, Any]:
    row: dict[str, Any] = {
        "case_id": case.case_id,
        "benchmark": case.benchmark,
        "cohort": "Size-matched random subsets",
        "replicate": -1,
        "records": int(safe_median(random_summary["records"])),
        "units": int(safe_median(random_summary["units"])),
    }
    for col in [
        "nondegenerate_label_unit_rate",
        "median_label_iqr",
        "median_unique_label_fraction",
        "median_variant_uniqueness_ratio",
        "median_dominant_variant_fraction",
        "weighted_outlier_fraction",
        "shortcut_baseline_r2",
    ]:
        row[col] = safe_median(random_summary[col])
    row["random_repeats"] = random_repeats
    return row


def median_shortcut_r2(df: pd.DataFrame, unit_ids: pd.Series | None, repeats: int, seed: int) -> float:
    scores = []
    for repeat in range(repeats):
        scores.append(shortcut_group_mean_r2(df, unit_ids, seed + repeat))
    return safe_median(pd.Series(scores, dtype=float))


def shortcut_group_mean_r2(df: pd.DataFrame, unit_ids: pd.Series | None, seed: int) -> float:
    working = df.copy().reset_index(drop=True)
    working["_label"] = transform_labels(working["label_value"])
    working = working[working["_label"].notna()].copy().reset_index(drop=True)
    if len(working) < 20:
        return np.nan
    rng = np.random.default_rng(seed)
    if unit_ids is not None:
        working["_unit_id"] = unit_ids.reset_index(drop=True).astype(str).to_numpy()
        test_indices = []
        for _, index_values in working.groupby("_unit_id", sort=False).groups.items():
            indices = np.array(list(index_values), dtype=int)
            if len(indices) < 6:
                continue
            n_test = max(1, int(round(0.2 * len(indices))))
            test_indices.extend(rng.choice(indices, size=n_test, replace=False).tolist())
        if not test_indices:
            return np.nan
    else:
        n_test = max(1, int(round(0.2 * len(working))))
        test_indices = rng.choice(working.index.to_numpy(), size=n_test, replace=False).tolist()

    test_mask = working.index.isin(test_indices)
    train = working[~test_mask].copy()
    test = working[test_mask].copy()
    if len(train) < 5 or len(test) < 3:
        return np.nan

    global_mean = float(train["_label"].mean())
    lookup_maps = []
    for key_fields in [
        ["enzyme_id", "substrate_id"],
        ["sequence_cluster"],
        ["enzyme_id"],
        ["substrate_id"],
        ["reaction_id"],
        ["campaign_id"],
        ["assay_id"],
    ]:
        if all(field in train.columns for field in key_fields):
            train_key = make_key(train, key_fields)
            lookup_maps.append((key_fields, train.groupby(train_key)["_label"].mean().to_dict()))

    predictions = []
    for _, row in test.iterrows():
        prediction = np.nan
        for key_fields, lookup in lookup_maps:
            key = "||".join(str(row.get(field, "")) for field in key_fields)
            if key in lookup:
                prediction = float(lookup[key])
                break
        if not np.isfinite(prediction):
            prediction = global_mean
        predictions.append(prediction)
    return r2_score(test["_label"].to_numpy(dtype=float), np.array(predictions, dtype=float))


def make_key(df: pd.DataFrame, fields: list[str]) -> pd.Series:
    return df[fields].fillna("").astype(str).agg("||".join, axis=1)


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[ok]
    y_pred = y_pred[ok]
    if len(y_true) < 3 or float(np.var(y_true)) == 0.0:
        return np.nan
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2))


def make_label_reference(label_values: pd.Series) -> LabelReference:
    labels = transform_labels(label_values).dropna()
    q1 = float(labels.quantile(0.25))
    q3 = float(labels.quantile(0.75))
    iqr = max(q3 - q1, 0.0)
    threshold = max(0.05 * iqr, 1e-6)
    return LabelReference(
        original_iqr=iqr,
        nondegenerate_iqr_threshold=threshold,
        lower_fence=q1 - 1.5 * iqr,
        upper_fence=q3 + 1.5 * iqr,
        transformed=uses_log_transform(label_values),
    )


def transform_labels(label_values: pd.Series) -> pd.Series:
    values = pd.to_numeric(label_values, errors="coerce")
    if uses_log_transform(values):
        return np.log10(values.where(values > 0))
    return values


def uses_log_transform(label_values: pd.Series) -> bool:
    values = pd.to_numeric(label_values, errors="coerce").dropna()
    positive = values[values > 0]
    if len(values) == 0 or len(positive) != len(values):
        return False
    return bool(positive.max() / max(positive.min(), 1e-12) > 1000.0)


def build_paper_summary(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case_id, group in summary.groupby("case_id", sort=False):
        by_cohort = {row["cohort"]: row for _, row in group.iterrows()}
        original = by_cohort["Original pooled table"]
        random = by_cohort["Size-matched random subsets"]
        argus = by_cohort["Argus condition-controlled subsets"]
        rows.append(
            {
                "case_id": case_id,
                "benchmark": argus["benchmark"],
                "argus_records_units": f"{int(argus['records']):,}/{int(argus['units']):,}",
                "nondegenerate_rate": format_triplet(
                    original["nondegenerate_label_unit_rate"],
                    random["nondegenerate_label_unit_rate"],
                    argus["nondegenerate_label_unit_rate"],
                    percent=True,
                ),
                "label_iqr": format_triplet(
                    original["median_label_iqr"],
                    random["median_label_iqr"],
                    argus["median_label_iqr"],
                    digits=2,
                ),
                "variant_uniqueness": format_triplet(
                    original["median_variant_uniqueness_ratio"],
                    random["median_variant_uniqueness_ratio"],
                    argus["median_variant_uniqueness_ratio"],
                    digits=2,
                ),
                "outlier_fraction": format_triplet(
                    original["weighted_outlier_fraction"],
                    random["weighted_outlier_fraction"],
                    argus["weighted_outlier_fraction"],
                    percent=True,
                ),
                "shortcut_r2": format_triplet(
                    original["shortcut_baseline_r2"],
                    random["shortcut_baseline_r2"],
                    argus["shortcut_baseline_r2"],
                    digits=2,
                    na_text="n/a",
                ),
                "interpretation": interpret_case(original, random, argus),
            }
        )
    return pd.DataFrame(rows)


def interpret_case(original: pd.Series, random: pd.Series, argus: pd.Series) -> str:
    nondeg = float(argus["nondegenerate_label_unit_rate"])
    argus_iqr = float(argus["median_label_iqr"])
    random_iqr = float(random["median_label_iqr"])
    shortcut = float(argus["shortcut_baseline_r2"]) if pd.notna(argus["shortcut_baseline_r2"]) else np.nan
    if nondeg >= 0.9 and argus_iqr > 0:
        if np.isfinite(shortcut) and shortcut > 0.5:
            return "Non-degenerate labels retained; shortcut baseline remains informative."
        return "Non-degenerate labels retained without relying on construction criteria."
    if nondeg >= 0.5 and argus_iqr > 0:
        return "Partially non-degenerate; this case needs manual review or looser subset thresholds."
    if argus_iqr < random_iqr:
        return "Condition control removes apparent dynamic range; risk of low-difficulty subsets."
    return "Evidence-limited under non-circular diagnostics."


def make_markdown_table(df: pd.DataFrame) -> str:
    lines = [
        "| Evidence table | Argus records/units | Non-degenerate units (Orig/Rand/Argus) | Label IQR | Variant uniqueness | Outlier burden | Shortcut R2 | Interpretation |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, row in df.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["benchmark"]),
                    str(row["argus_records_units"]),
                    str(row["nondegenerate_rate"]),
                    str(row["label_iqr"]),
                    str(row["variant_uniqueness"]),
                    str(row["outlier_fraction"]),
                    str(row["shortcut_r2"]),
                    str(row["interpretation"]),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def make_latex_table(df: pd.DataFrame) -> str:
    lines = [
        "% Generated by 2_project/scripts/build_non_circular_quality_diagnostics.py",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\caption{Non-circular benchmark-quality diagnostics for original pooled evidence tables, size-matched random subsets, and Argus condition-controlled subsets. Values are reported as Original/Random/Argus. Unlike the construction-validity diagnostics, these metrics do not score whether the Argus grouping fields are identical within a subset.}",
        "\\label{tab:non-circular-quality-diagnostics}",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}p{2.2cm}rcccccl@{}}",
        "\\toprule",
        "Evidence table & Argus records/units & Non-degenerate units & Label IQR & Variant uniqueness & Outlier burden & Shortcut $R^2$ & Interpretation \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(
            " & ".join(
                [
                    str(row["benchmark"]),
                    latex_escape(row["argus_records_units"]),
                    latex_escape(row["nondegenerate_rate"]),
                    latex_escape(row["label_iqr"]),
                    latex_escape(row["variant_uniqueness"]),
                    latex_escape(row["outlier_fraction"]),
                    latex_escape(row["shortcut_r2"]),
                    latex_escape(row["interpretation"]),
                ]
            )
            + " \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "}", "\\end{table*}", ""])
    return "\n".join(lines)


def make_figure(summary: pd.DataFrame, png_path: Path, svg_path: Path, pdf_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["svg.fonttype"] = "none"
    import matplotlib.pyplot as plt

    metrics = [
        ("nondegenerate_label_unit_rate", "A. Non-degenerate label units", "Units (%)", True, (0, 108)),
        ("median_label_iqr", "B. Label dynamic range", "Median label IQR", False, None),
        ("shortcut_baseline_r2", "C. Shortcut baseline sensitivity", "Group-mean baseline $R^2$", False, None),
    ]
    pivots = {metric: summary.pivot(index="benchmark", columns="cohort", values=metric).reindex(columns=COHORT_ORDER) for metric, *_ in metrics}
    labels = [plain_label(label) for label in pivots["nondegenerate_label_unit_rate"].index.tolist()]
    x = np.arange(len(labels))
    width = 0.24

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))
    fig.suptitle("Non-circular benchmark quality diagnostics", fontsize=13, fontweight="bold")

    for ax, (metric, title, ylabel, as_percent, ylim) in zip(axes, metrics):
        data = pivots[metric]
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
        if metric == "shortcut_baseline_r2":
            ax.axhline(0.0, color="#333333", linewidth=0.8)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(png_path, dpi=220)
    fig.savefig(svg_path)
    fig.savefig(pdf_path)
    plt.close(fig)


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
    all_values = pd.concat([canonical[variant_field].fillna("").astype(str), subset_values], ignore_index=True)
    codes, _ = pd.factorize(all_values, sort=False)
    canonical["_argus_variant_key"] = codes[: len(canonical)]
    if not subset_rows.empty and variant_field in subset_rows.columns:
        subset_rows["_argus_variant_key"] = codes[len(canonical) :]
    return canonical, subset_rows, "_argus_variant_key"


def analysis_columns(case: CaseArtifacts) -> list[str]:
    columns = [
        case.variant_field,
        "label_value",
        "enzyme_id",
        "substrate_id",
        "reaction_id",
        "sequence_cluster",
        "campaign_id",
        "assay_id",
    ]
    selected = []
    seen = set()
    for column in columns:
        if column and column in case.canonical.columns and column not in seen:
            selected.append(column)
            seen.add(column)
    return selected


def select_variant_field(df: pd.DataFrame) -> str:
    for field in ["sequence", "mutation", "enzyme_id", "sequence_cluster", "record_id"]:
        if field in df.columns and df[field].fillna("").astype(str).nunique(dropna=False) > 1:
            return field
    return "record_id" if "record_id" in df.columns else ""


def safe_median(values: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return np.nan
    return float(numeric.median())


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce")
    weights = pd.to_numeric(weights, errors="coerce")
    valid = numeric.notna() & weights.notna()
    if not valid.any():
        return np.nan
    return float(np.average(numeric[valid], weights=weights[valid]))


def format_triplet(
    original: object,
    random: object,
    argus: object,
    digits: int = 2,
    percent: bool = False,
    na_text: str = "-",
) -> str:
    return " / ".join(
        format_value(value, digits=digits, percent=percent, na_text=na_text)
        for value in [original, random, argus]
    )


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


def stable_int(text: str) -> int:
    total = 0
    for char in text:
        total = (total * 131 + ord(char)) % 1_000_000_007
    return total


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
    replacements = {"&": "\\&", "%": "\\%", "#": "\\#", "_": "\\_"}
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def empty_unit_frame() -> pd.DataFrame:
    return pd.DataFrame()


if __name__ == "__main__":
    main()
