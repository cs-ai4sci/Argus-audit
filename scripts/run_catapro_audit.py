#!/usr/bin/env python3
"""Audit the released CataPro benchmark datasets.

CataPro is a useful positive-control case for Argus: unlike random-split
enzyme-kinetics benchmarks, its authors explicitly construct per-task
ten-fold datasets using a 0.4 protein-sequence-similarity clustering protocol.
This script audits the public release without retraining models.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from argus_experiments.case_agents import released_case_steps, write_case_agent_artifacts


SOURCE_PAPER_DOI = "10.1038/s41467-025-58038-4"
SOURCE_DATA_URL = "https://zenodo.org/records/14894710"
SOURCE_CODE_URL = "https://github.com/zchwang/CataPro"

TASK_SPECS = {
    "kcat": {
        "label_name": "$k_{cat}$",
        "file_name": "kcat-data_0.4simi-10fold.csv",
        "value_cols": ["kcat(s^-1)"],
        "paper_count": 27658,
    },
    "Km": {
        "label_name": "$K_m$",
        "file_name": "Km-data_0.4simi-10fold.csv",
        "value_cols": ["Km(M)"],
        "paper_count": 42018,
    },
    "kcat_over_Km": {
        "label_name": "$k_{cat}/K_m$",
        "file_name": "kcat-over-Km-data_0.4simi-10fold.csv",
        "value_cols": ["kcat(s^-1)", "Km(M)"],
        "paper_count": 25831,
    },
}

ENTITY_KEYS = {
    "exact_enzyme_substrate_pair": ["Sequence", "Smiles"],
    "exact_sequence": ["Sequence"],
    "uniprot": ["UniProtID"],
    "substrate_smiles": ["Smiles"],
    "substrate_name": ["Substrate"],
    "ec_number": ["EC"],
    "organism": ["Organism"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CataPro benchmark audit.")
    parser.add_argument(
        "--data-dir",
        default="data/processed/catapro/catapro_data",
        help="Directory containing the released CataPro data package.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/case_studies/catapro",
        help="Directory for audit artifacts.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    data_dir = resolve_path(args.data_dir, project_root)
    output_dir = resolve_path(args.output_dir, project_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = {
        task: load_task_frame(data_dir / "datasets" / spec["file_name"])
        for task, spec in TASK_SPECS.items()
    }

    inventory = pd.DataFrame(
        build_inventory_row(task, df) for task, df in frames.items()
    )
    dependency = pd.DataFrame(
        build_dependency_row(task, df) for task, df in frames.items()
    )
    fold_summary = pd.DataFrame(
        row for task, df in frames.items() for row in build_fold_rows(task, df)
    )
    consistency = build_cross_task_consistency(frames)
    residual_uniprot = pd.DataFrame(
        row for task, df in frames.items() for row in build_uniprot_residual_rows(task, df)
    )
    source_metrics = load_bias_unbias_metrics(data_dir / "Source Data" / "Fig2.xlsx")

    inventory_path = output_dir / "catapro_benchmark_inventory.csv"
    dependency_path = output_dir / "catapro_dependency_summary.csv"
    fold_path = output_dir / "catapro_fold_summary.csv"
    consistency_path = output_dir / "catapro_cross_task_consistency.csv"
    residual_uniprot_path = output_dir / "catapro_residual_uniprot_examples.csv"
    source_metrics_path = output_dir / "catapro_bias_unbias_metrics.csv"
    table_md_path = output_dir / "table_catapro_audit_summary.md"
    table_tex_path = output_dir / "table_catapro_audit_summary.tex"
    analysis_md_path = output_dir / "catapro_paper_analysis.md"
    report_json_path = output_dir / "catapro_audit_report.json"
    figure_svg_path = output_dir / "fig_catapro_bias_vs_unbias.svg"

    inventory.to_csv(inventory_path, index=False)
    dependency.to_csv(dependency_path, index=False)
    fold_summary.to_csv(fold_path, index=False)
    consistency.to_csv(consistency_path, index=False)
    residual_uniprot.to_csv(residual_uniprot_path, index=False)
    source_metrics.to_csv(source_metrics_path, index=False)
    table_md_path.write_text(summary_to_markdown(dependency), encoding="utf-8")
    table_tex_path.write_text(summary_to_latex(dependency), encoding="utf-8")
    make_bias_figure(source_metrics, figure_svg_path)
    analysis_md_path.write_text(
        build_analysis_markdown(
            inventory=inventory,
            dependency=dependency,
            fold_summary=fold_summary,
            consistency=consistency,
            residual_uniprot=residual_uniprot,
            source_metrics=source_metrics,
            artifacts={
                "inventory": inventory_path,
                "dependency_summary": dependency_path,
                "fold_summary": fold_path,
                "cross_task_consistency": consistency_path,
                "residual_uniprot_examples": residual_uniprot_path,
                "bias_unbias_metrics": source_metrics_path,
                "table_markdown": table_md_path,
                "table_latex": table_tex_path,
                "figure_svg": figure_svg_path,
            },
        ),
        encoding="utf-8",
    )

    report = {
        "source_paper_doi": SOURCE_PAPER_DOI,
        "source_data_url": SOURCE_DATA_URL,
        "source_code_url": SOURCE_CODE_URL,
        "data_dir": str(data_dir),
        "interpretation": build_interpretation(dependency, source_metrics),
        "audit_scope": (
            "Official CataPro 0.4 sequence-similarity ten-fold datasets. "
            "Each fold is treated as held out against the other nine folds."
        ),
        "artifacts": {
            "inventory": str(inventory_path),
            "dependency_summary": str(dependency_path),
            "fold_summary": str(fold_path),
            "cross_task_consistency": str(consistency_path),
            "residual_uniprot_examples": str(residual_uniprot_path),
            "bias_unbias_metrics": str(source_metrics_path),
            "table_markdown": str(table_md_path),
            "table_latex": str(table_tex_path),
            "analysis_markdown": str(analysis_md_path),
            "figure_svg": str(figure_svg_path),
        },
        "inventory": inventory.to_dict(orient="records"),
        "dependency_summary": dependency.to_dict(orient="records"),
        "fold_summary": fold_summary.to_dict(orient="records"),
        "cross_task_consistency": consistency.to_dict(orient="records"),
        "residual_uniprot_examples": residual_uniprot.to_dict(orient="records"),
        "bias_unbias_metrics": source_metrics.to_dict(orient="records"),
    }
    report_json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    agent_artifacts = write_case_agent_artifacts(
        benchmark_name="CataPro",
        output_dir=output_dir,
        steps=released_case_steps(
            benchmark_name="CataPro",
            inventory_artifacts={
                "inventory": inventory_path,
            },
            schema_artifacts={
                "fold_summary": fold_path,
                "cross_task_consistency": consistency_path,
            },
            protocol_artifacts={
                "fold_summary": fold_path,
            },
            dependency_artifacts={
                "dependency_summary": dependency_path,
                "residual_uniprot_examples": residual_uniprot_path,
            },
            diagnostic_artifacts={
                "bias_unbias_metrics": source_metrics_path,
                "cross_task_consistency": consistency_path,
                "figure_svg": figure_svg_path,
            },
            reporting_artifacts={
                "audit_report": report_json_path,
                "analysis_markdown": analysis_md_path,
                "table_markdown": table_md_path,
                "table_latex": table_tex_path,
                "figure_svg": figure_svg_path,
            },
            metrics={
                "records": int(inventory["released_records"].sum()),
                "tasks": len(inventory),
                "fold_count": int(dependency["fold_count"].max()),
                "protocol_status": "sequence_disjoint_positive_control",
                "dependency_rate": float(dependency["argus_primary_dependency_rate"].mean()),
                "residual_dependency_rate": float(dependency["cross_fold_uniprot_record_rate"].mean()),
            },
            protocol_detail={
                "heldout_protocol": "0.4 sequence-similarity ten-fold protocol",
            },
            dependency_detail={
                "exact_pair_rate_max": float(dependency["cross_fold_exact_enzyme_substrate_pair_record_rate"].max()),
                "exact_sequence_rate_max": float(dependency["cross_fold_exact_sequence_record_rate"].max()),
            },
            diagnostic_detail={
                "diagnostic_type": "positive_control_repair_and_bias_unbias_metrics",
                "bias_unbias_rows": len(source_metrics),
            },
        ),
    )
    report["artifacts"].update(agent_artifacts)
    report_json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("CataPro audit complete.")
    print(f"Wrote {inventory_path}")
    print(f"Wrote {dependency_path}")
    print(f"Wrote {fold_path}")
    print(f"Wrote {consistency_path}")
    print(f"Wrote {residual_uniprot_path}")
    print(f"Wrote {source_metrics_path}")
    print(f"Wrote {analysis_md_path}")
    print(f"Wrote {figure_svg_path}")
    print(summary_to_markdown(dependency))


def resolve_path(path_text: str, project_root: Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else project_root / path


def load_task_frame(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    unnamed = [col for col in df.columns if str(col).startswith("Unnamed:")]
    if unnamed:
        df = df.rename(columns={unnamed[0]: "record_id"})
    df["fold"] = df["fold"].astype(int)
    return df


def build_inventory_row(task: str, df: pd.DataFrame) -> dict[str, Any]:
    spec = TASK_SPECS[task]
    pair_key = make_key(df, ENTITY_KEYS["exact_enzyme_substrate_pair"])
    row = {
        "task": task,
        "label_name": spec["label_name"],
        "paper_reported_records": spec["paper_count"],
        "released_records": len(df),
        "released_minus_paper_count": len(df) - int(spec["paper_count"]),
        "fold_count": df["fold"].nunique(dropna=True),
        "unique_exact_sequences": df["Sequence"].nunique(dropna=True),
        "unique_uniprot_ids": df["UniProtID"].nunique(dropna=True),
        "unique_substrate_smiles": df["Smiles"].nunique(dropna=True),
        "unique_substrate_names": df["Substrate"].nunique(dropna=True),
        "unique_exact_enzyme_substrate_pairs": pair_key.nunique(dropna=True),
        "duplicate_exact_enzyme_substrate_records": int(pair_key.duplicated().sum()),
        "unique_ec_numbers": df["EC"].nunique(dropna=True),
        "unique_organisms": df["Organism"].nunique(dropna=True),
        "wild_records": int((df["EnzymeType"].astype(str) == "wild").sum()),
        "mutant_records": int((df["EnzymeType"].astype(str) == "mutant").sum()),
        "row_level_pubmed_in_model_table": has_any_column(df, ["pubmed", "pmid"]),
        "row_level_doi_in_model_table": has_any_column(df, ["doi"]),
        "fold_sizes": value_counts_string(df["fold"]),
        "target_columns": "; ".join(spec["value_cols"]),
    }
    return row


def build_dependency_row(task: str, df: pd.DataFrame) -> dict[str, Any]:
    row: dict[str, Any] = {
        "task": task,
        "heldout_protocol": "ten folds; each fold evaluated against the other nine",
        "records": len(df),
        "fold_count": df["fold"].nunique(dropna=True),
    }
    for metric_name, columns in ENTITY_KEYS.items():
        stats = cross_fold_stats(df, columns)
        row[f"cross_fold_{metric_name}_record_rate"] = stats["record_rate"]
        row[f"cross_fold_{metric_name}_records"] = stats["records"]
        row[f"cross_fold_{metric_name}_unique_keys"] = stats["unique_keys"]

    row["argus_primary_dependency_rate"] = max(
        row["cross_fold_exact_enzyme_substrate_pair_record_rate"],
        row["cross_fold_exact_sequence_record_rate"],
        row["cross_fold_uniprot_record_rate"],
    )
    row["benchmark_status"] = classify_status(row)
    return row


def build_fold_rows(task: str, df: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for fold, fold_df in sorted(df.groupby("fold"), key=lambda item: item[0]):
        rows.append(
            {
                "task": task,
                "fold": int(fold),
                "records": len(fold_df),
                "unique_sequences": fold_df["Sequence"].nunique(dropna=True),
                "unique_uniprot_ids": fold_df["UniProtID"].nunique(dropna=True),
                "unique_substrate_smiles": fold_df["Smiles"].nunique(dropna=True),
                "unique_ec_numbers": fold_df["EC"].nunique(dropna=True),
                "wild_records": int((fold_df["EnzymeType"].astype(str) == "wild").sum()),
                "mutant_records": int(
                    (fold_df["EnzymeType"].astype(str) == "mutant").sum()
                ),
            }
        )
    return rows


def build_uniprot_residual_rows(task: str, df: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    fold_counts = df.groupby("UniProtID")["fold"].nunique()
    residual_ids = fold_counts[fold_counts > 1].index
    for uniprot_id in residual_ids:
        sub = df[df["UniProtID"] == uniprot_id]
        type_counts = sub["EnzymeType"].astype(str).value_counts().head(8)
        rows.append(
            {
                "task": task,
                "uniprot_id": uniprot_id,
                "records": len(sub),
                "folds": ",".join(str(item) for item in sorted(sub["fold"].unique())),
                "unique_sequences": sub["Sequence"].nunique(dropna=True),
                "unique_substrate_smiles": sub["Smiles"].nunique(dropna=True),
                "enzyme_type_summary": "; ".join(
                    f"{idx}:{value}" for idx, value in type_counts.items()
                ),
                "example_substrates": "; ".join(
                    sorted(set(sub["Substrate"].astype(str)))[:5]
                ),
            }
        )
    return rows


def build_cross_task_consistency(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    task_names = list(frames)
    for left_idx, left_name in enumerate(task_names):
        for right_name in task_names[left_idx + 1 :]:
            left = frames[left_name]
            right = frames[right_name]
            left_pair = make_key(left, ENTITY_KEYS["exact_enzyme_substrate_pair"])
            right_pair = make_key(right, ENTITY_KEYS["exact_enzyme_substrate_pair"])
            left_seq = clean_series(left["Sequence"])
            right_seq = clean_series(right["Sequence"])
            common_pairs = set(left_pair).intersection(set(right_pair))
            common_sequences = set(left_seq).intersection(set(right_seq))
            fold_mismatch = cross_task_fold_mismatch_rate(
                left.assign(_pair=left_pair)[["_pair", "fold"]],
                right.assign(_pair=right_pair)[["_pair", "fold"]],
            )
            rows.append(
                {
                    "left_task": left_name,
                    "right_task": right_name,
                    "left_records": len(left),
                    "right_records": len(right),
                    "common_exact_pairs": len(common_pairs),
                    "common_sequences": len(common_sequences),
                    "left_pair_overlap_rate": len(common_pairs)
                    / max(left_pair.nunique(dropna=True), 1),
                    "right_pair_overlap_rate": len(common_pairs)
                    / max(right_pair.nunique(dropna=True), 1),
                    "pair_fold_mismatch_rate_among_common_pairs": fold_mismatch,
                }
            )
    return pd.DataFrame(rows)


def cross_task_fold_mismatch_rate(left: pd.DataFrame, right: pd.DataFrame) -> float:
    left_fold = left.drop_duplicates("_pair").set_index("_pair")["fold"]
    right_fold = right.drop_duplicates("_pair").set_index("_pair")["fold"]
    common = left_fold.index.intersection(right_fold.index)
    if len(common) == 0:
        return math.nan
    return float((left_fold.loc[common] != right_fold.loc[common]).mean())


def load_bias_unbias_metrics(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()

    raw = pd.read_excel(path, sheet_name="fig.2h")
    rows: list[dict[str, Any]] = []
    header = raw.iloc[0].tolist()
    for _, record in raw.iloc[1:].iterrows():
        model_text = str(record.iloc[0])
        model = model_text.replace("(bias)", "").replace("(unbias)", "").strip()
        split = "random_split" if "(bias)" in model_text else "sequence_similarity_split"
        for start, target in [(1, "kcat"), (4, "Km")]:
            values = record.iloc[start : start + 3].tolist()
            metric_names = header[start : start + 3]
            metric_map = dict(zip(metric_names, values))
            rows.append(
                {
                    "source_figure": "Fig. 2h",
                    "model": model,
                    "split_protocol": split,
                    "target": target,
                    "pcc": float(metric_map["PCC"]),
                    "scc": float(metric_map["SCC"]),
                    "rmse": float(metric_map["RMSE"]),
                }
            )
    metrics = pd.DataFrame(rows)
    deltas = []
    for (model, target), group in metrics.groupby(["model", "target"]):
        random_row = group[group["split_protocol"] == "random_split"].iloc[0]
        sim_row = group[group["split_protocol"] == "sequence_similarity_split"].iloc[0]
        deltas.append(
            {
                "source_figure": "Fig. 2h",
                "model": model,
                "split_protocol": "random_minus_sequence_similarity",
                "target": target,
                "pcc": float(random_row["pcc"] - sim_row["pcc"]),
                "scc": float(random_row["scc"] - sim_row["scc"]),
                "rmse": float(random_row["rmse"] - sim_row["rmse"]),
            }
        )
    return pd.concat([metrics, pd.DataFrame(deltas)], ignore_index=True)


def cross_fold_stats(df: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    key = make_key(df, columns)
    key_folds = pd.DataFrame({"key": key, "fold": df["fold"]}).groupby("key")[
        "fold"
    ].nunique()
    affected = key.map(key_folds) > 1
    return {
        "record_rate": float(affected.mean()),
        "records": int(affected.sum()),
        "unique_keys": int((key_folds > 1).sum()),
    }


def make_key(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    values = df[columns].fillna("").astype(str)
    return values.apply(lambda row: "||".join(item.strip() for item in row), axis=1)


def clean_series(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def has_any_column(df: pd.DataFrame, tokens: list[str]) -> bool:
    lowered = [str(col).lower() for col in df.columns]
    return any(any(token in col for token in tokens) for col in lowered)


def value_counts_string(series: pd.Series) -> str:
    counts = series.value_counts(dropna=False).sort_index()
    return "; ".join(f"{key}:{value}" for key, value in counts.items())


def classify_status(row: dict[str, Any]) -> str:
    pair = float(row["cross_fold_exact_enzyme_substrate_pair_record_rate"])
    sequence = float(row["cross_fold_exact_sequence_record_rate"])
    uniprot = float(row["cross_fold_uniprot_record_rate"])
    substrate = float(row["cross_fold_substrate_smiles_record_rate"])
    if pair <= 0.001 and sequence <= 0.001 and uniprot <= 0.01 and substrate > 0.5:
        return "sequence-disjoint positive control with minor UniProt recurrence"
    if pair <= 0.001 and sequence <= 0.001 and uniprot <= 0.01:
        return "sequence-disjoint positive control with minor UniProt recurrence"
    if pair <= 0.001 and sequence <= 0.001:
        return "sequence-disjoint with residual enzyme-id dependency"
    return "residual enzyme-side dependency"


def build_interpretation(
    dependency: pd.DataFrame, source_metrics: pd.DataFrame
) -> list[str]:
    pair_max = dependency["cross_fold_exact_enzyme_substrate_pair_record_rate"].max()
    sequence_max = dependency["cross_fold_exact_sequence_record_rate"].max()
    uniprot_max = dependency["cross_fold_uniprot_record_rate"].max()
    substrate_min = dependency["cross_fold_substrate_smiles_record_rate"].min()
    pcc_delta = source_metrics[
        source_metrics["split_protocol"] == "random_minus_sequence_similarity"
    ]["pcc"].tolist()
    delta_text = (
        f"Random splitting inflates PCC by {min(pcc_delta):.3f}-{max(pcc_delta):.3f} "
        "over the sequence-similarity split in Fig. 2h."
        if pcc_delta
        else "Random-vs-similarity source metrics were not available."
    )
    return [
        "CataPro is a benchmark-aware positive-control case rather than a leakage case.",
        f"Across the three released tasks, exact enzyme-substrate pairs have max cross-fold record rate {pair_max:.3f}, and exact sequences have max cross-fold record rate {sequence_max:.3f}.",
        f"UniProt IDs have a small max cross-fold record rate {uniprot_max:.3f}, mostly reflecting wild-type/mutant records under the same accession rather than exact sequence recurrence.",
        f"Substrate SMILES are intentionally reused across folds, with min cross-fold record rate {substrate_min:.3f}; this means the benchmark mainly tests enzyme-side generalization.",
        delta_text,
        "The release does not carry row-level DOI/PMID provenance in the model tables, so provenance attribution remains a separate audit limitation.",
    ]


def summary_to_markdown(dependency: pd.DataFrame) -> str:
    cols = [
        "task",
        "records",
        "cross_fold_exact_enzyme_substrate_pair_record_rate",
        "cross_fold_exact_sequence_record_rate",
        "cross_fold_uniprot_record_rate",
        "cross_fold_substrate_smiles_record_rate",
        "benchmark_status",
    ]
    view = dependency[cols].copy()
    for col in view.columns:
        if col.endswith("_rate"):
            view[col] = view[col].map(lambda value: f"{100 * value:.1f}%")
    return markdown_table(view)


def summary_to_latex(dependency: pd.DataFrame) -> str:
    lines = [
        "% Auto-generated by 2_project/scripts/run_catapro_audit.py",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{CataPro protocol audit on the released 0.4 sequence-similarity ten-fold datasets. Rates denote records in a held-out fold that share an entity with the other nine folds.}",
        "\\label{tab:catapro-audit}",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Task & Records & Pair & Sequence & UniProt & Substrate \\\\",
        "\\midrule",
    ]
    for _, row in dependency.iterrows():
        lines.append(
            " & ".join(
                [
                    latex_escape(row["task"]),
                    f"{int(row['records']):,}",
                    percent(row["cross_fold_exact_enzyme_substrate_pair_record_rate"]),
                    percent(row["cross_fold_exact_sequence_record_rate"]),
                    percent(row["cross_fold_uniprot_record_rate"]),
                    percent(row["cross_fold_substrate_smiles_record_rate"]),
                ]
            )
            + " \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def make_bias_figure(source_metrics: pd.DataFrame, path: Path) -> None:
    filtered = source_metrics[
        source_metrics["split_protocol"].isin(
            ["random_split", "sequence_similarity_split"]
        )
    ].copy()
    if filtered.empty:
        path.write_text("<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8")
        return

    groups = [
        ("CataPro", "kcat"),
        ("CataPro", "Km"),
        ("UniKP", "kcat"),
        ("UniKP", "Km"),
    ]
    width = 760
    height = 360
    margin_left = 70
    margin_bottom = 70
    margin_top = 35
    plot_width = width - margin_left - 30
    plot_height = height - margin_top - margin_bottom
    bar_width = 34
    y_max = 0.9

    def x_pos(group_idx: int, offset: int) -> float:
        group_gap = plot_width / len(groups)
        return margin_left + group_idx * group_gap + 34 + offset * (bar_width + 8)

    def y_pos(value: float) -> float:
        return margin_top + plot_height * (1 - value / y_max)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="70" y="24" font-family="Arial" font-size="16" font-weight="700">CataPro Fig. 2h: random split inflates PCC</text>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_height}" x2="{width - 30}" y2="{margin_top + plot_height}" stroke="#333"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_height}" stroke="#333"/>',
    ]
    for tick in [0.0, 0.3, 0.6, 0.9]:
        y = y_pos(tick)
        svg.append(f'<line x1="{margin_left - 5}" y1="{y}" x2="{margin_left}" y2="{y}" stroke="#333"/>')
        svg.append(
            f'<text x="{margin_left - 12}" y="{y + 4}" font-family="Arial" font-size="11" text-anchor="end">{tick:.1f}</text>'
        )
        svg.append(f'<line x1="{margin_left}" y1="{y}" x2="{width - 30}" y2="{y}" stroke="#e7e7e7"/>')

    colors = {"random_split": "#4C78A8", "sequence_similarity_split": "#F58518"}
    labels = {"random_split": "Random", "sequence_similarity_split": "0.4 similarity"}
    for group_idx, (model, target) in enumerate(groups):
        for offset, split in enumerate(["random_split", "sequence_similarity_split"]):
            value = float(
                filtered[
                    (filtered["model"] == model)
                    & (filtered["target"] == target)
                    & (filtered["split_protocol"] == split)
                ]["pcc"].iloc[0]
            )
            x = x_pos(group_idx, offset)
            y = y_pos(value)
            svg.append(
                f'<rect x="{x}" y="{y}" width="{bar_width}" height="{margin_top + plot_height - y}" fill="{colors[split]}"/>'
            )
            svg.append(
                f'<text x="{x + bar_width / 2}" y="{y - 5}" font-family="Arial" font-size="10" text-anchor="middle">{value:.3f}</text>'
            )
        center = x_pos(group_idx, 0) + bar_width + 4
        svg.append(
            f'<text x="{center}" y="{height - 42}" font-family="Arial" font-size="12" text-anchor="middle">{model}</text>'
        )
        svg.append(
            f'<text x="{center}" y="{height - 25}" font-family="Arial" font-size="12" text-anchor="middle">{target}</text>'
        )

    legend_y = 44
    for idx, split in enumerate(["random_split", "sequence_similarity_split"]):
        x = width - 250 + idx * 115
        svg.append(f'<rect x="{x}" y="{legend_y}" width="14" height="14" fill="{colors[split]}"/>')
        svg.append(
            f'<text x="{x + 20}" y="{legend_y + 12}" font-family="Arial" font-size="12">{labels[split]}</text>'
        )
    svg.append(
        f'<text x="18" y="{margin_top + plot_height / 2}" transform="rotate(-90 18 {margin_top + plot_height / 2})" font-family="Arial" font-size="12" text-anchor="middle">PCC</text>'
    )
    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def build_analysis_markdown(
    inventory: pd.DataFrame,
    dependency: pd.DataFrame,
    fold_summary: pd.DataFrame,
    consistency: pd.DataFrame,
    residual_uniprot: pd.DataFrame,
    source_metrics: pd.DataFrame,
    artifacts: dict[str, Path],
) -> str:
    lines = [
        "# CataPro Benchmark Audit Case",
        "",
        "## Scope",
        "",
        f"- Paper DOI: `{SOURCE_PAPER_DOI}`.",
        f"- Public data/code: `{SOURCE_DATA_URL}` and `{SOURCE_CODE_URL}`.",
        "- Local audit scope: the released `0.4simi-10fold` CSV files for kcat, Km, and kcat/Km, plus Fig. 2h source data.",
        "- Interpretation: CataPro is best treated as a positive-control benchmark-design case. It explicitly addresses the random-split leakage risk that Argus audits in DLKcat and UniKP.",
        "",
        "## Paper Protocol Extraction",
        "",
        "- Data sources: BRENDA release 2023.1 and SABIO-RK v2.20 for kinetic records; UniProt for enzyme sequences; PubChem for substrate SMILES.",
        "- Record fields used by the released benchmark: EC number, enzyme type, organism, sequence, substrate name, substrate SMILES, UniProt ID, kinetic label, and fold ID.",
        "- Sequence retrieval policy: the final paper version uses UniProt IDs to retrieve sequences and discards records with multiple UniProt IDs; the authors state in the review history that they removed the earlier EC-plus-organism fallback.",
        "- Substrate retrieval policy: substrate names are mapped to PubChem SMILES, and substrate-name redundancy is removed through SMILES-level deduplication.",
        "- Duplicate label policy: for duplicate enzyme-sequence/substrate-SMILES pairs, the released benchmark retains the maximum kcat and the minimum Km.",
        "- Split policy: CD-HIT clustering at 0.4 sequence similarity is used before assigning records to ten folds, so each task is intended to have low sequence similarity between folds.",
        "- Evaluation caveat: the paper primarily uses ten-fold cross-validation plus external experimental validations. The review history explicitly discusses the absence of a separate final held-out test set, which makes external validation important for claims beyond fold-level generalization.",
        "",
        "## Dataset Inventory",
        "",
        markdown_table(inventory[
            [
                "task",
                "paper_reported_records",
                "released_records",
                "unique_exact_sequences",
                "unique_uniprot_ids",
                "unique_substrate_smiles",
                "duplicate_exact_enzyme_substrate_records",
                "row_level_pubmed_in_model_table",
                "row_level_doi_in_model_table",
            ]
        ]),
        "",
        "## Cross-Fold Dependency Audit",
        "",
        summary_to_markdown(dependency),
        "",
        "Key reading: exact enzyme-substrate pairs and exact sequences do not recur across folds in the released files. A small number of UniProt IDs recur across folds, largely because wild-type and mutant sequences under the same accession are assigned to different folds. Substrate SMILES and EC numbers recur across folds, so the benchmark is primarily an enzyme-side generalization benchmark rather than a fully reaction-pair OOD benchmark.",
        "",
        "## Residual UniProt Recurrence",
        "",
        markdown_table(residual_uniprot.head(30)),
        "",
        "## Random Split Inflation Evidence",
        "",
        markdown_table(source_metrics),
        "",
        "Fig. 2h source data show that random splitting substantially inflates CataPro and UniKP scores. This provides direct empirical support for Argus's central claim that benchmark protocol, not only model architecture, can dominate scientific ML conclusions.",
        "",
        "## Position in Argus",
        "",
        "- Recommended use in the paper: fourth case study as a positive-control / benchmark-repair validation case.",
        "- Contrast with DLKcat: DLKcat shows hidden dependency in a widely reused released split; CataPro shows how a later benchmark explicitly designs against the same failure mode.",
        "- Contrast with UniKP: UniKP exposes non-deterministic or under-specified random protocols; CataPro releases concrete fold assignments and source data for protocol comparison.",
        "- Contrast with CatPred: CatPred removes exact pair overlap but leaves substantial high-identity sequence-cluster dependence; CataPro more aggressively enforces sequence-side fold separation, while still retaining substrate and EC reuse.",
        "- Best claim supported by this case: Argus is not only a detector of flawed benchmarks; it can also audit and document benchmark repairs, residual dependencies, and the precise scope of claimed generalization.",
        "",
        "## Cross-Task Fold Note",
        "",
        markdown_table(consistency),
        "",
        "The same enzyme-substrate pair can be assigned to different fold IDs across kcat, Km, and kcat/Km because the released folds are task-specific. This is acceptable for independent task benchmarks, but should be described as per-task ten-fold evaluation rather than a single global split.",
        "",
        "## Audit Limitation",
        "",
        "- The public model CSVs do not include row-level DOI/PMID fields. Paper-level data sources are documented as BRENDA, SABIO-RK, UniProt, and PubChem, with external validation datasets cited separately, but sample-level provenance attribution cannot be reconstructed from the released benchmark tables alone.",
        "- The release provides fold assignments, not the CD-HIT cluster membership file. This script validates exact sequence/UniProt disjointness across folds, but it does not independently rerun CD-HIT to verify every pairwise identity is below 0.4.",
        "",
        "## Generated Artifacts",
        "",
    ]
    for name, path in artifacts.items():
        lines.append(f"- `{name}`: `{path}`")
    lines.append("")
    return "\n".join(lines)


def latex_escape(text: object) -> str:
    out = str(text)
    replacements = {"&": "\\&", "_": "\\_", "%": "\\%"}
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return out


def percent(value: float) -> str:
    return f"{100 * float(value):.1f}\\%"


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    text_df = df.copy()
    for col in text_df.columns:
        text_df[col] = text_df[col].map(markdown_cell)

    headers = [str(col) for col in text_df.columns]
    rows = text_df.values.tolist()
    widths = [
        max(len(headers[idx]), *(len(str(row[idx])) for row in rows))
        for idx in range(len(headers))
    ]

    def fmt_row(values: list[object]) -> str:
        return "| " + " | ".join(
            str(value).ljust(widths[idx]) for idx, value in enumerate(values)
        ) + " |"

    lines = [
        fmt_row(headers),
        "| " + " | ".join("-" * width for width in widths) + " |",
    ]
    lines.extend(fmt_row(row) for row in rows)
    return "\n".join(lines)


def markdown_cell(value: object) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.4g}"
    text = str(value)
    return text.replace("\n", " ").replace("|", "\\|")


if __name__ == "__main__":
    main()
