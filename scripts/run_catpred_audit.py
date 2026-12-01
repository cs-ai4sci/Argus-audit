#!/usr/bin/env python3
"""Audit CatPred benchmark splits and OOD dependency structure.

The CatPred release is useful for Argus because it exposes both a random
held-out split and sequence-cluster fields used to define OOD subsets. This
script audits the released processed datasets without retraining models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from argus_experiments.case_agents import released_case_steps, write_case_agent_artifacts


SOURCE_PAPER_DOI = "10.1038/s41467-025-57215-9"
SOURCE_DATA_DOI = "10.5281/zenodo.14775076"
SOURCE_CODE_URL = "https://github.com/maranasgroup/CatPred/releases/tag/1.0.1"

CLUSTER_LEVELS = [99, 80, 60, 40]
PAPER_RECORD_COUNTS = {
    "kcat": 23197,
    "km": 41174,
    "ki": 11929,
}

TASK_SPECS = {
    "kcat": {
        "label_name": "kcat",
        "target_col": "log10kcat_max",
        "smiles_col": "reactant_smiles",
        "smiles_cluster_prefix": "reactant_smiles",
        "aggregation": "maximum kcat retained for duplicate enzyme-reaction pairs",
        "reported_count": PAPER_RECORD_COUNTS["kcat"],
    },
    "km": {
        "label_name": "Km",
        "target_col": "log10km_mean",
        "smiles_col": "substrate_smiles",
        "smiles_cluster_prefix": "substrate_smiles",
        "aggregation": "geometric mean Km retained for duplicate enzyme-substrate pairs",
        "reported_count": PAPER_RECORD_COUNTS["km"],
    },
    "ki": {
        "label_name": "Ki",
        "target_col": "log10ki_mean",
        "smiles_col": "substrate_smiles",
        "smiles_cluster_prefix": "substrate_smiles",
        "aggregation": "geometric mean Ki retained for duplicate enzyme-substrate pairs",
        "reported_count": PAPER_RECORD_COUNTS["ki"],
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CatPred benchmark audit.")
    parser.add_argument(
        "--data-dir",
        default="data/processed/catpred/CatPred-DB/data",
        help="Directory containing released CatPred-DB/data files.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/case_studies/catpred",
        help="Directory for audit artifacts.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    data_dir = resolve_path(args.data_dir, project_root)
    output_dir = resolve_path(args.output_dir, project_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    canonical_dir = output_dir / "canonical"
    canonical_dir.mkdir(parents=True, exist_ok=True)

    inventory_rows: list[dict[str, Any]] = []
    dependency_rows: list[dict[str, Any]] = []
    ood_rows: list[dict[str, Any]] = []
    protocol_rows: list[dict[str, Any]] = []
    canonical_paths: dict[str, str] = {}

    for task in TASK_SPECS:
        frames = load_task_frames(data_dir, task)
        canonical = build_canonical_frame(task, frames["trainval"], frames["test"])
        canonical_path = canonical_dir / f"catpred_{task}_canonical_trainval_test.csv"
        canonical.to_csv(canonical_path, index=False)
        canonical_paths[task] = str(canonical_path)

        inventory_rows.append(build_inventory_row(task, frames))
        dependency_rows.append(build_dependency_row(task, frames["trainval"], frames["test"]))
        ood_rows.extend(build_ood_rows(task, frames["trainval"], frames["test"]))
        protocol_rows.append(build_protocol_row(task, frames))

    revision_summary = build_revision_split_summary(data_dir / "splits_revision")

    inventory = pd.DataFrame(inventory_rows)
    dependency = pd.DataFrame(dependency_rows)
    ood = pd.DataFrame(ood_rows)
    protocol = pd.DataFrame(protocol_rows)

    inventory_path = output_dir / "catpred_benchmark_inventory.csv"
    dependency_path = output_dir / "catpred_dependency_summary.csv"
    ood_path = output_dir / "catpred_ood_subset_summary.csv"
    protocol_path = output_dir / "catpred_protocol_audit.csv"
    revision_path = output_dir / "catpred_revision_split_summary.csv"
    table_md_path = output_dir / "table_catpred_audit_summary.md"
    table_tex_path = output_dir / "table_catpred_audit_summary.tex"
    report_path = output_dir / "catpred_audit_report.json"
    figure_svg_path = output_dir / "fig_catpred_dependency_audit.svg"
    figure_pdf_path = output_dir / "fig_catpred_dependency_audit.pdf"

    inventory.to_csv(inventory_path, index=False)
    dependency.to_csv(dependency_path, index=False)
    ood.to_csv(ood_path, index=False)
    protocol.to_csv(protocol_path, index=False)
    revision_summary.to_csv(revision_path, index=False)
    table_md_path.write_text(summary_to_markdown(dependency), encoding="utf-8")
    table_tex_path.write_text(summary_to_latex(dependency), encoding="utf-8")
    make_figure(dependency, figure_svg_path, figure_pdf_path)

    report = {
        "source_paper_doi": SOURCE_PAPER_DOI,
        "source_data_doi": SOURCE_DATA_DOI,
        "source_code_url": SOURCE_CODE_URL,
        "data_dir": str(data_dir),
        "interpretation": build_interpretation(dependency, inventory),
        "audit_scope": (
            "Official processed CatPred-DB split audit. Metrics use train+validation "
            "as the training exposure because released reproduction scripts train on "
            "random_trainval.csv and evaluate on random_test.csv."
        ),
        "artifacts": {
            "inventory": str(inventory_path),
            "protocol_audit": str(protocol_path),
            "dependency_summary": str(dependency_path),
            "ood_subset_summary": str(ood_path),
            "revision_split_summary": str(revision_path),
            "table_markdown": str(table_md_path),
            "table_latex": str(table_tex_path),
            "figure_svg": str(figure_svg_path),
            "figure_pdf": str(figure_pdf_path),
            "canonical_inputs": canonical_paths,
        },
        "inventory": inventory.to_dict(orient="records"),
        "dependency_summary": dependency.to_dict(orient="records"),
        "ood_subset_summary": ood.to_dict(orient="records"),
        "protocol_findings": protocol.to_dict(orient="records"),
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    agent_artifacts = write_case_agent_artifacts(
        benchmark_name="CatPred",
        output_dir=output_dir,
        steps=released_case_steps(
            benchmark_name="CatPred",
            inventory_artifacts={
                "inventory": inventory_path,
                **{f"canonical_{task}": path for task, path in canonical_paths.items()},
            },
            schema_artifacts={f"canonical_{task}": path for task, path in canonical_paths.items()},
            protocol_artifacts={
                "protocol_audit": protocol_path,
                "revision_split_summary": revision_path,
            },
            dependency_artifacts={
                "dependency_summary": dependency_path,
            },
            diagnostic_artifacts={
                "ood_subset_summary": ood_path,
                "revision_split_summary": revision_path,
                "dependency_figure_svg": figure_svg_path,
                "dependency_figure_pdf": figure_pdf_path,
            },
            reporting_artifacts={
                "audit_report": report_path,
                "table_markdown": table_md_path,
                "table_latex": table_tex_path,
                "figure_svg": figure_svg_path,
                "figure_pdf": figure_pdf_path,
            },
            metrics={
                "records": int(inventory["released_processed_records"].sum()),
                "tasks": len(inventory),
                "protocol_status": "pair_disjoint_split_with_residual_homology",
                "dependency_rate": float(dependency["any_enzyme_side_dependency_rate"].mean()),
                "residual_dependency_rate": float(dependency["same_sequence_99cluster_rate"].mean()),
            },
            protocol_detail={
                "training_exposure": "random_trainval",
                "cluster_levels": CLUSTER_LEVELS,
            },
            dependency_detail={
                "exact_pair_overlap_max": float(dependency["exact_enzyme_substrate_pair_overlap_rate"].max()),
                "same_sequence_99cluster_mean": float(dependency["same_sequence_99cluster_rate"].mean()),
            },
            diagnostic_detail={
                "diagnostic_type": "ood_subset_and_residual_homology_audit",
            },
        ),
    )
    report["artifacts"].update(agent_artifacts)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("CatPred audit complete.")
    print(f"Wrote {inventory_path}")
    print(f"Wrote {dependency_path}")
    print(f"Wrote {ood_path}")
    print(f"Wrote {protocol_path}")
    print(f"Wrote {revision_path}")
    print(f"Wrote {table_md_path}")
    print(f"Wrote {figure_svg_path}")
    print(f"Wrote {figure_pdf_path}")
    print(summary_to_markdown(dependency))


def resolve_path(path_text: str, project_root: Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else project_root / path


def load_task_frames(data_dir: Path, task: str) -> dict[str, pd.DataFrame]:
    task_dir = data_dir / task
    frames = {}
    for split in ["train", "val", "trainval", "test", "trainvaltest"]:
        path = task_dir / f"{task}-random_{split}.csv"
        df = pd.read_csv(path, low_memory=False)
        frames[split] = df
    return frames


def build_inventory_row(task: str, frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    spec = TASK_SPECS[task]
    all_df = frames["trainvaltest"]
    smiles_col = spec["smiles_col"]
    pair_key = exact_pair_key(all_df, smiles_col)
    source_counts = value_counts_string(all_df, "sequence_source")

    row: dict[str, Any] = {
        "task": task,
        "paper_reported_records": spec["reported_count"],
        "released_processed_records": len(all_df),
        "released_minus_paper_count": len(all_df) - int(spec["reported_count"]),
        "train_records": len(frames["train"]),
        "validation_records": len(frames["val"]),
        "trainval_records": len(frames["trainval"]),
        "test_records": len(frames["test"]),
        "unique_sequences": all_df["sequence"].nunique(dropna=True),
        "unique_uniprot": all_df["uniprot"].nunique(dropna=True),
        "unique_substrate_or_reaction_smiles": all_df[smiles_col].nunique(dropna=True),
        "unique_exact_enzyme_substrate_pairs": pair_key.nunique(dropna=True),
        "unique_ec_numbers": all_df["ec"].nunique(dropna=True),
        "row_level_pubmed_in_model_table": "pubmed_id" in all_df.columns,
        "row_level_doi_in_model_table": "doi" in all_df.columns or "source_doi" in all_df.columns,
        "sequence_source_distribution": source_counts,
        "target_column": spec["target_col"],
        "substrate_or_reaction_column": smiles_col,
        "duplicate_label_policy": spec["aggregation"],
    }
    return row


def build_dependency_row(task: str, train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    spec = TASK_SPECS[task]
    smiles_col = spec["smiles_col"]
    smiles_cluster_prefix = spec["smiles_cluster_prefix"]

    train_pair = set(exact_pair_key(train, smiles_col))
    test_pair = exact_pair_key(test, smiles_col)
    exact_pair_overlap = match_rate(test_pair, train_pair)

    row: dict[str, Any] = {
        "task": task,
        "train_exposure": "random_trainval",
        "train_exposure_records": len(train),
        "test_records": len(test),
        "exact_enzyme_substrate_pair_overlap_rate": exact_pair_overlap,
        "same_sequence_rate": match_rate(test["sequence"], set(clean_series(train["sequence"]))),
        "same_uniprot_rate": match_rate(test["uniprot"], set(clean_series(train["uniprot"]))),
        "same_substrate_or_reaction_smiles_rate": match_rate(test[smiles_col], set(clean_series(train[smiles_col]))),
        "same_ec_rate": match_rate(test["ec"], set(clean_series(train["ec"]))),
        "same_taxonomy_rate": match_rate(test["taxonomy_id"], set(clean_series(train["taxonomy_id"]))),
        "same_sequence_source_rate": match_rate(
            test["sequence_source"], set(clean_series(train["sequence_source"]))
        ),
    }

    for level in CLUSTER_LEVELS:
        seq_col = f"sequence_{level}cluster"
        smi_col = f"{smiles_cluster_prefix}_{level}cluster"
        seq_rate = match_rate(test[seq_col], set(clean_series(train[seq_col])))
        row[f"same_sequence_{level}cluster_rate"] = seq_rate
        row[f"ood_sequence_{level}cluster_rate"] = 1.0 - seq_rate
        row[f"same_substrate_{level}cluster_rate"] = match_rate(test[smi_col], set(clean_series(train[smi_col])))

    row["any_enzyme_side_dependency_rate"] = max(
        row["exact_enzyme_substrate_pair_overlap_rate"],
        row["same_sequence_rate"],
        row["same_uniprot_rate"],
        row["same_sequence_99cluster_rate"],
    )
    return row


def build_ood_rows(task: str, train: pd.DataFrame, test: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for level in CLUSTER_LEVELS:
        col = f"sequence_{level}cluster"
        train_clusters = set(clean_series(train[col]))
        test_clusters = clean_series(test[col])
        ood_mask = ~test_clusters.isin(train_clusters)
        rows.append(
            {
                "task": task,
                "cluster_level": level,
                "heldout_test_records": len(test),
                "ood_test_records": int(ood_mask.sum()),
                "ood_test_rate": safe_divide(int(ood_mask.sum()), len(test)),
                "train_sequence_clusters": len(train_clusters),
                "test_sequence_clusters": int(test_clusters.nunique(dropna=True)),
                "shared_train_test_sequence_clusters": int(test_clusters[test_clusters.isin(train_clusters)].nunique()),
                "definition": (
                    f"Test records whose sequence_{level}cluster is absent from random_trainval.csv."
                ),
            }
        )
    return rows


def build_protocol_row(task: str, frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    dep = build_dependency_row(task, frames["trainval"], frames["test"])
    count_delta = len(frames["trainvaltest"]) - int(TASK_SPECS[task]["reported_count"])
    if dep["exact_enzyme_substrate_pair_overlap_rate"] == 0:
        pair_finding = "Confirmed in released split: no exact enzyme-substrate pair overlap between train+validation and test."
    else:
        pair_finding = (
            "Released split has exact enzyme-substrate pair overlap; this conflicts with the stated pair-disjoint protocol."
        )

    return {
        "task": task,
        "reported_protocol": (
            "Random 80/10/10 train/validation/test split; held-out test excludes repeated enzyme-substrate pairs; "
            "OOD subsets are defined by sequence-cluster absence from training exposure at 99/80/60/40 identity."
        ),
        "released_split_files": (
            f"{task}-random_train.csv; {task}-random_val.csv; {task}-random_trainval.csv; "
            f"{task}-random_test.csv; {task}-random_trainvaltest.csv"
        ),
        "training_exposure_used_for_audit": "random_trainval.csv",
        "exact_pair_disjoint_finding": pair_finding,
        "homology_dependency_finding": (
            f"{format_percent(dep['same_sequence_99cluster_rate'])} of held-out test records still share a "
            "99% sequence cluster with train+validation; CatPred therefore needs its OOD subsets for a stricter benchmark."
        ),
        "source_traceability_finding": (
            "Model split tables expose database/sequence-source labels but do not carry row-level DOI/PMID fields; "
            "SABIO processed source contains pubmed_id, whereas the processed BRENDA table has no DOI/PMID column."
        ),
        "released_vs_paper_count_finding": (
            f"Released processed table has {len(frames['trainvaltest'])} records versus {TASK_SPECS[task]['reported_count']} "
            f"reported in the paper (delta {count_delta})."
        ),
    }


def build_revision_split_summary(split_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if not split_dir.exists():
        return pd.DataFrame(rows)

    for iteration_dir in sorted(split_dir.glob("iteration_*"), key=iteration_sort_key):
        iteration = iteration_dir.name
        for task in TASK_SPECS:
            train_files = sorted(iteration_dir.glob(f"{task}_train_split_*.csv"))
            test_files = sorted(iteration_dir.glob(f"{task}_test_split_*.csv"))
            if not train_files or not test_files:
                continue
            train_n = count_csv_rows(train_files[0])
            test_n = count_csv_rows(test_files[0])
            row: dict[str, Any] = {
                "iteration": iteration,
                "task": task,
                "train_file": train_files[0].name,
                "test_file": test_files[0].name,
                "train_records": train_n,
                "test_records": test_n,
                "test_fraction": safe_divide(test_n, train_n + test_n),
            }
            for level in CLUSTER_LEVELS:
                ood_files = sorted(iteration_dir.glob(f"{task}-seq_test_sequence_{level}cluster.csv"))
                ood_n = count_csv_rows(ood_files[0]) if ood_files else 0
                row[f"sequence_{level}cluster_ood_records"] = ood_n
                row[f"sequence_{level}cluster_ood_rate_vs_revision_test"] = safe_divide(ood_n, test_n)
            rows.append(row)
    return pd.DataFrame(rows)


def build_canonical_frame(task: str, trainval: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    spec = TASK_SPECS[task]
    smiles_col = spec["smiles_col"]
    target_col = spec["target_col"]
    smiles_cluster_prefix = spec["smiles_cluster_prefix"]

    frames = []
    for split, source in [("train", trainval), ("test", test)]:
        df = source.copy()
        out = pd.DataFrame()
        out["record_id"] = [f"CATPRED_{task.upper()}_{split.upper()}_{i:05d}" for i in range(len(df))]
        out["task"] = task
        out["split"] = split
        out["enzyme_id"] = df["uniprot"].fillna("").astype(str)
        out.loc[out["enzyme_id"].isin(["", "nan", "None"]), "enzyme_id"] = (
            "seq_" + df["sequence"].fillna("").map(stable_hash).str[:12]
        )
        out["substrate_id"] = df[smiles_col].fillna("").astype(str)
        out["reaction_id"] = make_reaction_id(df, smiles_col)
        out["sequence_cluster"] = df["sequence_99cluster"].astype(str)
        out["source_doi"] = "source_unknown"
        out["campaign_id"] = (
            task
            + "::ec::"
            + df["ec"].fillna("").astype(str)
            + "::substrate::"
            + df[smiles_col].fillna("").map(stable_hash).str[:12]
        )
        out["assay_id"] = (
            task
            + "::ph::"
            + df["ph"].fillna("NA").astype(str)
            + "::temp::"
            + df["temperature"].fillna("NA").astype(str)
        )
        out["label_pipeline_id"] = f"catpred::{task}::{spec['aggregation']}"
        out["label_value"] = df[target_col]
        out["sequence"] = df["sequence"]
        out["uniprot"] = df["uniprot"]
        out["ec"] = df["ec"]
        out["taxonomy_id"] = df["taxonomy_id"]
        out["source_database_or_sequence_source"] = df["sequence_source"]
        out["substrate_or_reaction_smiles"] = df[smiles_col]
        out["kcat_value"] = np.nan
        out["km_value"] = np.nan
        if task == "kcat":
            out["kcat_value"] = df["value"]
        elif task == "km":
            out["km_value"] = df["value"]
        for level in CLUSTER_LEVELS:
            out[f"sequence_{level}cluster"] = df[f"sequence_{level}cluster"]
            out[f"substrate_{level}cluster"] = df[f"{smiles_cluster_prefix}_{level}cluster"]
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def make_reaction_id(df: pd.DataFrame, smiles_col: str) -> pd.Series:
    if "reaction_smiles" in df.columns:
        values = df["reaction_smiles"].fillna("").astype(str)
    else:
        values = df[smiles_col].fillna("").astype(str)
    return "rxn_" + values.map(stable_hash).str[:16]


def exact_pair_key(df: pd.DataFrame, smiles_col: str) -> pd.Series:
    if "group" in df.columns:
        return clean_series(df["group"])
    return clean_series(df["sequence"]) + "__" + clean_series(df[smiles_col])


def clean_series(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def match_rate(test_values: pd.Series, train_values: set[str]) -> float:
    cleaned = clean_series(test_values)
    valid = ~cleaned.str.lower().isin({"", "nan", "none"})
    if int(valid.sum()) == 0:
        return 0.0
    return float(cleaned[valid].isin(train_values).mean())


def value_counts_string(df: pd.DataFrame, column: str) -> str:
    if column not in df.columns:
        return ""
    counts = df[column].fillna("NA").astype(str).value_counts()
    return "; ".join(f"{idx}={value}" for idx, value in counts.items())


def safe_divide(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def stable_hash(value: Any) -> str:
    text = "" if pd.isna(value) else str(value)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def count_csv_rows(path: Path) -> int:
    with path.open("rb") as handle:
        n_lines = sum(1 for _ in handle)
    return max(0, n_lines - 1)


def iteration_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"iteration_(\d+)", path.name)
    return (int(match.group(1)) if match else 999999, path.name)


def format_percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def summary_to_markdown(summary: pd.DataFrame) -> str:
    columns = [
        "task",
        "train_exposure_records",
        "test_records",
        "exact_enzyme_substrate_pair_overlap_rate",
        "same_sequence_rate",
        "same_sequence_99cluster_rate",
        "same_sequence_80cluster_rate",
        "same_sequence_60cluster_rate",
        "same_sequence_40cluster_rate",
        "same_substrate_or_reaction_smiles_rate",
    ]
    table = summary[columns].copy()
    for column in table.columns:
        if column.endswith("_rate"):
            table[column] = table[column].map(format_percent)
    return table.to_markdown(index=False)


def summary_to_latex(summary: pd.DataFrame) -> str:
    columns = [
        "task",
        "train_exposure_records",
        "test_records",
        "exact_enzyme_substrate_pair_overlap_rate",
        "same_sequence_rate",
        "same_sequence_99cluster_rate",
        "same_sequence_80cluster_rate",
        "same_sequence_60cluster_rate",
        "same_sequence_40cluster_rate",
        "same_substrate_or_reaction_smiles_rate",
    ]
    table = summary[columns].copy()
    rename = {
        "task": "Task",
        "train_exposure_records": "Train+val",
        "test_records": "Test",
        "exact_enzyme_substrate_pair_overlap_rate": "Exact pair",
        "same_sequence_rate": "Exact seq.",
        "same_sequence_99cluster_rate": "Seq. 99",
        "same_sequence_80cluster_rate": "Seq. 80",
        "same_sequence_60cluster_rate": "Seq. 60",
        "same_sequence_40cluster_rate": "Seq. 40",
        "same_substrate_or_reaction_smiles_rate": "Substrate/reaction",
    }
    table = table.rename(columns=rename)
    for column in table.columns:
        if column not in {"Task", "Train+val", "Test"}:
            table[column] = table[column].map(format_percent)
    return table.to_latex(index=False, escape=True)


def make_figure(summary: pd.DataFrame, svg_path: Path, pdf_path: Path) -> None:
    try:
        cache_dir = svg_path.parent / "matplotlib_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(cache_dir)
        os.environ["XDG_CACHE_HOME"] = str(cache_dir)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - figure is optional for audit data.
        svg_path.with_suffix(".error.txt").write_text(str(exc), encoding="utf-8")
        return

    tasks = summary["task"].tolist()
    metrics = [
        ("Exact pair", "exact_enzyme_substrate_pair_overlap_rate", "#2f5597"),
        ("Exact seq.", "same_sequence_rate", "#70ad47"),
        ("Seq. 99 cluster", "same_sequence_99cluster_rate", "#ffc000"),
        ("Seq. 40 cluster", "same_sequence_40cluster_rate", "#c55a11"),
    ]
    x = np.arange(len(tasks))
    width = 0.18

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for idx, (label, column, color) in enumerate(metrics):
        values = summary[column].to_numpy(dtype=float) * 100
        offset = (idx - (len(metrics) - 1) / 2) * width
        ax.bar(x + offset, values, width=width, label=label, color=color)

    ax.set_ylabel("Held-out test records with train+val dependency (%)")
    ax.set_ylim(0, 105)
    ax.set_xticks(x)
    ax.set_xticklabels(tasks)
    ax.set_title("CatPred official split: pair-disjoint but homology-related")
    ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(svg_path)
    fig.savefig(pdf_path)
    plt.close(fig)


def build_interpretation(dependency: pd.DataFrame, inventory: pd.DataFrame) -> list[str]:
    exact_pair = dependency["exact_enzyme_substrate_pair_overlap_rate"].max()
    seq99 = dependency.set_index("task")["same_sequence_99cluster_rate"].to_dict()
    count_deltas = inventory.set_index("task")["released_minus_paper_count"].to_dict()
    return [
        (
            "The released CatPred random split satisfies the stated exact-pair constraint: "
            f"maximum exact enzyme-substrate overlap across tasks is {format_percent(exact_pair)}."
        ),
        (
            "The held-out split is still not a sequence-disjoint benchmark. The share of held-out test records "
            "sharing a 99% sequence cluster with train+validation is "
            + ", ".join(f"{task}={format_percent(value)}" for task, value in seq99.items())
            + "."
        ),
        (
            "This makes CatPred a useful positive-control case for Argus: the benchmark repairs the most obvious "
            "enzyme-substrate-pair leakage, but explicitly requires OOD subsets to evaluate homology extrapolation."
        ),
        (
            "The official processed release differs from the paper-level counts for at least one task: "
            + ", ".join(f"{task} delta={int(delta)}" for task, delta in count_deltas.items())
            + "."
        ),
        (
            "Row-level publication provenance remains incomplete in the model split tables: no DOI/PMID columns are "
            "present, although processed SABIO sources include pubmed_id."
        ),
    ]


if __name__ == "__main__":
    main()
