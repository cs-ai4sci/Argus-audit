#!/usr/bin/env python3
"""Audit UniKP benchmark protocols and train/test dependencies.

This script treats UniKP as a released scientific ML benchmark rather than as a
model-reproduction target. It inspects the public datasets and source-code split
logic, creates a canonical inventory, and quantifies train/test dependency
structure under deterministic replays of the reported random protocols.

The replay seeds are not claimed to be the original UniKP splits. They are a
reproducible proxy for auditing the risk induced by random record-level splits
when exact enzyme/substrate pairs and protein sequences are repeated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from argus_experiments.case_agents import released_case_steps, write_case_agent_artifacts


SOURCE_PAPER_DOI = "10.1038/s41467-023-44113-1"
SOURCE_CODE_URL = "https://github.com/Luo-SynBioLab/UniKP"


@dataclass(frozen=True)
class TaskSpec:
    task: str
    label_name: str
    reported_protocol: str
    code_protocol: str
    reproducibility_finding: str
    replay_kind: str
    replay_count: int
    test_fraction: float
    code_evidence: str


TASK_SPECS: dict[str, TaskSpec] = {
    "kcat": TaskSpec(
        task="kcat",
        label_name="kcat",
        reported_protocol="90/10 random train/test split repeated five times on 16,838 filtered DLKcat samples.",
        code_protocol="UniKP_kcat.py samples 90% training indices with random.sample inside for i in range(10).",
        reproducibility_finding="No fixed seed or released fold IDs; paper reports five random splits while public script loops over ten split draws.",
        replay_kind="repeated_holdout",
        replay_count=5,
        test_fraction=0.10,
        code_evidence="UniKP_kcat.py:101-119",
    ),
    "km": TaskSpec(
        task="km",
        label_name="Km",
        reported_protocol="80/20 random train/test split on 11,722 BRENDA-derived Km samples.",
        code_protocol="UniKP_Km.py draws Myseed=random.randint(0,1000), then train_test_split(test_size=0.2, random_state=Myseed).",
        reproducibility_finding="The seed is itself random and no split file is released, so the reported split cannot be deterministically reconstructed from the script.",
        replay_kind="repeated_holdout",
        replay_count=5,
        test_fraction=0.20,
        code_evidence="UniKP_Km.py:105-108",
    ),
    "kcat_km": TaskSpec(
        task="kcat_km",
        label_name="kcat/Km",
        reported_protocol="Dataset divided randomly into five parts for evaluation on 910 samples.",
        code_protocol="UniKP_kcat_Km.py uses KFold(n_splits=5, shuffle=True) without random_state.",
        reproducibility_finding="Fold assignment is randomized without a fixed random_state or persisted fold IDs.",
        replay_kind="kfold",
        replay_count=5,
        test_fraction=0.20,
        code_evidence="UniKP_kcat_Km.py:105-118",
    ),
    "ph": TaskSpec(
        task="ph",
        label_name="kcat",
        reported_protocol="Paper describes an 80/20 split for the 636-sample pH dataset and an EF-UniKP nested 64/16/20 split.",
        code_protocol="UniKP_pH.py uses KFold(n_splits=5, shuffle=True); UniKP_pH_s2.py uses random.sample for 80% train/validation and 20% validation.",
        reproducibility_finding="The public scripts use unseeded random KFold or random.sample; the released rows do not include stable split/fold IDs.",
        replay_kind="kfold",
        replay_count=5,
        test_fraction=0.20,
        code_evidence="Enviroment factors/UniKP_pH.py:101-113; UniKP_pH_s2.py:103-112",
    ),
    "temperature": TaskSpec(
        task="temperature",
        label_name="kcat",
        reported_protocol="Paper describes an 80/20 split for the 572-sample temperature dataset and an EF-UniKP nested 64/16/20 split.",
        code_protocol="UniKP_temperature.py uses KFold(n_splits=5, shuffle=True); UniKP_temperature_s2.py uses random.sample for 80% train/validation and 20% validation.",
        reproducibility_finding="The public scripts use unseeded random KFold or random.sample; the released rows do not include stable split/fold IDs.",
        replay_kind="kfold",
        replay_count=5,
        test_fraction=0.20,
        code_evidence="Enviroment factors/UniKP_temperature.py:101-113; UniKP_temperature_s2.py:103-112",
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run UniKP benchmark audit.")
    parser.add_argument("--raw-dir", default="data/raw/unikp/github/UniKP/datasets")
    parser.add_argument("--output-dir", default="outputs/case_studies/unikp")
    parser.add_argument("--processed-dir", default="data/processed/unikp")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    output_dir = Path(args.output_dir)
    processed_dir = Path(args.processed_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    datasets = {
        "kcat": load_kcat(raw_dir),
        "km": load_km(raw_dir),
        "kcat_km": load_kcat_km(raw_dir),
        "ph": load_condition_dataset(raw_dir / "Generated_pH_unified_smiles_636.xlsx", task="ph", condition_name="pH"),
        "temperature": load_condition_dataset(
            raw_dir / "Generated_degree_unified_smiles_572.xlsx",
            task="temperature",
            condition_name="temperature_c",
        ),
    }

    inventory_rows = []
    metric_rows = []
    prepared_paths = {}
    for task, df in datasets.items():
        spec = TASK_SPECS[task]
        path = processed_dir / f"unikp_{task}_canonical.csv"
        df.to_csv(path, index=False)
        prepared_paths[task] = str(path)
        inventory_rows.append(build_inventory_row(task, df))
        metric_rows.extend(run_dependency_replays(df, spec, base_seed=args.seed))

    inventory = pd.DataFrame(inventory_rows)
    protocol = pd.DataFrame([build_protocol_row(spec) for spec in TASK_SPECS.values()])
    metrics = pd.DataFrame(metric_rows)
    summary = summarize_metrics(metrics)

    inventory_path = output_dir / "unikp_benchmark_inventory.csv"
    protocol_path = output_dir / "unikp_protocol_audit.csv"
    metrics_path = output_dir / "unikp_dependency_replays.csv"
    summary_path = output_dir / "unikp_dependency_summary.csv"
    table_md_path = output_dir / "table_unikp_audit_summary.md"
    table_tex_path = output_dir / "table_unikp_audit_summary.tex"
    report_path = output_dir / "unikp_audit_report.json"

    inventory.to_csv(inventory_path, index=False)
    protocol.to_csv(protocol_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    summary.to_csv(summary_path, index=False)
    table_md_path.write_text(summary_to_markdown(summary), encoding="utf-8")
    table_tex_path.write_text(summary_to_latex(summary), encoding="utf-8")

    figure_svg_path = output_dir / "fig_unikp_dependency_audit.svg"
    figure_pdf_path = output_dir / "fig_unikp_dependency_audit.pdf"
    make_figure(summary, figure_svg_path)
    make_pdf_figure(summary, figure_pdf_path)

    report = {
        "source_paper_doi": SOURCE_PAPER_DOI,
        "source_code_url": SOURCE_CODE_URL,
        "raw_dir": str(raw_dir),
        "processed_paths": prepared_paths,
        "seed": args.seed,
        "interpretation": (
            "Dependency rates are deterministic audit replays of the reported random protocols, "
            "not recovered official UniKP split files. Protocol findings are based on the public paper and source code."
        ),
        "artifacts": {
            "inventory": str(inventory_path),
            "protocol_audit": str(protocol_path),
            "dependency_replays": str(metrics_path),
            "dependency_summary": str(summary_path),
            "table_markdown": str(table_md_path),
            "table_latex": str(table_tex_path),
            "figure_svg": str(figure_svg_path),
            "figure_pdf": str(figure_pdf_path),
        },
        "summary": summary.to_dict(orient="records"),
        "protocol_findings": protocol.to_dict(orient="records"),
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    agent_artifacts = write_case_agent_artifacts(
        benchmark_name="UniKP",
        output_dir=output_dir,
        steps=released_case_steps(
            benchmark_name="UniKP",
            inventory_artifacts={
                "inventory": inventory_path,
                **{f"canonical_{task}": path for task, path in prepared_paths.items()},
            },
            schema_artifacts={f"canonical_{task}": path for task, path in prepared_paths.items()},
            protocol_artifacts={
                "protocol_audit": protocol_path,
            },
            dependency_artifacts={
                "dependency_replays": metrics_path,
                "dependency_summary": summary_path,
            },
            diagnostic_artifacts={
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
                "records": int(inventory["records"].sum()),
                "tasks": len(inventory),
                "protocol_status": "released_folds_unavailable_deterministic_replays",
                "dependency_rate": float(summary["any_argus_dependency_rate"].map(parse_percent).mean()),
            },
            protocol_detail={
                "replay_seed": args.seed,
                "replay_protocols": sorted(metrics["replay_kind"].unique().tolist()),
            },
            dependency_detail={
                "summary_rows": len(summary),
                "replay_rows": len(metrics),
            },
            diagnostic_detail={
                "diagnostic_type": "deterministic_random_protocol_replay",
            },
        ),
    )
    report["artifacts"].update(agent_artifacts)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("UniKP audit complete.")
    print(f"Wrote {inventory_path}")
    print(f"Wrote {protocol_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {table_md_path}")
    print(f"Wrote {figure_svg_path}")
    print(f"Wrote {figure_pdf_path}")
    print(summary_to_markdown(summary))


def load_kcat(raw_dir: Path) -> pd.DataFrame:
    path = raw_dir / "Kcat_combination_0918_wildtype_mutant.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for original_index, item in enumerate(raw):
        smiles = clean(item.get("Smiles", ""))
        try:
            value = float(item.get("Value", 0))
        except (TypeError, ValueError):
            continue
        if value <= 0 or "." in smiles:
            continue

        sequence = clean(item.get("Sequence", ""))
        substrate_name = clean(item.get("Substrate", ""))
        ec_number = clean(item.get("ECNumber", ""))
        organism = clean(item.get("Organism", ""))
        sequence_hash = stable_hash(sequence)
        substrate_hash = stable_hash(smiles or substrate_name)
        rows.append(
            base_row(
                record_id=f"UNIKP_KCAT_{len(rows):05d}",
                task="kcat",
                label_name="kcat",
                label_value=value,
                label_unit=clean(item.get("Unit", "")),
                sequence=sequence,
                substrate_smiles=smiles,
                substrate_name=substrate_name,
                enzyme_id=f"seq_{sequence_hash[:12]}",
                substrate_id=f"smiles_{substrate_hash[:12]}",
                reaction_id=f"ec::{ec_number}::substrate::{substrate_hash[:12]}",
                ec_number=ec_number,
                organism=organism,
                enzyme_type=clean(item.get("Type", "")),
                campaign_id=f"dlkcat_combined::ec::{ec_number}::organism::{slug(organism)}",
                original_index=original_index,
                kcat_value=value,
            )
        )
    return pd.DataFrame(rows)


def load_km(raw_dir: Path) -> pd.DataFrame:
    path = raw_dir / "Km_test_11722.pkl"
    df = pd.read_pickle(path)
    rows = []
    for original_index, item in df.reset_index(drop=True).iterrows():
        sequence = clean(item.get("Sequence", ""))
        smiles = clean(item.get("smiles", ""))
        kegg_id = clean(item.get("KEGG ID", ""))
        log_value = float(item.get("log10_KM"))
        value = float(10**log_value)
        sequence_hash = stable_hash(sequence)
        substrate_hash = stable_hash(smiles or kegg_id)
        rows.append(
            base_row(
                record_id=f"UNIKP_KM_{len(rows):05d}",
                task="km",
                label_name="Km",
                label_value=log_value,
                label_unit="log10_mM",
                sequence=sequence,
                substrate_smiles=smiles,
                substrate_name=kegg_id,
                enzyme_id=f"seq_{sequence_hash[:12]}",
                substrate_id=f"smiles_{substrate_hash[:12]}",
                reaction_id=f"kegg::{kegg_id}::substrate::{substrate_hash[:12]}",
                original_index=original_index,
                km_value=value,
            )
        )
    return pd.DataFrame(rows)


def load_kcat_km(raw_dir: Path) -> pd.DataFrame:
    path = raw_dir / "kcat_km_samples.xlsx"
    df = pd.read_excel(path, sheet_name="main")
    rows = []
    for original_index, item in df.reset_index(drop=True).iterrows():
        sequence = clean(item.get("Seqs", ""))
        smiles = clean(item.get("smiles", ""))
        value = float(item.get("kcat/KM Value [1/mMs-1]"))
        sequence_hash = stable_hash(sequence)
        substrate_hash = stable_hash(smiles)
        rows.append(
            base_row(
                record_id=f"UNIKP_KCATKM_{len(rows):05d}",
                task="kcat_km",
                label_name="kcat/Km",
                label_value=value,
                label_unit="1/(mM*s)",
                sequence=sequence,
                substrate_smiles=smiles,
                substrate_name="",
                enzyme_id=f"seq_{sequence_hash[:12]}",
                substrate_id=f"smiles_{substrate_hash[:12]}",
                reaction_id=f"kcatkm::substrate::{substrate_hash[:12]}",
                original_index=original_index,
            )
        )
    return pd.DataFrame(rows)


def load_condition_dataset(path: Path, task: str, condition_name: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    rows = []
    prefix = "PH" if task == "ph" else "TEMP"
    for original_index, item in df.reset_index(drop=True).iterrows():
        sequence = clean(item.get("Myseq", ""))
        smiles = clean(item.get("smiles", ""))
        substrate_name = clean(item.get("substrates", ""))
        value = float(item.get("Kcat_value"))
        condition_value = clean(item.get("pH_value", ""))
        sequence_hash = stable_hash(sequence)
        substrate_hash = stable_hash(smiles or substrate_name)
        assay_hash = stable_hash(f"{task}|{sequence_hash}|{substrate_hash}|{condition_value}")
        rows.append(
            base_row(
                record_id=f"UNIKP_{prefix}_{len(rows):05d}",
                task=task,
                label_name="kcat",
                label_value=value,
                label_unit="s^-1",
                sequence=sequence,
                substrate_smiles=smiles,
                substrate_name=substrate_name,
                enzyme_id=f"seq_{sequence_hash[:12]}",
                substrate_id=f"smiles_{substrate_hash[:12]}",
                reaction_id=f"{task}::substrate::{substrate_hash[:12]}",
                assay_id=f"assay_{assay_hash[:12]}",
                condition_name=condition_name,
                condition_value=condition_value,
                original_index=original_index,
                kcat_value=value,
            )
        )
    return pd.DataFrame(rows)


def base_row(
    *,
    record_id: str,
    task: str,
    label_name: str,
    label_value: float,
    label_unit: str,
    sequence: str,
    substrate_smiles: str,
    substrate_name: str,
    enzyme_id: str,
    substrate_id: str,
    reaction_id: str,
    original_index: int,
    ec_number: str = "",
    organism: str = "",
    enzyme_type: str = "",
    campaign_id: str = "",
    assay_id: str = "",
    condition_name: str = "",
    condition_value: str = "",
    kcat_value: float | str = "",
    km_value: float | str = "",
) -> dict[str, Any]:
    log10_value = math.log10(label_value) if label_value > 0 else ""
    sequence_hash = stable_hash(sequence)
    return {
        "record_id": record_id,
        "benchmark": "UniKP",
        "task": task,
        "original_index": original_index,
        "source_paper_doi": SOURCE_PAPER_DOI,
        "source_code_url": SOURCE_CODE_URL,
        "enzyme_id": enzyme_id,
        "sequence": sequence,
        "sequence_length": len(sequence),
        "sequence_cluster": f"exact_seq_{sequence_hash[:12]}",
        "enzyme_type": enzyme_type,
        "ec_number": ec_number,
        "ec_family": ec_family(ec_number),
        "organism": organism,
        "substrate_id": substrate_id,
        "substrate_name": substrate_name,
        "substrate_smiles": substrate_smiles,
        "reaction_id": reaction_id,
        "label_name": label_name,
        "label_value": label_value,
        "label_unit": label_unit,
        "log10_label_value": log10_value,
        "kcat_value": kcat_value,
        "km_value": km_value,
        "condition_name": condition_name,
        "condition_value": condition_value,
        "source_doi": "",
        "source_pmid": "",
        "database_source": "UniKP_released_dataset",
        "campaign_id": campaign_id,
        "assay_id": assay_id,
        "label_pipeline_id": f"UniKP_{task}",
    }


def build_inventory_row(task: str, df: pd.DataFrame) -> dict[str, Any]:
    spec = TASK_SPECS[task]
    return {
        "task": task,
        "records": int(len(df)),
        "unique_sequences": int(df["sequence_cluster"].nunique()),
        "unique_substrates": int(df["substrate_id"].nunique()),
        "unique_enzyme_substrate_pairs": int(df[["enzyme_id", "substrate_id"]].drop_duplicates().shape[0]),
        "label_name": spec.label_name,
        "reported_protocol": spec.reported_protocol,
        "code_protocol": spec.code_protocol,
        "reproducibility_finding": spec.reproducibility_finding,
    }


def build_protocol_row(spec: TaskSpec) -> dict[str, Any]:
    row = asdict(spec)
    row["source_paper_doi"] = SOURCE_PAPER_DOI
    row["source_code_url"] = SOURCE_CODE_URL
    return row


def run_dependency_replays(df: pd.DataFrame, spec: TaskSpec, base_seed: int) -> list[dict[str, Any]]:
    if spec.replay_kind == "kfold":
        split_vectors = kfold_splits(len(df), n_splits=spec.replay_count, seed=base_seed + task_offset(spec.task))
    else:
        split_vectors = [
            holdout_split(len(df), test_fraction=spec.test_fraction, seed=base_seed + task_offset(spec.task) + i)
            for i in range(spec.replay_count)
        ]

    rows = []
    for replay_index, split in enumerate(split_vectors):
        split_df = df.copy()
        split_df["split"] = split
        rows.append(compute_dependency_metrics(split_df, spec, replay_index))
    return rows


def holdout_split(n: int, test_fraction: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    order = np.arange(n)
    rng.shuffle(order)
    n_test = int(round(n * test_fraction))
    test_indices = set(order[:n_test].tolist())
    return np.array(["test" if i in test_indices else "train" for i in range(n)], dtype=object)


def kfold_splits(n: int, n_splits: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    order = np.arange(n)
    rng.shuffle(order)
    folds = np.array_split(order, n_splits)
    out = []
    for fold in folds:
        test_indices = set(fold.tolist())
        out.append(np.array(["test" if i in test_indices else "train" for i in range(n)], dtype=object))
    return out


def compute_dependency_metrics(df: pd.DataFrame, spec: TaskSpec, replay_index: int) -> dict[str, Any]:
    train = df[df["split"] == "train"].copy()
    test = df[df["split"] == "test"].copy()
    train_pairs = set(zip(train["enzyme_id"], train["substrate_id"], strict=False))
    train_sequences = set(train["sequence_cluster"])
    train_substrates = set(train["substrate_id"])
    train_reactions = set(nonempty(train["reaction_id"]))
    train_campaigns = set(nonempty(train["campaign_id"]))
    train_assays = set(nonempty(train["assay_id"]))
    train_exact = set(exact_signatures(train))

    l1 = []
    l2 = []
    l3 = []
    l4 = []
    l6 = []
    substrate_overlap = []
    reaction_overlap = []
    union = []
    for _, row in test.iterrows():
        pair = (row["enzyme_id"], row["substrate_id"])
        exact = exact_signature(row)
        has_l1 = exact in train_exact
        has_l2 = pair in train_pairs
        has_l3 = row["sequence_cluster"] in train_sequences
        has_l4 = clean(row.get("campaign_id", "")) in train_campaigns
        has_l6 = clean(row.get("assay_id", "")) in train_assays
        has_substrate = row["substrate_id"] in train_substrates
        has_reaction = clean(row.get("reaction_id", "")) in train_reactions
        l1.append(has_l1)
        l2.append(has_l2)
        l3.append(has_l3)
        l4.append(has_l4)
        l6.append(has_l6)
        substrate_overlap.append(has_substrate)
        reaction_overlap.append(has_reaction)
        union.append(has_l1 or has_l2 or has_l3 or has_l4 or has_l6)

    n_test = len(test)
    return {
        "task": spec.task,
        "replay_index": replay_index,
        "replay_kind": spec.replay_kind,
        "n_records": int(len(df)),
        "n_train": int(len(train)),
        "n_test": int(n_test),
        "reported_protocol": spec.reported_protocol,
        "code_protocol": spec.code_protocol,
        "reproducibility_finding": spec.reproducibility_finding,
        "affected_any_count": int(sum(union)),
        "affected_any_rate": rate(sum(union), n_test),
        "l1_exact_count": int(sum(l1)),
        "l1_exact_rate": rate(sum(l1), n_test),
        "l2_same_enzyme_substrate_count": int(sum(l2)),
        "l2_same_enzyme_substrate_rate": rate(sum(l2), n_test),
        "l3_same_sequence_count": int(sum(l3)),
        "l3_same_sequence_rate": rate(sum(l3), n_test),
        "l4_same_campaign_count": int(sum(l4)),
        "l4_same_campaign_rate": rate(sum(l4), n_test),
        "l6_same_assay_count": int(sum(l6)),
        "l6_same_assay_rate": rate(sum(l6), n_test),
        "aux_same_substrate_count": int(sum(substrate_overlap)),
        "aux_same_substrate_rate": rate(sum(substrate_overlap), n_test),
        "aux_same_reaction_count": int(sum(reaction_overlap)),
        "aux_same_reaction_rate": rate(sum(reaction_overlap), n_test),
    }


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    grouped = []
    for task, group in metrics.groupby("task", sort=False):
        spec = TASK_SPECS[task]
        total_records = int(group["n_records"].iloc[0])
        train_mean = group["n_train"].mean()
        test_mean = group["n_test"].mean()
        grouped.append(
            {
                "task": task,
                "records": total_records,
                "split_protocol": "5-fold CV replay" if spec.replay_kind == "kfold" else f"{spec.replay_count} holdout replays",
                "mean_train": round(train_mean, 1),
                "mean_test": round(test_mean, 1),
                "same_enzyme_substrate_rate": rounded_percent(group["l2_same_enzyme_substrate_rate"].mean()),
                "same_sequence_rate": rounded_percent(group["l3_same_sequence_rate"].mean()),
                "same_campaign_or_assay_rate": rounded_percent(
                    max(group["l4_same_campaign_rate"].mean(), group["l6_same_assay_rate"].mean())
                ),
                "any_argus_dependency_rate": rounded_percent(group["affected_any_rate"].mean()),
                "same_substrate_rate_aux": rounded_percent(group["aux_same_substrate_rate"].mean()),
                "replay_range_any": percent_range(group["affected_any_rate"]),
                "protocol_audit": spec.reproducibility_finding,
            }
        )
    return pd.DataFrame(grouped)


def summary_to_markdown(summary: pd.DataFrame) -> str:
    cols = [
        "task",
        "records",
        "split_protocol",
        "same_enzyme_substrate_rate",
        "same_sequence_rate",
        "any_argus_dependency_rate",
        "same_substrate_rate_aux",
        "replay_range_any",
    ]
    table = summary[cols].copy()
    headers = list(table.columns)
    rows = [[str(value) for value in row] for row in table.to_numpy().tolist()]
    widths = [
        max(len(str(header)), *(len(row[i]) for row in rows))
        for i, header in enumerate(headers)
    ]
    lines = [
        "| " + " | ".join(str(header).ljust(widths[i]) for i, header in enumerate(headers)) + " |",
        "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |")
    return "\n".join(lines) + "\n"


def summary_to_latex(summary: pd.DataFrame) -> str:
    lines = [
        "% Auto-generated by scripts/run_unikp_audit.py",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Argus audit of UniKP benchmark protocols and representative train--test dependencies. Dependency rates are deterministic replays of the reported random split protocols, not recovered official split files.}",
        "\\label{tab:unikp_audit}",
        "\\begin{tabular}{@{}llrrrr@{}}",
        "\\toprule",
        "Task & Split replay & Records & Same pair & Same seq. & Any dep. \\\\",
        "\\midrule",
    ]
    for _, row in summary.iterrows():
        task = latex_escape(str(row["task"]))
        split = latex_escape(short_split_label(str(row["split_protocol"])))
        lines.append(
            f"{task} & {split} & {int(row['records']):,} & "
            f"{latex_escape(str(row['same_enzyme_substrate_rate']))} & "
            f"{latex_escape(str(row['same_sequence_rate']))} & "
            f"{latex_escape(str(row['any_argus_dependency_rate']))} \\\\"
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def make_figure(summary: pd.DataFrame, path: Path) -> None:
    tasks = summary["task"].tolist()
    series = [
        ("Same pair", [parse_percent(v) for v in summary["same_enzyme_substrate_rate"]], "#3B82F6"),
        ("Same sequence", [parse_percent(v) for v in summary["same_sequence_rate"]], "#10B981"),
        ("Any dependency", [parse_percent(v) for v in summary["any_argus_dependency_rate"]], "#F97316"),
    ]
    width = 860
    height = 360
    margin_left = 70
    margin_right = 24
    margin_top = 56
    margin_bottom = 72
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    group_w = plot_w / len(tasks)
    bar_w = min(34, group_w / 5)

    def x_for(group_index: int, series_index: int) -> float:
        return margin_left + group_index * group_w + group_w / 2 + (series_index - 1) * (bar_w + 5) - bar_w / 2

    def y_for(value: float) -> float:
        return margin_top + plot_h * (1 - min(value, 100) / 100)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="70" y="28" font-family="Arial, sans-serif" font-size="16" font-weight="700">UniKP benchmark dependency audit</text>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{width - margin_right}" y2="{margin_top + plot_h}" stroke="#111827" stroke-width="1"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#111827" stroke-width="1"/>',
    ]
    for tick in [0, 25, 50, 75, 100]:
        y = y_for(tick)
        parts.append(f'<line x1="{margin_left}" y1="{y:.1f}" x2="{width - margin_right}" y2="{y:.1f}" stroke="#E5E7EB" stroke-width="1"/>')
        parts.append(f'<text x="{margin_left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="11" fill="#374151">{tick}</text>')
    parts.append(
        f'<text x="18" y="{margin_top + plot_h / 2:.1f}" transform="rotate(-90 18 {margin_top + plot_h / 2:.1f})" '
        'font-family="Arial, sans-serif" font-size="12" fill="#374151">Affected test records (%)</text>'
    )

    for i, task in enumerate(tasks):
        center = margin_left + i * group_w + group_w / 2
        parts.append(
            f'<text x="{center:.1f}" y="{height - 36}" text-anchor="middle" font-family="Arial, sans-serif" '
            f'font-size="12" fill="#111827">{xml_escape(task)}</text>'
        )
        for j, (_, values, color) in enumerate(series):
            value = values[i]
            x = x_for(i, j)
            y = y_for(value)
            h = margin_top + plot_h - y
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="{color}" rx="2"/>'
            )
            if value >= 25:
                parts.append(
                    f'<text x="{x + bar_w / 2:.1f}" y="{y - 4:.1f}" text-anchor="middle" '
                    f'font-family="Arial, sans-serif" font-size="10" fill="#111827">{value:.1f}</text>'
                )

    legend_x = width - 430
    for j, (name, _, color) in enumerate(series):
        x = legend_x + j * 140
        parts.append(f'<rect x="{x}" y="18" width="12" height="12" fill="{color}" rx="2"/>')
        parts.append(
            f'<text x="{x + 18}" y="29" font-family="Arial, sans-serif" font-size="12" fill="#374151">{xml_escape(name)}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def make_pdf_figure(summary: pd.DataFrame, path: Path) -> None:
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import landscape
        from reportlab.pdfgen import canvas
    except Exception as exc:  # pragma: no cover - optional artifact
        path.with_suffix(".txt").write_text(f"Could not render PDF figure: {exc}\n", encoding="utf-8")
        return

    width, height = landscape((360, 860))
    c = canvas.Canvas(str(path), pagesize=(width, height))
    margin_left = 70
    margin_right = 24
    margin_top = 56
    margin_bottom = 72
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    tasks = summary["task"].tolist()
    series = [
        ("Same pair", [parse_percent(v) for v in summary["same_enzyme_substrate_rate"]], colors.HexColor("#3B82F6")),
        ("Same sequence", [parse_percent(v) for v in summary["same_sequence_rate"]], colors.HexColor("#10B981")),
        ("Any dependency", [parse_percent(v) for v in summary["any_argus_dependency_rate"]], colors.HexColor("#F97316")),
    ]
    group_w = plot_w / len(tasks)
    bar_w = min(34, group_w / 5)

    def x_for(group_index: int, series_index: int) -> float:
        return margin_left + group_index * group_w + group_w / 2 + (series_index - 1) * (bar_w + 5) - bar_w / 2

    def y_for(value: float) -> float:
        return margin_bottom + plot_h * min(value, 100) / 100

    c.setFillColor(colors.white)
    c.rect(0, 0, width, height, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#111827"))
    c.setFont("Helvetica-Bold", 16)
    c.drawString(70, height - 30, "UniKP benchmark dependency audit")

    axis_y = margin_bottom
    axis_top = margin_bottom + plot_h
    c.setStrokeColor(colors.HexColor("#111827"))
    c.setLineWidth(1)
    c.line(margin_left, axis_y, width - margin_right, axis_y)
    c.line(margin_left, axis_y, margin_left, axis_top)

    c.setFont("Helvetica", 11)
    c.setFillColor(colors.HexColor("#374151"))
    for tick in [0, 25, 50, 75, 100]:
        y = y_for(tick)
        c.setStrokeColor(colors.HexColor("#E5E7EB"))
        c.line(margin_left, y, width - margin_right, y)
        c.setFillColor(colors.HexColor("#374151"))
        c.drawRightString(margin_left - 10, y - 4, str(tick))

    c.saveState()
    c.translate(18, margin_bottom + plot_h / 2)
    c.rotate(90)
    c.setFont("Helvetica", 12)
    c.drawCentredString(0, 0, "Affected test records (%)")
    c.restoreState()

    for i, task in enumerate(tasks):
        center = margin_left + i * group_w + group_w / 2
        c.setFillColor(colors.HexColor("#111827"))
        c.setFont("Helvetica", 12)
        c.drawCentredString(center, 36, task)
        for j, (_, values, color) in enumerate(series):
            value = values[i]
            x = x_for(i, j)
            y = y_for(value)
            h = y - axis_y
            c.setFillColor(color)
            c.roundRect(x, axis_y, bar_w, h, 2, fill=1, stroke=0)
            if value >= 25:
                c.setFillColor(colors.HexColor("#111827"))
                c.setFont("Helvetica", 10)
                c.drawCentredString(x + bar_w / 2, y + 5, f"{value:.1f}")

    legend_x = width - 430
    legend_y = height - 30
    for j, (name, _, color) in enumerate(series):
        x = legend_x + j * 140
        c.setFillColor(color)
        c.roundRect(x, legend_y, 12, 12, 2, fill=1, stroke=0)
        c.setFillColor(colors.HexColor("#374151"))
        c.setFont("Helvetica", 12)
        c.drawString(x + 18, legend_y + 2, name)

    c.showPage()
    c.save()


def exact_signatures(df: pd.DataFrame) -> list[tuple[str, ...]]:
    return [exact_signature(row) for _, row in df.iterrows()]


def exact_signature(row: pd.Series) -> tuple[str, ...]:
    return (
        clean(row.get("enzyme_id", "")),
        clean(row.get("substrate_id", "")),
        clean(row.get("reaction_id", "")),
        clean(row.get("label_name", "")),
        value_key(row.get("log10_label_value", "")),
        clean(row.get("condition_name", "")),
        clean(row.get("condition_value", "")),
    )


def nonempty(series: pd.Series) -> list[str]:
    values = []
    for value in series:
        text = clean(value)
        if text and text not in {"nan", "none", "unknown", "assay_unknown", "source_unknown"}:
            values.append(text)
    return values


def clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def slug(value: Any) -> str:
    return clean(value).lower().replace(" ", "_")


def stable_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()


def ec_family(ec_number: str) -> str:
    parts = clean(ec_number).split(".")
    if len(parts) >= 3:
        return ".".join(parts[:3])
    return clean(ec_number)


def value_key(value: Any) -> str:
    try:
        return f"{float(value):.8g}"
    except (TypeError, ValueError):
        return clean(value).lower()


def rate(count: int, total: int) -> float:
    return float(count) / float(total) if total else 0.0


def rounded_percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def percent_range(values: pd.Series) -> str:
    return f"{100 * values.min():.1f}-{100 * values.max():.1f}%"


def parse_percent(value: str) -> float:
    return float(str(value).rstrip("%"))


def task_offset(task: str) -> int:
    return sum(ord(ch) for ch in task) * 100


def latex_escape(value: str) -> str:
    return (
        value.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
        .replace("#", "\\#")
    )


def short_split_label(value: str) -> str:
    return value.replace("5 holdout replays", "5 holdout").replace("5-fold CV replay", "5-fold CV")


def xml_escape(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


if __name__ == "__main__":
    main()
