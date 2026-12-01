"""Downstream model evaluation for original vs repaired benchmark splits."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import os
import pandas as pd
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .case_agents import released_case_steps, write_case_agent_artifacts
from .io_utils import ensure_dir, write_json
from .oracle import build_gold_leakage
from .repair import RepairStrategy, repair_split


DLKCAT_LEAKAGE_TYPES = {
    "L2_near_duplicate_entity",
    "L3_homology",
    "L4_experimental_campaign",
}


@dataclass
class DownstreamConfig:
    dataset_path: str = "data/processed/dlkcat/dlkcat_argus.csv"
    output_dir: str = "outputs/downstream/dlkcat"
    case_output_dir: str = "outputs/case_studies/dlkcat"
    target_col: str = "log10_label_value"
    random_seed: int = 42
    max_train_matches_per_test_type: int = 3
    include_val_in_train: bool = True


class MeanRegressor:
    name = "mean_baseline"

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "MeanRegressor":
        self.mean_ = float(y.mean())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.mean_, dtype=float)


class HierarchicalGroupMeanRegressor:
    """Memorization-sensitive baseline using scientific grouping keys."""

    name = "hierarchical_group_mean"

    key_levels = (
        ("sequence_cluster", "substrate_id"),
        ("sequence_cluster",),
        ("campaign_id",),
        ("ec_number", "substrate_id"),
        ("ec_family", "substrate_id"),
        ("ec_number",),
        ("substrate_id",),
        ("organism",),
    )

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "HierarchicalGroupMeanRegressor":
        train = df.copy()
        train["_target"] = y.to_numpy(dtype=float)
        self.global_mean_ = float(train["_target"].mean())
        self.maps_: list[tuple[tuple[str, ...], dict[tuple[str, ...], float]]] = []
        for keys in self.key_levels:
            if not all(key in train.columns for key in keys):
                continue
            grouped = train.groupby(list(keys), dropna=False)["_target"].mean()
            mapping = {tuple(map(str, key if isinstance(key, tuple) else (key,))): float(value)
                       for key, value in grouped.items()}
            self.maps_.append((keys, mapping))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        preds = []
        for _, row in df.iterrows():
            pred = None
            for keys, mapping in self.maps_:
                key = tuple(str(row.get(k, "")) for k in keys)
                if key in mapping:
                    pred = mapping[key]
                    break
            preds.append(self.global_mean_ if pred is None else pred)
        return np.asarray(preds, dtype=float)


class HashedRidgeRegressor:
    name = "hashed_ridge"

    categorical_fields = (
        "sequence_cluster",
        "campaign_id",
        "ec_number",
        "ec_family",
        "organism",
        "substrate_id",
        "enzyme_type",
        "database_source",
    )
    numeric_fields = ("sequence_length",)

    def __init__(self, n_features: int = 2**15, alpha: float = 3.0) -> None:
        self.n_features = n_features
        self.alpha = alpha

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "HashedRidgeRegressor":
        X = self._transform(df)
        self.model_ = Ridge(alpha=self.alpha, random_state=0)
        self.model_.fit(X, y.to_numpy(dtype=float))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(self._transform(df))

    def _transform(self, df: pd.DataFrame):
        dicts = []
        for _, row in df.iterrows():
            features: dict[str, float] = {}
            for field in self.categorical_fields:
                if field in df.columns:
                    value = str(row.get(field, "")).strip()
                    if value and value.lower() != "nan":
                        features[f"{field}={value}"] = 1.0
            for field in self.numeric_fields:
                if field in df.columns:
                    try:
                        features[field] = float(row.get(field, 0.0))
                    except (TypeError, ValueError):
                        features[field] = 0.0
            dicts.append(features)
        hasher = FeatureHasher(n_features=self.n_features, input_type="dict", alternate_sign=False)
        return hasher.transform(dicts)


def run_dlkcat_downstream(config: DownstreamConfig) -> dict[str, Any]:
    output_dir = ensure_dir(config.output_dir)
    table_dir = ensure_dir(output_dir / "tables")
    df = pd.read_csv(config.dataset_path, low_memory=False)
    df = df[df[config.target_col].notna()].reset_index(drop=True)

    splits = build_evaluation_splits(df, config=config)
    models = [MeanRegressor(), HierarchicalGroupMeanRegressor(), HashedRidgeRegressor()]

    rows = []
    for split_name, split_assignment in splits.items():
        train_mask = split_assignment == "train"
        test_mask = split_assignment == "test"
        train_df = df.loc[train_mask].reset_index(drop=True)
        test_df = df.loc[test_mask].reset_index(drop=True)
        y_train = train_df[config.target_col].astype(float)
        y_test = test_df[config.target_col].astype(float)
        target_std = float(y_test.std(ddof=0))

        leakage_count, affected_tests = leakage_summary(
            df,
            split_assignment,
            max_train_matches_per_test_type=config.max_train_matches_per_test_type,
        )

        for model in models:
            fitted = model.fit(train_df, y_train)
            pred = fitted.predict(test_df)
            rows.append(
                {
                    "split": split_name,
                    "model": model.name,
                    "n_train": int(train_mask.sum()),
                    "n_test": int(test_mask.sum()),
                    "test_ratio": round(float(test_mask.sum()) / max(len(df), 1), 6),
                    "residual_findings": leakage_count,
                    "affected_test_records": affected_tests,
                    "affected_test_fraction": round(affected_tests / max(int(test_mask.sum()), 1), 6),
                    "target_mean": round(float(y_test.mean()), 6),
                    "target_std": round(target_std, 6),
                    "rmse": round(float(mean_squared_error(y_test, pred, squared=False)), 6),
                    "mae": round(float(mean_absolute_error(y_test, pred)), 6),
                    "r2": round(float(r2_score(y_test, pred)), 6),
                }
            )

    metrics = pd.DataFrame(rows)
    metrics["normalized_rmse"] = (metrics["rmse"] / metrics["target_std"].replace(0, np.nan)).round(6)
    metrics.to_csv(output_dir / "downstream_metrics.csv", index=False)

    comparison = build_comparison(metrics)
    comparison.to_csv(output_dir / "downstream_comparison.csv", index=False)
    paper_table = build_paper_table(metrics)
    paper_table.to_csv(output_dir / "downstream_paper_table.csv", index=False)
    write_markdown_tables(metrics, comparison, paper_table, table_dir)
    summary_path = write_paper_result_summary(output_dir, paper_table)
    figure_path = write_figures(metrics, output_dir)

    best_original = metrics[metrics["split"] == "official_random"].sort_values("rmse").iloc[0].to_dict()
    strongest_drop = comparison.sort_values("rmse_increase_vs_official", ascending=False).head(1)
    report = {
        "config": config.__dict__,
        "artifacts": {
            "metrics": str(output_dir / "downstream_metrics.csv"),
            "comparison": str(output_dir / "downstream_comparison.csv"),
            "paper_table": str(output_dir / "downstream_paper_table.csv"),
            "paper_summary": str(summary_path),
            "tables": str(table_dir),
            "figure": str(figure_path) if figure_path else "",
        },
        "best_official_random": best_original,
        "largest_rmse_increase": strongest_drop.iloc[0].to_dict() if not strongest_drop.empty else {},
    }
    write_json(output_dir / "downstream_report.json", report)
    agent_artifacts = write_dlkcat_downstream_agent_artifacts(
        config=config,
        output_dir=output_dir,
        metrics=metrics,
        comparison=comparison,
        paper_table=paper_table,
        downstream_report=report,
    )
    report["artifacts"]["case_agent_artifacts"] = agent_artifacts
    write_json(output_dir / "downstream_report.json", report)
    return report


def write_dlkcat_downstream_agent_artifacts(
    config: DownstreamConfig,
    output_dir: Path,
    metrics: pd.DataFrame,
    comparison: pd.DataFrame,
    paper_table: pd.DataFrame,
    downstream_report: dict[str, Any],
) -> dict[str, str]:
    """Align the DLKcat case-study trace with the paper-facing downstream audit.

    The generic CSV case study audits train-vs-test dependencies. The paper's
    DLKcat result uses train+validation as the training exposure, matching the
    downstream diagnostic setup. This function rewrites the DLKcat case agent
    artifacts so the primary dependency metric is the downstream exposure while
    preserving the train-only case-study report as supporting evidence.
    """

    case_output = ensure_dir(config.case_output_dir)
    case_report_path = case_output / "case_study_report.json"
    case_report = read_json_if_exists(case_report_path)
    normalized_input = case_output / "normalized_input.csv"
    argus_findings = case_output / "argus_findings.csv"
    argus_findings_by_type = case_output / "argus_findings_by_type.csv"
    repair_diagnostics = case_output / "repair_diagnostics.csv"
    repaired_splits = case_output / "repaired_splits.csv"

    official = paper_table[paper_table["split"] == "official_random"].iloc[0]
    repaired = paper_table[paper_table["split"] == "multi_constraint_repaired"].iloc[0]
    hashed_repair = comparison[
        (comparison["model"] == "hashed_ridge")
        & (comparison["split"] == "multi_constraint_repaired")
    ]
    hashed_repair_row = hashed_repair.iloc[0].to_dict() if not hashed_repair.empty else {}

    metrics_payload = {
        "records": int(len(pd.read_csv(config.dataset_path, usecols=["record_id"]))),
        "tasks": 1,
        "protocol_status": "reconstructed_official_split_train_validation_exposure",
        "argus_findings": int(official["residual_findings"]),
        "affected_test_fraction": float(official["affected_test_fraction"]),
        "repair_reduction": 1.0 - float(repaired["residual_findings"]) / max(float(official["residual_findings"]), 1.0),
        "performance_shift": {
            "hashed_ridge_official_r2": float(official["hashed_ridge_r2"]),
            "hashed_ridge_multi_constraint_r2": float(repaired["hashed_ridge_r2"]),
            "hashed_ridge_r2_drop": float(hashed_repair_row.get("r2_drop_vs_official", 0.0)),
        },
    }
    agent_artifacts = write_case_agent_artifacts(
        benchmark_name="DLKcat",
        output_dir=case_output,
        steps=released_case_steps(
            benchmark_name="DLKcat",
            inventory_artifacts={
                "source_dataset": config.dataset_path,
                "case_study_report": case_report_path,
            },
            schema_artifacts={
                "normalized_input": normalized_input,
            },
            protocol_artifacts={
                "case_study_report": case_report_path,
                "downstream_report": output_dir / "downstream_report.json",
                "downstream_paper_table": output_dir / "downstream_paper_table.csv",
            },
            dependency_artifacts={
                "argus_findings_train_only": argus_findings,
                "argus_findings_by_type_train_only": argus_findings_by_type,
                "downstream_metrics": output_dir / "downstream_metrics.csv",
                "downstream_paper_table": output_dir / "downstream_paper_table.csv",
            },
            diagnostic_artifacts={
                "repair_diagnostics_train_only": repair_diagnostics,
                "repaired_splits_train_only": repaired_splits,
                "downstream_comparison": output_dir / "downstream_comparison.csv",
                "downstream_figure": output_dir / "figure_downstream_r2_vs_repair.png",
                "downstream_tables": output_dir / "tables",
            },
            reporting_artifacts={
                "case_study_report": case_report_path,
                "downstream_report": output_dir / "downstream_report.json",
                "downstream_paper_table": output_dir / "downstream_paper_table.csv",
                "paper_result_summary": output_dir / "paper_result_summary.md",
            },
            metrics=metrics_payload,
            protocol_detail={
                "official_split": "reconstructed_from_dlkcat_run_model_seed_1234",
                "primary_training_exposure": "official train + validation",
                "include_val_in_train": config.include_val_in_train,
                "n_train_exposure": int(official["n_train"]),
                "n_test": int(official["n_test"]),
            },
            dependency_detail={
                "primary_dependency_metric": "downstream_official_random_train_plus_validation",
                "official_random_residual_findings": int(official["residual_findings"]),
                "official_random_affected_test_fraction": float(official["affected_test_fraction"]),
                "train_only_case_study_affected_test_fraction": case_report.get("contamination_proxy"),
                "train_only_case_study_findings": case_report.get("argus_findings"),
            },
            diagnostic_detail={
                "diagnostic_type": "downstream_performance_shift_after_split_repair",
                "multi_constraint_residual_findings": int(repaired["residual_findings"]),
                "hashed_ridge_official_r2": float(official["hashed_ridge_r2"]),
                "hashed_ridge_multi_constraint_r2": float(repaired["hashed_ridge_r2"]),
            },
        ),
    )
    if case_report:
        case_report["primary_paper_exposure"] = {
            "training_exposure": "official train + validation",
            "test_split": "official test",
            "affected_test_fraction": float(official["affected_test_fraction"]),
            "residual_findings": int(official["residual_findings"]),
            "hashed_ridge_official_r2": float(official["hashed_ridge_r2"]),
            "hashed_ridge_multi_constraint_r2": float(repaired["hashed_ridge_r2"]),
            "source": str(output_dir / "downstream_paper_table.csv"),
        }
        case_report.setdefault("artifacts", {}).update(agent_artifacts)
        write_json(case_report_path, case_report)
    return agent_artifacts


def read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_evaluation_splits(df: pd.DataFrame, config: DownstreamConfig) -> dict[str, pd.Series]:
    official = pd.Series("ignore", index=df.index, dtype="object")
    if config.include_val_in_train:
        official.loc[df["split"].isin(["train", "val"])] = "train"
    else:
        official.loc[df["split"] == "train"] = "train"
    official.loc[df["split"] == "test"] = "test"

    target_test_ratio = float((official == "test").sum()) / max(int((official != "ignore").sum()), 1)
    target_test_ratio = max(target_test_ratio, 0.05)

    split_df = df.copy()
    splits = {"official_random": official}
    repair_strategies = [
        RepairStrategy("sequence_cluster_repaired", ("sequence_cluster",)),
        RepairStrategy("campaign_repaired", ("campaign_id",)),
        RepairStrategy("multi_constraint_repaired", ("sequence_cluster", "campaign_id"), mode="component"),
    ]
    for strategy in repair_strategies:
        splits[strategy.name] = repair_split(
            split_df,
            strategy,
            test_ratio=target_test_ratio,
            seed=config.random_seed,
        )
    return splits


def leakage_summary(
    df: pd.DataFrame,
    split_assignment: pd.Series,
    max_train_matches_per_test_type: int,
) -> tuple[int, int]:
    audited = df.copy()
    audited["evaluation_split"] = split_assignment
    audited = audited[audited["evaluation_split"].isin(["train", "test"])]
    gold = build_gold_leakage(
        audited,
        split_col="evaluation_split",
        max_train_matches_per_test_type=max_train_matches_per_test_type,
        leakage_types=DLKCAT_LEAKAGE_TYPES,
    )
    return len(gold), len({item.test_record_id for item in gold})


def build_comparison(metrics: pd.DataFrame) -> pd.DataFrame:
    official = metrics[metrics["split"] == "official_random"][
        ["model", "rmse", "mae", "r2", "normalized_rmse", "residual_findings", "affected_test_fraction"]
    ].rename(
        columns={
            "rmse": "official_rmse",
            "mae": "official_mae",
            "r2": "official_r2",
            "normalized_rmse": "official_normalized_rmse",
            "residual_findings": "official_residual_findings",
            "affected_test_fraction": "official_affected_test_fraction",
        }
    )
    repaired = metrics[metrics["split"] != "official_random"].copy()
    merged = repaired.merge(official, on="model", how="left")
    merged["rmse_increase_vs_official"] = (merged["rmse"] - merged["official_rmse"]).round(6)
    merged["mae_increase_vs_official"] = (merged["mae"] - merged["official_mae"]).round(6)
    merged["r2_drop_vs_official"] = (merged["official_r2"] - merged["r2"]).round(6)
    merged["normalized_rmse_increase_vs_official"] = (
        merged["normalized_rmse"] - merged["official_normalized_rmse"]
    ).round(6)
    merged["leakage_reduction_vs_official"] = (
        1.0 - merged["residual_findings"] / merged["official_residual_findings"].replace(0, np.nan)
    ).round(6)
    return merged[
        [
            "model",
            "split",
            "official_rmse",
            "rmse",
            "rmse_increase_vs_official",
            "official_mae",
            "mae",
            "mae_increase_vs_official",
            "official_r2",
            "r2",
            "r2_drop_vs_official",
            "official_normalized_rmse",
            "normalized_rmse",
            "normalized_rmse_increase_vs_official",
            "official_residual_findings",
            "residual_findings",
            "leakage_reduction_vs_official",
            "affected_test_fraction",
        ]
    ]


def build_paper_table(metrics: pd.DataFrame) -> pd.DataFrame:
    split_info = metrics.groupby("split", as_index=False).agg(
        n_train=("n_train", "first"),
        n_test=("n_test", "first"),
        residual_findings=("residual_findings", "first"),
        affected_test_fraction=("affected_test_fraction", "first"),
        target_std=("target_std", "first"),
    )
    model_subset = metrics[metrics["model"].isin(["hierarchical_group_mean", "hashed_ridge"])]
    pivot = model_subset.pivot(index="split", columns="model", values=["rmse", "r2", "normalized_rmse"])
    pivot.columns = [f"{model}_{metric}" for metric, model in pivot.columns]
    pivot = pivot.reset_index()
    table = split_info.merge(pivot, on="split", how="left")
    order = {
        "official_random": 0,
        "sequence_cluster_repaired": 1,
        "campaign_repaired": 2,
        "multi_constraint_repaired": 3,
    }
    table["_order"] = table["split"].map(order).fillna(99)
    table = table.sort_values("_order").drop(columns="_order")
    return table


def write_paper_result_summary(output_dir: Path, paper_table: pd.DataFrame) -> Path:
    official = paper_table[paper_table["split"] == "official_random"].iloc[0]
    repaired = paper_table[paper_table["split"] == "multi_constraint_repaired"].iloc[0]
    text = "\n".join(
        [
            "# DLKcat Downstream Result Summary",
            "",
            "## Primary Exposure",
            "",
            "- Training exposure: official train + validation.",
            "- Held-out split: official test.",
            f"- Test records: {int(official['n_test']):,}.",
            f"- Affected test fraction: {float(official['affected_test_fraction']):.3f}.",
            f"- Residual findings: {int(official['residual_findings']):,}.",
            "",
            "## Repair Diagnostic",
            "",
            f"- Multi-constraint residual findings: {int(repaired['residual_findings']):,}.",
            f"- Hashed Ridge R2: {float(official['hashed_ridge_r2']):.3f} -> {float(repaired['hashed_ridge_r2']):.3f}.",
            f"- Hierarchical group mean R2: {float(official['hierarchical_group_mean_r2']):.3f} -> {float(repaired['hierarchical_group_mean_r2']):.3f}.",
            "",
            "This is a lightweight downstream diagnostic, not a retraining of the original DLKcat neural model.",
            "",
        ]
    )
    summary_path = output_dir / "paper_result_summary.md"
    summary_path.write_text(text, encoding="utf-8")
    return summary_path


def write_markdown_tables(
    metrics: pd.DataFrame,
    comparison: pd.DataFrame,
    paper_table: pd.DataFrame,
    table_dir: Path,
) -> None:
    summary_cols = [
        "split",
        "model",
        "n_train",
        "n_test",
        "residual_findings",
        "affected_test_fraction",
        "target_std",
        "rmse",
        "normalized_rmse",
        "mae",
        "r2",
    ]
    (table_dir / "table_downstream_metrics.md").write_text(
        "# Downstream Metrics\n\n" + metrics[summary_cols].to_markdown(index=False) + "\n",
        encoding="utf-8",
    )
    comparison_cols = [
        "model",
        "split",
        "official_rmse",
        "rmse",
        "rmse_increase_vs_official",
        "official_r2",
        "r2",
        "r2_drop_vs_official",
        "leakage_reduction_vs_official",
    ]
    (table_dir / "table_downstream_comparison.md").write_text(
        "# Original vs Repaired Split Comparison\n\n"
        + comparison[comparison_cols].to_markdown(index=False)
        + "\n",
        encoding="utf-8",
    )
    (table_dir / "table_downstream_paper.md").write_text(
        "# DLKcat Paper Table\n\n" + paper_table.to_markdown(index=False) + "\n",
        encoding="utf-8",
    )


def write_figures(metrics: pd.DataFrame, output_dir: Path) -> Path | None:
    mpl_cache = output_dir / "matplotlib_cache"
    xdg_cache = output_dir / "xdg_cache"
    mpl_cache.mkdir(parents=True, exist_ok=True)
    xdg_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
    os.environ.setdefault("XDG_CACHE_HOME", str(xdg_cache))
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return None

    plot_df = metrics[metrics["model"].isin(["hierarchical_group_mean", "hashed_ridge"])].copy()
    split_labels = {
        "official_random": "Official\nrandom",
        "sequence_cluster_repaired": "Sequence\nrepaired",
        "campaign_repaired": "Campaign\nrepaired",
        "multi_constraint_repaired": "Multi-constraint\nrepaired",
    }
    order = list(split_labels.keys())
    plot_df["split"] = pd.Categorical(plot_df["split"], categories=order, ordered=True)
    plot_df = plot_df.sort_values(["split", "model"])

    fig, ax1 = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(len(order))
    width = 0.34
    models = ["hierarchical_group_mean", "hashed_ridge"]
    colors = ["#5b7c99", "#c06c54"]
    for offset, model, color in zip([-width / 2, width / 2], models, colors):
        values = [
            float(plot_df[(plot_df["split"] == split) & (plot_df["model"] == model)]["r2"].iloc[0])
            for split in order
        ]
        ax1.bar(x + offset, values, width=width, label=model.replace("_", " "), color=color)

    ax1.set_ylabel("R2 on held-out test records")
    ax1.set_xticks(x)
    ax1.set_xticklabels([split_labels[item] for item in order])
    ax1.axhline(0, color="#333333", linewidth=0.8)
    ax1.set_ylim(min(-0.2, float(plot_df["r2"].min()) - 0.05), max(0.7, float(plot_df["r2"].max()) + 0.05))
    ax1.legend(frameon=False, loc="upper right")

    ax2 = ax1.twinx()
    leakage = [
        float(metrics[metrics["split"] == split]["affected_test_fraction"].iloc[0]) * 100
        for split in order
    ]
    ax2.plot(x, leakage, color="#222222", marker="o", linewidth=1.8, label="Affected test records")
    ax2.set_ylabel("Affected test records (%)")
    ax2.set_ylim(0, 100)

    fig.tight_layout()
    fig_path = output_dir / "figure_downstream_r2_vs_repair.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)
    return fig_path
