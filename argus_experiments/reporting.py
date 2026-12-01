"""Table rendering helpers for paper-facing artifacts."""

from __future__ import annotations

import pandas as pd


def detection_markdown(summary: pd.DataFrame) -> str:
    cols = [
        "auditor",
        "precision",
        "recall",
        "f1",
        "predicted_pairs",
        "gold_pairs",
        "affected_test_recall",
    ]
    table = summary[cols].copy()
    return table.to_markdown(index=False)


def repair_markdown(repair: pd.DataFrame) -> str:
    cols = [
        "strategy",
        "repair_score",
        "leakage_reduction",
        "residual_gold_pairs",
        "test_ratio",
        "label_shift",
        "constraints",
    ]
    table = repair[cols].copy()
    return table.to_markdown(index=False)


def write_paper_tables(
    detection_summary: pd.DataFrame,
    detection_by_type: pd.DataFrame,
    repair_summary: pd.DataFrame,
    output_dir,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "table_detection_summary.md").write_text(
        "# Detection Summary\n\n" + detection_markdown(detection_summary) + "\n",
        encoding="utf-8",
    )
    (output_dir / "table_repair_summary.md").write_text(
        "# Repair Summary\n\n" + repair_markdown(repair_summary) + "\n",
        encoding="utf-8",
    )
    pivot = detection_by_type.pivot_table(
        index="auditor",
        columns="leakage_type",
        values="f1",
        aggfunc="first",
    ).reset_index()
    (output_dir / "table_detection_by_type.md").write_text(
        "# Detection F1 by Leakage Type\n\n" + pivot.to_markdown(index=False) + "\n",
        encoding="utf-8",
    )
