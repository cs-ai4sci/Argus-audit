#!/usr/bin/env python3
"""Build paper-ready cross-benchmark audit artifacts.

This script consolidates the completed DLKcat, UniKP, CatPred, and CataPro
audits into one result package for the manuscript. It intentionally reads the generated
case-study artifacts rather than hard-coding reported numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape as xml_escape

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "case_studies" / "cross_benchmark"
PAPER_DIR = REPO_ROOT / "1_paper" / "paper_v1"
PAPER_TABLE_DIR = PAPER_DIR / "tables"
PAPER_FIG_DIR = PAPER_DIR / "figs"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build cross-benchmark audit package.")
    parser.add_argument(
        "--output-only",
        action="store_true",
        help="Write only 2_project/outputs artifacts; do not update manuscript table/figure files.",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not args.output_only:
        PAPER_TABLE_DIR.mkdir(parents=True, exist_ok=True)
        PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

    rows = build_summary_rows()
    table_df = pd.DataFrame(rows)
    metrics_df = build_metric_rows(table_df)

    summary_csv = OUTPUT_DIR / "cross_benchmark_audit_summary.csv"
    metrics_csv = OUTPUT_DIR / "cross_benchmark_metric_values.csv"
    table_tex_copy = OUTPUT_DIR / "table_cross_benchmark_audit.tex"
    table_tex = PAPER_TABLE_DIR / "table_cross_benchmark_audit.tex"
    fig_pdf = None if args.output_only else PAPER_FIG_DIR / "fig_cross_benchmark_dependency_audit.pdf"
    fig_svg = OUTPUT_DIR / "fig_cross_benchmark_dependency_audit.svg"
    fig_tex = PAPER_FIG_DIR / "fig_cross_benchmark_dependency_audit.tex"
    fig_tex_copy = OUTPUT_DIR / "fig_cross_benchmark_dependency_audit.tex"
    report_json = OUTPUT_DIR / "cross_benchmark_audit_report.json"

    table_df.to_csv(summary_csv, index=False)
    metrics_df.to_csv(metrics_csv, index=False)

    table_text = make_latex_table(table_df)
    table_tex_copy.write_text(table_text, encoding="utf-8")
    if not args.output_only:
        table_tex.write_text(table_text, encoding="utf-8")

    make_figure(metrics_df, fig_pdf, fig_svg)
    fig_text = make_figure_tex()
    fig_tex_copy.write_text(fig_text, encoding="utf-8")
    if not args.output_only:
        fig_tex.write_text(fig_text, encoding="utf-8")

    report = {
        "summary_csv": str(summary_csv),
        "metrics_csv": str(metrics_csv),
        "table_latex": str(table_tex_copy),
        "figure_pdf": str(fig_pdf) if fig_pdf else "",
        "figure_svg": str(fig_svg),
        "figure_tex": str(fig_tex_copy),
        "paper_assets_written": not args.output_only,
        "paper_table": str(table_tex) if not args.output_only else "",
        "paper_figure_pdf": str(fig_pdf) if fig_pdf and not args.output_only else "",
        "paper_figure_tex": str(fig_tex) if not args.output_only else "",
        "interpretation": [
            "DLKcat is a hidden-dependency case: the official split is reproducible, but train+validation/test dependencies are widespread and model scores drop after repair.",
            "UniKP is a split-protocol case: public scripts do not release deterministic fold IDs, and deterministic replays show high dependency under the reported random protocols.",
            "CatPred is a partial-repair case: the released split is exact-pair disjoint, but most held-out records remain homologous to the training exposure, motivating explicit OOD subsets.",
            "CataPro is a benchmark-repair positive-control case: released 0.4 sequence-similarity folds remove exact pair and exact sequence recurrence while showing that random splits inflate performance.",
        ],
        "rows": table_df.to_dict(orient="records"),
    }
    report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Cross-benchmark package complete.")
    print(f"Wrote {summary_csv}")
    print(f"Wrote {metrics_csv}")
    print(f"Wrote {table_tex_copy}")
    if fig_pdf:
        print(f"Wrote {fig_pdf}")
    print(f"Wrote {fig_tex_copy}")
    if not args.output_only:
        print(f"Wrote {table_tex}")
        print(f"Wrote {fig_tex}")


def build_summary_rows() -> list[dict[str, object]]:
    dlkcat = load_dlkcat_row()
    unikp = load_unikp_row()
    catpred = load_catpred_row()
    catapro = load_catapro_row()
    return [dlkcat, unikp, catpred, catapro]


def load_dlkcat_row() -> dict[str, object]:
    normalized_path = PROJECT_ROOT / "outputs" / "case_studies" / "dlkcat" / "normalized_input.csv"
    downstream_path = PROJECT_ROOT / "outputs" / "downstream" / "dlkcat" / "downstream_paper_table.csv"
    downstream = pd.read_csv(downstream_path)
    official = downstream[downstream["split"] == "official_random"].iloc[0]
    repaired = downstream[downstream["split"] == "multi_constraint_repaired"].iloc[0]

    df = pd.read_csv(normalized_path, low_memory=False)
    train = df[df["split"].isin(["train", "val"])]
    test = df[df["split"] == "test"]

    pair_rate = dependency_rate(test, train, ["enzyme_id", "substrate_id"])
    sequence_rate = dependency_rate(test, train, ["sequence_cluster"])
    campaign_rate = dependency_rate(test, train, ["campaign_id"])

    return {
        "case": "DLKcat",
        "audit_scope": "$k_{\\mathrm{cat}}$ released split",
        "records_or_tasks": "16,838 records",
        "split_evidence": "Reconstructed fixed 80/10/10 split; train+validation used as training exposure for downstream repair.",
        "exact_pair_rate": pair_rate,
        "exact_pair_text": percent(pair_rate),
        "sequence_rate": sequence_rate,
        "sequence_text": percent(sequence_rate),
        "broad_rate": float(official["affected_test_fraction"]),
        "broad_text": percent(float(official["affected_test_fraction"])),
        "protocol_status": "Reproducible split, high hidden dependency",
        "primary_outcome": (
            f"Multi-constraint repair removes detected dependencies and changes hashed Ridge $R^2$ "
            f"from {float(official['hashed_ridge_r2']):.3f} to {float(repaired['hashed_ridge_r2']):.3f}."
        ),
        "extra_metric": f"campaign affected={percent(campaign_rate)}",
    }


def load_unikp_row() -> dict[str, object]:
    path = PROJECT_ROOT / "outputs" / "case_studies" / "unikp" / "unikp_dependency_summary.csv"
    df = pd.read_csv(path)
    pair = parse_percent_series(df["same_enzyme_substrate_rate"])
    seq = parse_percent_series(df["same_sequence_rate"])
    broad = parse_percent_series(df["any_argus_dependency_rate"])
    records_total = int(df["records"].sum())
    return {
        "case": "UniKP",
        "audit_scope": "Five kinetic-parameter tasks",
        "records_or_tasks": f"{records_total:,} records / 5 tasks",
        "split_evidence": "No fixed fold IDs; deterministic replays of reported random holdout or shuffled CV protocols.",
        "exact_pair_rate": mean(pair),
        "exact_pair_text": range_text(pair),
        "sequence_rate": mean(seq),
        "sequence_text": range_text(seq),
        "broad_rate": mean(broad),
        "broad_text": range_text(broad),
        "protocol_status": "Non-deterministic released split protocol",
        "primary_outcome": "Random protocols induce substantial entity or sequence dependency across all five tasks.",
        "extra_metric": "released folds unavailable",
    }


def load_catpred_row() -> dict[str, object]:
    dep_path = PROJECT_ROOT / "outputs" / "case_studies" / "catpred" / "catpred_dependency_summary.csv"
    inv_path = PROJECT_ROOT / "outputs" / "case_studies" / "catpred" / "catpred_benchmark_inventory.csv"
    argus_path = PROJECT_ROOT / "outputs" / "case_studies" / "catpred" / "catpred_argus_case_summary.csv"
    dep = pd.read_csv(dep_path)
    inv = pd.read_csv(inv_path)
    argus = pd.read_csv(argus_path)

    pair = dep["exact_enzyme_substrate_pair_overlap_rate"].astype(float).tolist()
    seq99 = dep["same_sequence_99cluster_rate"].astype(float).tolist()
    broad = argus["contamination_proxy"].astype(float).tolist()
    records_total = int(inv["released_processed_records"].sum())
    ood99 = (1 - dep["same_sequence_99cluster_rate"].astype(float)).tolist()

    return {
        "case": "CatPred",
        "audit_scope": "$k_{\\mathrm{cat}}$, $K_{\\mathrm{m}}$, and $K_i$ official split",
        "records_or_tasks": f"{records_total:,} records / 3 tasks",
        "split_evidence": "Released train/validation/test files plus sequence-cluster OOD subsets.",
        "exact_pair_rate": mean(pair),
        "exact_pair_text": range_text(pair),
        "sequence_rate": mean(seq99),
        "sequence_text": range_text(seq99),
        "broad_rate": mean(broad),
        "broad_text": range_text(broad),
        "protocol_status": "Pair-disjoint split with residual homology",
        "primary_outcome": (
            "Exact enzyme-substrate overlap is removed, but only "
            f"{range_text(ood99)} of held-out records are 99\\% sequence-cluster OOD."
        ),
        "extra_metric": f"99\\% OOD={range_text(ood99)}",
    }


def load_catapro_row() -> dict[str, object]:
    dep_path = PROJECT_ROOT / "outputs" / "case_studies" / "catapro" / "catapro_dependency_summary.csv"
    inv_path = PROJECT_ROOT / "outputs" / "case_studies" / "catapro" / "catapro_benchmark_inventory.csv"
    bias_path = PROJECT_ROOT / "outputs" / "case_studies" / "catapro" / "catapro_bias_unbias_metrics.csv"
    dep = pd.read_csv(dep_path)
    inv = pd.read_csv(inv_path)
    bias = pd.read_csv(bias_path)

    pair = dep["cross_fold_exact_enzyme_substrate_pair_record_rate"].astype(float).tolist()
    sequence = dep["cross_fold_exact_sequence_record_rate"].astype(float).tolist()
    primary = dep["argus_primary_dependency_rate"].astype(float).tolist()
    substrate = dep["cross_fold_substrate_smiles_record_rate"].astype(float).tolist()
    records_total = int(inv["released_records"].sum())
    inflation = bias[bias["split_protocol"] == "random_minus_sequence_similarity"]["pcc"].astype(float).tolist()

    return {
        "case": "CataPro",
        "audit_scope": "$k_{\\mathrm{cat}}$, $K_{\\mathrm{m}}$, and $k_{\\mathrm{cat}}/K_{\\mathrm{m}}$ 0.4-similarity folds",
        "records_or_tasks": f"{records_total:,} records / 3 tasks",
        "split_evidence": "Released ten-fold files constructed after 0.4 protein-sequence-similarity clustering.",
        "exact_pair_rate": mean(pair),
        "exact_pair_text": range_text(pair),
        "sequence_rate": mean(sequence),
        "sequence_text": range_text(sequence),
        "broad_rate": mean(primary),
        "broad_text": range_text(primary),
        "protocol_status": "Sequence-disjoint positive control with minor UniProt recurrence",
        "primary_outcome": (
            "Exact pairs and exact sequences are cross-fold disjoint; random splitting inflates PCC by "
            f"{decimal_range_text(inflation)} relative to the 0.4-similarity protocol."
        ),
        "extra_metric": f"substrate reuse={range_text(substrate)}",
    }


def build_metric_rows(table_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in table_df.iterrows():
        rows.extend(
            [
                {
                    "case": row["case"],
                    "metric": "Exact pair",
                    "value": row["exact_pair_rate"],
                    "label": row["exact_pair_text"],
                },
                {
                    "case": row["case"],
                    "metric": "Sequence/homology",
                    "value": row["sequence_rate"],
                    "label": row["sequence_text"],
                },
                {
                    "case": row["case"],
                    "metric": "Primary audit signal",
                    "value": row["broad_rate"],
                    "label": row["broad_text"],
                },
            ]
        )
    return pd.DataFrame(rows)


def dependency_rate(test: pd.DataFrame, train: pd.DataFrame, columns: list[str]) -> float:
    train_keys = set(map(tuple, train[columns].fillna("").astype(str).values.tolist()))
    test_keys = list(map(tuple, test[columns].fillna("").astype(str).values.tolist()))
    return sum(key in train_keys for key in test_keys) / max(len(test_keys), 1)


def parse_percent_series(series: pd.Series) -> list[float]:
    return [parse_percent(item) for item in series.tolist()]


def parse_percent(value: object) -> float:
    text = str(value).strip().replace("%", "")
    return float(text) / 100.0


def percent(value: float) -> str:
    return f"{100 * value:.1f}\\%"


def range_text(values: list[float]) -> str:
    lo = min(values)
    hi = max(values)
    if abs(lo - hi) < 0.0005:
        return percent(mean(values))
    return f"{100 * lo:.1f}--{100 * hi:.1f}\\%"


def decimal_range_text(values: list[float]) -> str:
    lo = min(values)
    hi = max(values)
    if abs(lo - hi) < 0.0005:
        return f"{mean(values):.3f}"
    return f"{lo:.3f}--{hi:.3f}"


def latex_escape(text: object) -> str:
    out = str(text)
    replacements = {
        "&": "\\&",
        "_": "\\_",
        "%": "\\%",
    }
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return out


def make_latex_table(table_df: pd.DataFrame) -> str:
    lines = [
        "% Auto-generated by 2_project/scripts/build_cross_benchmark_package.py",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\caption{Cross-benchmark audit regimes across enzyme kinetic-prediction benchmarks. Rates denote held-out records linked to the training exposure under the specified released, replayed, or cross-fold protocol. For multi-task rows, ranges summarize task-level values. CataPro is included as a benchmark-repair positive control rather than as a leakage failure case.}",
        "\\label{tab:cross-benchmark-audit}",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}p{1.35cm}p{2.25cm}p{1.9cm}p{3.05cm}cccp{3.7cm}@{}}",
        "\\toprule",
        "Case & Scope & Records/tasks & Split evidence & Exact pair & Seq./homology & Primary signal & Audit outcome \\\\",
        "\\midrule",
    ]
    for _, row in table_df.iterrows():
        lines.append(
            " & ".join(
                [
                    latex_escape(row["case"]),
                    str(row["audit_scope"]),
                    latex_escape(row["records_or_tasks"]),
                    latex_escape(row["split_evidence"]),
                    str(row["exact_pair_text"]),
                    str(row["sequence_text"]),
                    str(row["broad_text"]),
                    str(row["primary_outcome"]),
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


def make_figure(metrics_df: pd.DataFrame, pdf_path: Path | None, svg_path: Path) -> None:
    cases = ["DLKcat", "UniKP", "CatPred", "CataPro"]
    metric_order = ["Exact pair", "Sequence/homology", "Primary audit signal"]
    colors = {
        "Exact pair": "#2f5597",
        "Sequence/homology": "#70ad47",
        "Primary audit signal": "#c55a11",
    }
    rows = {
        (row["case"], row["metric"]): {
            "value": float(row["value"]) * 100,
            "label": str(row["label"]).replace("\\%", "%"),
        }
        for _, row in metrics_df.iterrows()
    }

    width_px = 780
    height_px = 405
    left = 76
    right = 28
    top = 42
    bottom = 82
    plot_w = width_px - left - right
    plot_h = height_px - top - bottom
    y_max = 110.0
    bar_w = 22
    bar_gap = 6
    group_w = plot_w / len(cases)

    def y(value: float) -> float:
        return top + plot_h * (1 - min(value, y_max) / y_max)

    def group_start(index: int) -> float:
        total_bar_w = len(metric_order) * bar_w + (len(metric_order) - 1) * bar_gap
        return left + index * group_w + (group_w - total_bar_w) / 2

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" viewBox="0 0 {width_px} {height_px}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="76" y="25" font-family="Arial" font-size="16" font-weight="700">Four benchmark-integrity regimes</text>',
    ]
    for tick in [0, 25, 50, 75, 100]:
        yy = y(float(tick))
        svg.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{width_px - right}" y2="{yy:.1f}" stroke="#d9d9d9" stroke-width="0.8"/>')
        svg.append(f'<text x="{left - 10}" y="{yy + 4:.1f}" font-family="Arial" font-size="10" text-anchor="end">{tick}</text>')
    svg.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333"/>')
    svg.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{width_px - right}" y2="{top + plot_h}" stroke="#333"/>')

    for case_idx, case in enumerate(cases):
        x0 = group_start(case_idx)
        for metric_idx, metric in enumerate(metric_order):
            item = rows[(case, metric)]
            value = item["value"]
            label = item["label"]
            bx = x0 + metric_idx * (bar_w + bar_gap)
            by = y(value)
            bh = top + plot_h - by
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" fill="{colors[metric]}"/>')
            label_y = max(by - 5 - (metric_idx * 8 if value < 5 else 0), 36)
            svg.append(f'<text x="{bx + bar_w / 2:.1f}" y="{label_y:.1f}" font-family="Arial" font-size="8.5" text-anchor="middle">{xml_escape(label)}</text>')
        center = left + case_idx * group_w + group_w / 2
        svg.append(f'<text x="{center:.1f}" y="{height_px - 52}" font-family="Arial" font-size="12" text-anchor="middle">{case}</text>')

    legend_y = height_px - 29
    legend_x = 122
    for idx, metric in enumerate(metric_order):
        lx = legend_x + idx * 190
        svg.append(f'<rect x="{lx}" y="{legend_y - 11}" width="13" height="13" fill="{colors[metric]}"/>')
        svg.append(f'<text x="{lx + 19}" y="{legend_y}" font-family="Arial" font-size="11">{xml_escape(metric)}</text>')
    svg.append(f'<text x="19" y="{top + plot_h / 2:.1f}" transform="rotate(-90 19 {top + plot_h / 2:.1f})" font-family="Arial" font-size="12" text-anchor="middle">Held-out records with train-exposure dependency (%)</text>')
    svg.append("</svg>")
    svg_path.write_text("\n".join(svg), encoding="utf-8")

    if pdf_path is not None:
        make_pdf_figure(
            pdf_path=pdf_path,
            rows=rows,
            cases=cases,
            metric_order=metric_order,
            colors=colors,
            width_px=width_px,
            height_px=height_px,
            left=left,
            right=right,
            top=top,
            bottom=bottom,
            y_max=y_max,
            bar_w=bar_w,
            bar_gap=bar_gap,
        )


def make_pdf_figure(
    pdf_path: Path,
    rows: dict[tuple[str, str], dict[str, object]],
    cases: list[str],
    metric_order: list[str],
    colors: dict[str, str],
    width_px: int,
    height_px: int,
    left: int,
    right: int,
    top: int,
    bottom: int,
    y_max: float,
    bar_w: int,
    bar_gap: int,
) -> None:
    from reportlab.lib.colors import HexColor
    from reportlab.pdfgen import canvas

    plot_w = width_px - left - right
    plot_h = height_px - top - bottom
    group_w = plot_w / len(cases)

    def py(value: float) -> float:
        svg_y = top + plot_h * (1 - min(value, y_max) / y_max)
        return height_px - svg_y

    def group_start(index: int) -> float:
        total_bar_w = len(metric_order) * bar_w + (len(metric_order) - 1) * bar_gap
        return left + index * group_w + (group_w - total_bar_w) / 2

    pdf = canvas.Canvas(str(pdf_path), pagesize=(width_px, height_px))
    pdf.setFillColor(HexColor("#ffffff"))
    pdf.rect(0, 0, width_px, height_px, stroke=0, fill=1)
    pdf.setFillColor(HexColor("#000000"))
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(76, height_px - 25, "Four benchmark-integrity regimes")

    pdf.setFont("Helvetica", 10)
    for tick in [0, 25, 50, 75, 100]:
        yy = py(float(tick))
        pdf.setStrokeColor(HexColor("#d9d9d9"))
        pdf.line(left, yy, width_px - right, yy)
        pdf.setFillColor(HexColor("#000000"))
        pdf.drawRightString(left - 10, yy - 3, str(tick))

    pdf.setStrokeColor(HexColor("#333333"))
    pdf.line(left, height_px - top, left, bottom)
    pdf.line(left, bottom, width_px - right, bottom)

    for case_idx, case in enumerate(cases):
        x0 = group_start(case_idx)
        for metric_idx, metric in enumerate(metric_order):
            item = rows[(case, metric)]
            value = float(item["value"])
            label = str(item["label"])
            bx = x0 + metric_idx * (bar_w + bar_gap)
            by = py(value)
            bh = by - bottom
            pdf.setFillColor(HexColor(colors[metric]))
            pdf.rect(bx, bottom, bar_w, max(bh, 0), stroke=0, fill=1)
            pdf.setFillColor(HexColor("#000000"))
            pdf.setFont("Helvetica", 8)
            label_y = min(by + 6 + (metric_idx * 8 if value < 5 else 0), height_px - 39)
            pdf.drawCentredString(bx + bar_w / 2, label_y, label)
        center = left + case_idx * group_w + group_w / 2
        pdf.setFont("Helvetica", 12)
        pdf.drawCentredString(center, 30, case)

    legend_y = 14
    legend_x = 122
    pdf.setFont("Helvetica", 11)
    for idx, metric in enumerate(metric_order):
        lx = legend_x + idx * 190
        pdf.setFillColor(HexColor(colors[metric]))
        pdf.rect(lx, legend_y, 13, 13, stroke=0, fill=1)
        pdf.setFillColor(HexColor("#000000"))
        pdf.drawString(lx + 19, legend_y + 2, metric)

    pdf.save()


def make_figure_tex() -> str:
    return "\n".join(
        [
            "\\begin{figure*}[t]",
            "\\centering",
            "\\includegraphics[width=\\textwidth]{figs/fig_cross_benchmark_dependency_audit.pdf}",
            "\\caption{Cross-benchmark Argus audit profiles. Exact-pair bars measure canonical enzyme--substrate overlap. Sequence/homology bars measure exact sequence overlap for DLKcat and UniKP, 99\\% sequence-cluster overlap for CatPred, and exact-sequence cross-fold recurrence for CataPro. Primary-signal bars show the union of enabled Argus dependencies for DLKcat and UniKP, the standard Argus affected-test proxy for CatPred, and the residual enzyme-side signal for CataPro. Multi-task labels summarize task-level ranges.}",
            "\\label{fig:cross-benchmark-dependency-audit}",
            "\\end{figure*}",
            "",
        ]
    )


if __name__ == "__main__":
    main()
