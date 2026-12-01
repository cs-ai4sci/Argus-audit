#!/usr/bin/env python3
"""Build paper-ready condition-controlled construction experiment artifacts.

This package supports the fourth Argus contribution: agents can assist in
constructing EnzyArena-style condition-controlled benchmark subsets from
released or recovered kinetic-parameter evidence tables.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape as xml_escape

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
PAPER_DIR = REPO_ROOT / "1_paper" / "paper_v1"
PAPER_TABLE_DIR = PAPER_DIR / "tables"
PAPER_FIG_DIR = PAPER_DIR / "figs"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "construction" / "condition_controlled_experiment"
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "outputs" / "matplotlib_cache"))
sys.path.insert(0, str(PROJECT_ROOT))

from argus_experiments.benchmark_construction import (  # noqa: E402
    ConstructionConfig,
    run_condition_controlled_construction,
)


@dataclass(frozen=True)
class ConstructionCase:
    case_id: str
    label: str
    input_table: Path
    benchmark_name: str
    min_subset_records: int = 6
    min_unique_variants: int = 3


DEFAULT_CASES = [
    ConstructionCase(
        case_id="dlkcat_kcat",
        label="DLKcat $k_{\\mathrm{cat}}$",
        benchmark_name="DLKcat_condition_controlled",
        input_table=PROJECT_ROOT / "data" / "processed" / "dlkcat" / "dlkcat_argus.csv",
    ),
    ConstructionCase(
        case_id="unikp_km",
        label="UniKP $K_{\\mathrm{m}}$",
        benchmark_name="UniKP_Km_condition_controlled",
        input_table=PROJECT_ROOT / "data" / "processed" / "unikp" / "unikp_km_canonical.csv",
    ),
    ConstructionCase(
        case_id="catpred_kcat",
        label="CatPred $k_{\\mathrm{cat}}$",
        benchmark_name="CatPred_kcat_condition_controlled",
        input_table=PROJECT_ROOT
        / "outputs"
        / "case_studies"
        / "catpred"
        / "canonical"
        / "catpred_kcat_canonical_trainval_test.csv",
    ),
    ConstructionCase(
        case_id="catpred_km",
        label="CatPred $K_{\\mathrm{m}}$",
        benchmark_name="CatPred_Km_condition_controlled",
        input_table=PROJECT_ROOT
        / "outputs"
        / "case_studies"
        / "catpred"
        / "canonical"
        / "catpred_km_canonical_trainval_test.csv",
    ),
    ConstructionCase(
        case_id="mpek_km_adaptation",
        label="MPEK $K_{\\mathrm{m}}$",
        benchmark_name="MPEK_Km_condition_controlled",
        input_table=PROJECT_ROOT / "outputs" / "adaptation" / "mpek" / "argus_standard_evidence_table.csv",
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build condition-controlled construction experiment package.")
    parser.add_argument(
        "--output-only",
        action="store_true",
        help="Write only 2_project/outputs artifacts; do not update manuscript table/figure files.",
    )
    parser.add_argument(
        "--skip-run",
        action="store_true",
        help="Reuse existing per-case construction outputs and only rebuild summary artifacts.",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    case_root = OUTPUT_DIR / "cases"
    case_root.mkdir(parents=True, exist_ok=True)
    if not args.output_only:
        PAPER_TABLE_DIR.mkdir(parents=True, exist_ok=True)
        PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

    reports = []
    for case in DEFAULT_CASES:
        if not case.input_table.exists():
            raise FileNotFoundError(f"Missing construction input for {case.case_id}: {case.input_table}")
        case_output = case_root / case.case_id
        if args.skip_run:
            report_path = case_output / "construction_run_report.json"
            if not report_path.exists():
                raise FileNotFoundError(f"Missing previous construction report: {report_path}")
            report = json.loads(report_path.read_text(encoding="utf-8"))
        else:
            report = run_condition_controlled_construction(
                ConstructionConfig(
                    benchmark_name=case.benchmark_name,
                    input_table=str(case.input_table),
                    output_dir=str(case_output),
                    min_subset_records=case.min_subset_records,
                    min_unique_variants=case.min_unique_variants,
                )
            )
        reports.append((case, report))

    summary_df = pd.DataFrame([summarize_case(case, report) for case, report in reports])
    summary_csv = OUTPUT_DIR / "condition_controlled_construction_summary.csv"
    table_tex_copy = OUTPUT_DIR / "table_condition_controlled_construction.tex"
    table_tex = PAPER_TABLE_DIR / "table_condition_controlled_construction.tex"
    fig_svg = OUTPUT_DIR / "fig_condition_controlled_construction.svg"
    fig_pdf = None if args.output_only else PAPER_FIG_DIR / "fig_condition_controlled_construction.pdf"
    fig_tex_copy = OUTPUT_DIR / "fig_condition_controlled_construction.tex"
    fig_tex = PAPER_FIG_DIR / "fig_condition_controlled_construction.tex"
    report_json = OUTPUT_DIR / "condition_controlled_construction_report.json"

    summary_df.to_csv(summary_csv, index=False)
    table_text = make_latex_table(summary_df)
    table_tex_copy.write_text(table_text, encoding="utf-8")
    if not args.output_only:
        table_tex.write_text(table_text, encoding="utf-8")

    make_figure(summary_df, svg_path=fig_svg, pdf_path=fig_pdf)
    fig_text = make_figure_tex()
    fig_tex_copy.write_text(fig_text, encoding="utf-8")
    if not args.output_only:
        fig_tex.write_text(fig_text, encoding="utf-8")

    package = {
        "summary_csv": str(summary_csv),
        "table_latex": str(table_tex_copy),
        "figure_svg": str(fig_svg),
        "figure_pdf": str(fig_pdf) if fig_pdf else "",
        "figure_tex": str(fig_tex_copy),
        "paper_assets_written": not args.output_only,
        "paper_table": str(table_tex) if not args.output_only else "",
        "paper_figure_pdf": str(fig_pdf) if fig_pdf and not args.output_only else "",
        "paper_figure_tex": str(fig_tex) if not args.output_only else "",
        "case_reports": {case.case_id: report for case, report in reports},
        "interpretation": [
            "The construction agents recover condition-controlled candidate subsets from heterogeneous released and held-out evidence tables.",
            "Retained subsets are not claimed as a new EnzyArena-equivalent resource; they are paper-facing evidence that Argus can operationalize benchmark-construction checks.",
            "MPEK is included as a held-out adaptation-to-construction case: schema evidence is recovered first, then candidate condition-controlled subsets are built from the recovered evidence table.",
        ],
    }
    report_json.write_text(json.dumps(package, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Condition-controlled construction experiment package complete.")
    print(f"Wrote {summary_csv}")
    print(f"Wrote {table_tex_copy}")
    print(f"Wrote {fig_svg}")
    if fig_pdf:
        print(f"Wrote {fig_pdf}")
    if not args.output_only:
        print(f"Wrote {table_tex}")
        print(f"Wrote {fig_tex}")


def summarize_case(case: ConstructionCase, report: dict[str, object]) -> dict[str, object]:
    artifacts = report["artifacts"]
    metrics = report["metrics"]
    subset_cards = pd.read_csv(artifacts["subset_cards"])
    schema_mapping = json.loads(Path(artifacts["schema_mapping"]).read_text(encoding="utf-8"))
    retained = subset_cards[subset_cards["retained"] == True].copy()  # noqa: E712

    retained_sizes = retained["n_records"].astype(int).tolist()
    retained_variants = retained["n_unique_variants"].astype(int).tolist()
    top_subset = retained.iloc[0] if not retained.empty else {}
    rejection_reasons = summarize_rejection_reasons(subset_cards)
    group_fields = str(metrics.get("grouping_fields", ""))
    condition_fields = [field for field in group_fields.split(";") if field]

    return {
        "case_id": case.case_id,
        "benchmark": case.label,
        "input_records": int(metrics.get("input_records", 0)),
        "candidate_subsets": int(metrics.get("candidate_subsets", 0)),
        "retained_subsets": int(metrics.get("retained_subsets", 0)),
        "retained_records": int(metrics.get("retained_records", 0)),
        "record_retention_rate": float(metrics.get("record_retention_rate", 0.0)),
        "mapped_fields": len(schema_mapping.get("mapped_fields", [])),
        "condition_fields": len(condition_fields),
        "grouping_fields": group_fields,
        "median_subset_records": float(median(retained_sizes)) if retained_sizes else 0,
        "max_subset_records": int(max(retained_sizes)) if retained_sizes else 0,
        "median_unique_variants": float(median(retained_variants)) if retained_variants else 0,
        "max_unique_variants": int(max(retained_variants)) if retained_variants else 0,
        "largest_subset_id": str(top_subset.get("subset_id", "")) if len(retained) else "",
        "rejection_reasons": rejection_reasons,
        "case_output_dir": str(Path(report["output_dir"])),
    }


def summarize_rejection_reasons(subset_cards: pd.DataFrame) -> str:
    counts: dict[str, int] = {}
    for reasons in subset_cards.get("rejection_reasons", pd.Series(dtype=str)).fillna("").astype(str):
        for reason in reasons.split(";"):
            reason = reason.strip()
            if reason:
                counts[reason] = counts.get(reason, 0) + 1
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return "; ".join(f"{key}:{value}" for key, value in ordered[:3])


def make_latex_table(summary_df: pd.DataFrame) -> str:
    lines = [
        "% Auto-generated by 2_project/scripts/build_construction_experiment_package.py",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\caption{Condition-controlled benchmark construction with Argus agents. Each row starts from a released or recovered enzyme kinetic-parameter evidence table. Argus maps source fields, groups records by matched label, enzyme/reaction, substrate, organism, assay, and campaign context, and retains candidate subsets with at least six records and three unique variants. Retained subsets are construction candidates, not claims of a fully curated EnzyArena-equivalent dataset.}",
        "\\label{tab:condition-controlled-construction}",
        "\\setlength{\\tabcolsep}{3.2pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}p{2.25cm}rrrrrrcc@{}}",
        "\\toprule",
        "Input evidence table & Records & Mapped fields & Condition fields & Candidate subsets & Retained subsets & Retained records & Records/subset & Variants/subset \\\\",
        "\\midrule",
    ]
    for _, row in summary_df.iterrows():
        lines.append(
            " & ".join(
                [
                    str(row["benchmark"]),
                    f"{int(row['input_records']):,}",
                    f"{int(row['mapped_fields'])}",
                    f"{int(row['condition_fields'])}",
                    f"{int(row['candidate_subsets']):,}",
                    f"{int(row['retained_subsets']):,}",
                    f"{int(row['retained_records']):,} ({100 * float(row['record_retention_rate']):.1f}\\%)",
                    f"{float(row['median_subset_records']):g}/{int(row['max_subset_records'])}",
                    f"{float(row['median_unique_variants']):g}/{int(row['max_unique_variants'])}",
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


def make_figure(summary_df: pd.DataFrame, svg_path: Path, pdf_path: Path | None) -> None:
    labels = [latex_to_plain(item) for item in summary_df["benchmark"].tolist()]
    retained_subsets = summary_df["retained_subsets"].astype(float).tolist()
    retention_rates = (summary_df["record_retention_rate"].astype(float) * 100).tolist()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2))
    fig.suptitle("Argus constructs condition-controlled candidate subsets", fontsize=13, fontweight="bold")

    panels = [
        (axes[0], retained_subsets, "A. Retained subsets", "Subsets", "#2f5597", lambda value: f"{int(value):,}"),
        (axes[1], retention_rates, "B. Retained records", "Input records retained (%)", "#70ad47", lambda value: f"{value:.1f}%"),
    ]
    for ax, values, title, ylabel, color, formatter in panels:
        positions = list(range(len(labels)))
        bars = ax.bar(positions, values, color=color, width=0.62)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
        ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
        ax.set_axisbelow(True)
        upper = max(values) * 1.18 if values else 1
        if "records retained" in ylabel.lower():
            upper = max(100, upper)
        ax.set_ylim(0, upper)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + upper * 0.018,
                formatter(value),
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.tight_layout(rect=[0, 0.02, 1, 0.92])
    fig.savefig(svg_path, format="svg")
    if pdf_path is not None:
        fig.savefig(pdf_path)
    plt.close(fig)


def draw_panel_svg(
    svg: list[str],
    x0: float,
    y0: float,
    panel_w: float,
    plot_h: float,
    labels: list[str],
    values: list[float],
    axis_max: float,
    title: str,
    color: str,
    value_formatter,
    y_func,
) -> None:
    svg.append(f'<text x="{x0}" y="{y0 - 18}" font-family="Arial" font-size="13" font-weight="700">{xml_escape(title)}</text>')
    for tick in tick_values(axis_max):
        yy = y_func(tick, axis_max)
        svg.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + panel_w}" y2="{yy:.1f}" stroke="#d9d9d9" stroke-width="0.8"/>')
        svg.append(f'<text x="{x0 - 8}" y="{yy + 4:.1f}" font-family="Arial" font-size="9" text-anchor="end">{value_formatter(tick)}</text>')
    svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_h}" stroke="#333"/>')
    svg.append(f'<line x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + panel_w}" y2="{y0 + plot_h}" stroke="#333"/>')
    group_w = panel_w / len(labels)
    bar_w = min(38, group_w * 0.48)
    for idx, (label, value) in enumerate(zip(labels, values)):
        center = x0 + idx * group_w + group_w / 2
        bx = center - bar_w / 2
        by = y_func(value, axis_max)
        bh = y0 + plot_h - by
        svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(bh, 0):.1f}" fill="{color}"/>')
        svg.append(f'<text x="{center:.1f}" y="{max(by - 5, 42):.1f}" font-family="Arial" font-size="8.5" text-anchor="middle">{xml_escape(value_formatter(value))}</text>')
        svg.append(
            f'<text x="{center:.1f}" y="{y0 + plot_h + 18}" transform="rotate(28 {center:.1f} {y0 + plot_h + 18})" '
            f'font-family="Arial" font-size="9" text-anchor="start">{xml_escape(label)}</text>'
        )


def make_pdf_figure(
    summary_df: pd.DataFrame,
    labels: list[str],
    retained_subsets: list[float],
    retention_rates: list[float],
    pdf_path: Path,
    width: int,
    height: int,
    left: int,
    right: int,
    top: int,
    bottom: int,
    gap: int,
    y_subset_max: float,
) -> None:
    from reportlab.lib.colors import HexColor
    from reportlab.pdfgen import canvas

    panel_w = (width - left - right - gap) / 2
    plot_h = height - top - bottom
    pdf = canvas.Canvas(str(pdf_path), pagesize=(width, height))
    pdf.setFillColor(HexColor("#ffffff"))
    pdf.rect(0, 0, width, height, stroke=0, fill=1)
    pdf.setFillColor(HexColor("#000000"))
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(78, height - 28, "Argus constructs condition-controlled candidate subsets")

    draw_panel_pdf(
        pdf,
        x0=left,
        y0=bottom,
        panel_w=panel_w,
        plot_h=plot_h,
        labels=labels,
        values=retained_subsets,
        axis_max=y_subset_max,
        title="A. Retained subsets",
        color="#2f5597",
        value_formatter=lambda value: f"{int(value):,}",
    )
    draw_panel_pdf(
        pdf,
        x0=left + panel_w + gap,
        y0=bottom,
        panel_w=panel_w,
        plot_h=plot_h,
        labels=labels,
        values=retention_rates,
        axis_max=100.0,
        title="B. Retained records",
        color="#70ad47",
        value_formatter=lambda value: f"{value:.1f}%",
    )
    pdf.save()


def draw_panel_pdf(
    pdf,
    x0: float,
    y0: float,
    panel_w: float,
    plot_h: float,
    labels: list[str],
    values: list[float],
    axis_max: float,
    title: str,
    color: str,
    value_formatter,
) -> None:
    from reportlab.lib.colors import HexColor

    pdf.setFillColor(HexColor("#000000"))
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(x0, y0 + plot_h + 18, title)
    pdf.setFont("Helvetica", 9)
    for tick in tick_values(axis_max):
        yy = y0 + plot_h * min(tick, axis_max) / axis_max
        pdf.setStrokeColor(HexColor("#d9d9d9"))
        pdf.line(x0, yy, x0 + panel_w, yy)
        pdf.setFillColor(HexColor("#000000"))
        pdf.drawRightString(x0 - 8, yy - 3, value_formatter(tick))
    pdf.setStrokeColor(HexColor("#333333"))
    pdf.line(x0, y0, x0, y0 + plot_h)
    pdf.line(x0, y0, x0 + panel_w, y0)

    group_w = panel_w / len(labels)
    bar_w = min(38, group_w * 0.48)
    for idx, (label, value) in enumerate(zip(labels, values)):
        center = x0 + idx * group_w + group_w / 2
        bx = center - bar_w / 2
        bh = plot_h * min(value, axis_max) / axis_max
        pdf.setFillColor(HexColor(color))
        pdf.rect(bx, y0, bar_w, bh, stroke=0, fill=1)
        pdf.setFillColor(HexColor("#000000"))
        pdf.setFont("Helvetica", 8.5)
        pdf.drawCentredString(center, y0 + bh + 5, value_formatter(value))
        pdf.saveState()
        pdf.translate(center, y0 - 15)
        pdf.rotate(28)
        pdf.setFont("Helvetica", 8.5)
        pdf.drawString(0, 0, label)
        pdf.restoreState()


def tick_values(axis_max: float) -> list[float]:
    if axis_max <= 100:
        return [0, 25, 50, 75, 100]
    return [0, axis_max * 0.25, axis_max * 0.5, axis_max * 0.75, axis_max]


def nice_axis_max(value: float) -> float:
    if value <= 0:
        return 1.0
    magnitude = 10 ** math.floor(math.log10(value))
    scaled = value / magnitude
    if scaled <= 2:
        nice = 2
    elif scaled <= 5:
        nice = 5
    else:
        nice = 10
    return nice * magnitude


def make_figure_tex() -> str:
    return "\n".join(
        [
            "\\begin{figure*}[t]",
            "\\centering",
            "\\includegraphics[width=\\textwidth]{figs/fig_condition_controlled_construction.pdf}",
            "\\caption{Condition-controlled benchmark construction by Argus. The construction agents map released or recovered kinetic-parameter evidence tables into canonical fields, group records by matched scientific context, and retain candidate subsets satisfying minimum size and variant-diversity requirements. Panel A reports retained subsets; Panel B reports retained records as a fraction of the input evidence table.}",
            "\\label{fig:condition-controlled-construction}",
            "\\end{figure*}",
            "",
        ]
    )


def latex_escape(text: object) -> str:
    out = str(text)
    for src, dst in {"&": "\\&", "_": "\\_", "%": "\\%"}.items():
        out = out.replace(src, dst)
    return out


def latex_to_plain(text: object) -> str:
    out = str(text)
    replacements = {
        "$": "",
        "\\mathrm": "",
        "\\": "",
        "{": "",
        "}": "",
        "_": "",
    }
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return " ".join(out.split())


if __name__ == "__main__":
    main()
