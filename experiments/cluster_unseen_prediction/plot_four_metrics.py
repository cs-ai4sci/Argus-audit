#!/usr/bin/env python3
"""Plot four metrics from the locked experiment-two predictions."""

import argparse
from pathlib import Path

import numpy as np

from score import (
    MODEL_COLORS, MODEL_MARKERS, THRESHOLDS, collect_masks, percentile_interval,
    read_csv, write_csv,
)

MODELS = ("CatPred", "UniKP", "CataPro", "DLKcat", "MPEK")
METRICS = ("MAE", "RMSE", "R2", "p1mag_pct")


def score_metrics(rows, masks, repetitions):
    labels = np.array([float(row["actual_log10_kcat"]) for row in rows])
    errors = {model: np.abs(np.array([float(row[f"{model}_prediction"]) for row in rows]) - labels)
              for model in MODELS}
    if not np.isfinite(labels).all() or not all(np.isfinite(values).all() for values in errors.values()):
        raise ValueError("Nonfinite labels or predictions")
    groups, cluster = np.unique([row["sequence_40cluster"] for row in rows], return_inverse=True)
    weights = np.random.default_rng(20261110).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=repetitions,
    ).astype(float)
    results = []
    for name, mask in masks.items():
        def totals(values):
            return weights @ np.bincount(cluster[mask], weights=values, minlength=len(groups))

        y = labels[mask]
        centered = y - y.mean()
        counts = totals(np.ones(len(y)))
        bootstrap_center_sum = totals(centered)
        bootstrap_variation = totals(centered ** 2) - bootstrap_center_sum ** 2 / counts
        for model, error in errors.items():
            e = error[mask]
            squared = e ** 2
            hit = e < 1
            sse = totals(squared)
            values = (e.mean(), np.sqrt(squared.mean()), 1 - squared.sum() / np.square(centered).sum(),
                      100 * hit.mean())
            bootstrap_r2 = np.divide(sse, bootstrap_variation, out=np.full(repetitions, np.nan),
                                     where=bootstrap_variation > 0)
            samples = (totals(e) / counts, np.sqrt(sse / counts), 1 - bootstrap_r2, 100 * totals(hit) / counts)
            for metric, value, distribution in zip(METRICS, values, samples, strict=True):
                low, high = percentile_interval(distribution)
                if low is None or high is None:
                    raise ValueError(f"Insufficient valid intervals for {model}, {name}, {metric}")
                results.append({"model": model, "test_set": name, "n": len(y), "metric": metric,
                                "value": float(value), "ci95_low": low, "ci95_high": high})
    return results


def plot_metrics(path, results, masks, *, metrics=METRICS, stem="catpred_five_models_four_metrics"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True})
    figure, axes = plt.subplots(len(MODELS), len(metrics), figsize=(2.7 * len(metrics) + 0.6, 8.8),
                                sharex=True, sharey="col", squeeze=False)
    index = {(row["model"], row["metric"], row["test_set"]): row for row in results}
    titles = dict(zip(METRICS, ("MAE", "RMSE", r"$R^2$", r"$p_{\mathrm{1mag}}$"), strict=True))
    labels = ["Held out", *(f"{value}%" for value in THRESHOLDS)]
    x = np.arange(len(labels))
    for i, model in enumerate(MODELS):
        for j, metric in enumerate(metrics):
            ax = axes[i, j]
            points = [index[model, metric, group] for group in masks]
            style = {"color": MODEL_COLORS[model], "marker": MODEL_MARKERS[model],
                     "markersize": 4, "linewidth": 1.4}
            values = [point["value"] for point in points]
            ax.plot(x[:1], values[:1], linestyle="none", **style)
            ax.plot(x[1:], values[1:], **style)
            ax.vlines(x, [point["ci95_low"] for point in points], [point["ci95_high"] for point in points],
                      colors=MODEL_COLORS[model], linewidth=0.9)
            for end in ("ci95_low", "ci95_high"):
                ax.hlines([point[end] for point in points], x - 0.055, x + 0.055,
                          colors=MODEL_COLORS[model], linewidth=0.9)
            ax.axvline(0.5, color="#A9B5BF", linestyle="--", linewidth=0.8)
            ax.grid(axis="y", color="#E3E7EA", linewidth=0.7)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            if metric == "p1mag_pct":
                ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            if metric == "R2":
                ax.axhline(0, color="#A9B5BF", linewidth=0.65, zorder=0)
            ax.set_xlim(-0.24, len(labels) - 0.76)
            ax.set_xticks(x, labels, fontsize=8)
            ax.tick_params(axis="x", length=0 if i < len(MODELS) - 1 else 3)
            if i == 0:
                ax.set_title(titles[metric], fontweight="bold", pad=8)
        label = "MPEK\n(adapted)" if model == "MPEK" else model
        axes[i, 0].text(-0.28, 0.5, label, transform=axes[i, 0].transAxes, ha="right", va="center",
                        color=MODEL_COLORS[model], fontweight="bold", clip_on=False)
    figure.subplots_adjust(left=0.15, right=0.975, top=0.93, bottom=0.14, wspace=0.28, hspace=0.29)
    figure.text(0.56, 0.087, "Published sequence cluster cutoff", ha="center", fontweight="bold")
    counts = "   ·   ".join(f"{label} {int(mask.sum()):,}" for label, mask in zip(labels, masks.values(), strict=True))
    figure.text(0.56, 0.064, counts, ha="center", fontsize=8, color="#495762")
    figure.text(0.56, 0.034,
                r"Metrics use $\log_{10} k_{\mathrm{cat}}$. Bars show test-sequence-cluster bootstrap 95% intervals.",
                ha="center", fontsize=8, color="#495762")
    for ext in ("pdf", "png"):
        figure.savefig(path / f"{stem}.{ext}", dpi=250)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = read_csv(args.predictions)
    if len({row["record_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate prediction IDs")
    masks, _ = collect_masks(rows)
    results = score_metrics(rows, masks, repetitions=2000)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "metrics.csv", results)
    plot_metrics(args.output, results, masks)


if __name__ == "__main__":
    main()
