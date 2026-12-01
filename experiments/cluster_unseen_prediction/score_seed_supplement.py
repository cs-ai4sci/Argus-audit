#!/usr/bin/env python3
"""Score and plot supplementary metrics from the three CatPred experiment-two fits."""

import argparse
import json
from pathlib import Path

import numpy as np

from score_seed_repeats import (
    BOOTSTRAP_SEED, DRAWS, SEEDS, percentile_interval, plot, read_repeats, write_csv,
)

METRICS = {
    "RMSE": r"RMSE of $\log_{10} k_{\mathrm{cat}}$",
    "R2": r"$R^2$",
    "p1mag_pct": r"$p_{\mathrm{1mag}}$ (%)",
}


def analyze_supplement(rows, masks, targets, predictions):
    groups, cluster = np.unique([row["sequence_40cluster"] for row in rows], return_inverse=True)
    draws = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=DRAWS,
    )
    summary, per_seed = [], []
    for group, mask in masks.items():
        group_ids = cluster[mask]
        centered = targets[mask] - targets[mask].mean()

        def totals(values):
            return draws @ np.bincount(group_ids, weights=values, minlength=len(groups))

        counts = totals(np.ones(len(centered)))
        counts[counts == 0] = np.nan
        variation = totals(centered ** 2) - totals(centered) ** 2 / counts
        variation[variation <= 0] = np.nan
        for model, fits in predictions.items():
            squared = (fits[:, mask] - targets[mask]) ** 2
            hits = np.abs(fits[:, mask] - targets[mask]) < 1
            sse = np.stack([totals(values) for values in squared])
            values = {
                "RMSE": np.sqrt(squared.mean(axis=1)),
                "R2": 1 - squared.sum(axis=1) / np.square(centered).sum(),
                "p1mag_pct": 100 * hits.mean(axis=1),
            }
            resampled = {
                "RMSE": np.sqrt(sse / counts),
                "R2": 1 - sse / variation,
                "p1mag_pct": 100 * np.stack([totals(hit) for hit in hits]) / counts,
            }
            for metric, per_fit in values.items():
                low, high = percentile_interval(resampled[metric].mean(axis=0))
                if low is None or high is None:
                    raise ValueError(f"Insufficient valid intervals for {model}, {group}, {metric}")
                key = {"model": model, "test_set": group, "n": int(mask.sum()), "metric": metric}
                summary.append({**key, "fits": len(SEEDS), "mean": float(per_fit.mean()),
                                "training_seed_SD": float(per_fit.std(ddof=1)),
                                "test_bootstrap_95_low": low, "test_bootstrap_95_high": high})
                per_seed.extend({**key, "training_seed": seed, "value": float(value)}
                                for seed, value in zip(SEEDS, per_fit, strict=True))
    return summary, per_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "original-catpred-args", "repeats", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    rows, masks, targets, predictions, sources = read_repeats(
        args.original, args.repeats, args.original_catpred_args,
    )
    summary, per_seed = analyze_supplement(rows, masks, targets, predictions)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "per_seed_metrics.csv", per_seed)
    manifest = {
        "training_seeds": SEEDS, "test_records": len(rows), "inputs": sources,
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": DRAWS,
        "bootstrap_unit": "published 40% test sequence cluster",
        "bootstrap_scope": "test sampling conditional on three fitted models",
        "aggregation": "calculate each metric per fit, then average the three fit-level values",
        "p1mag_pct": "100 times the fraction with absolute log10 kcat error strictly below 1",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for metric, label in METRICS.items():
        plot(
            [{**row, f"mean_{metric}": row["mean"]} for row in summary if row["metric"] == metric],
            [{**row, metric: row["value"]} for row in per_seed if row["metric"] == metric],
            args.output, metric=metric, ylabel=label, stem=f"catpred_seed_repeats_{metric.lower()}",
        )


if __name__ == "__main__":
    main()
