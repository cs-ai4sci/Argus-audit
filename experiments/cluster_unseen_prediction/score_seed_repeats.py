#!/usr/bin/env python3
"""Score train-seed repeats on the same frozen CatPred test records."""

import argparse
import json
from pathlib import Path

import numpy as np

from plot_four_metrics import MODELS
from score import (
    MODEL_COLORS, MODEL_MARKERS, SIZES, THRESHOLDS, collect_masks, indexed,
    percentile_interval, read_csv, require_ids, sha256, write_csv,
)

SEEDS = (0, 1, 2)
BOOTSTRAP_SEED = 20261110
DRAWS = 2000


def read_repeats(original, repeats, original_catpred):
    source = original / "per_test.csv"
    reference = indexed(source, "record_id")
    rows = list(reference.values())
    masks, _ = collect_masks(rows)
    y = np.array([float(row["actual_log10_kcat"]) for row in rows])
    models = {model: np.empty((len(SEEDS), len(rows)), dtype=float) for model in MODELS}
    sources = {"seed_0": sha256(source)}
    catpred_original_args = json.loads(original_catpred.read_text())
    for model in MODELS:
        models[model][0] = [float(row[f"{model}_prediction"]) for row in rows]
    for i, seed in enumerate(SEEDS[1:], start=1):
        for model in MODELS:
            key = model.lower()
            root = repeats / f"seed_{seed}"
            if model == "CatPred":
                path = root / "catpred_scored/per_test.csv"
                manifest_path = root / "catpred/args.json"
                manifest = json.loads(manifest_path.read_text())
                changed = {"seed", "pytorch_seed", "save_dir", "command_line", "device", "reproducibility"}
                if manifest["seed"] != seed or manifest["pytorch_seed"] != seed or any(
                    manifest.get(name) != value for name, value in catpred_original_args.items()
                    if name not in changed
                ):
                    raise ValueError(f"Unexpected CatPred arguments for seed {seed}")
            else:
                path = root / key / f"{key}_predictions.csv"
                manifest_path = path.with_name("training_manifest.json")
                manifest = json.loads(manifest_path.read_text())
                actual_seed = (manifest["regressor_parameters"]["random_state"] if model == "UniKP"
                               else manifest.get("initialization_seed", manifest.get("seed")))
                if actual_seed != seed or manifest["fits"] != 1 or manifest["train_records"] != 20835:
                    raise ValueError(f"Unexpected training metadata for {model}, seed {seed}")
                expected_hash = manifest.get("prediction_sha256", manifest.get("predictions_sha256"))
                if sha256(path) != expected_hash:
                    raise ValueError(f"Prediction hash differs for {model}, seed {seed}")
            predicted = indexed(path, "record_id")
            require_ids(reference, predicted, f"{model} seed {seed}")
            if model == "CatPred" and any(
                float(predicted[row["record_id"]]["actual_log10_kcat"]) != label
                or any(predicted[row["record_id"]][f"ood_{level}"] != row[f"ood_{level}"] for level in THRESHOLDS)
                for row, label in zip(rows, y, strict=True)
            ):
                raise ValueError(f"CatPred labels or test subsets differ for seed {seed}")
            models[model][i] = [float(predicted[row["record_id"]]["predicted_log10_kcat"]) for row in rows]
            sources[f"{model}_seed_{seed}"] = {
                "predictions_sha256": sha256(path), "training_manifest_sha256": sha256(manifest_path)
            }
    if not np.isfinite(y).all() or not all(np.isfinite(values).all() for values in models.values()):
        raise ValueError("Nonfinite labels or predictions")
    return rows, masks, y, models, sources


def analyze(rows, masks, y, predictions):
    groups, cluster = np.unique([row["sequence_40cluster"] for row in rows], return_inverse=True)
    n_groups = len(groups)
    draws = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
        n_groups, np.full(n_groups, 1 / n_groups), size=DRAWS
    )
    summary, per_seed, contrasts = [], [], []
    for model, values in predictions.items():
        absolute_error = np.abs(values - y[None, :])
        means_by_set, boot_by_set = {}, {}
        for group, mask in masks.items():
            errors = absolute_error[:, mask]
            per_fit = errors.mean(axis=1)
            means_by_set[group] = per_fit
            n_sampled = draws @ np.bincount(cluster[mask], minlength=n_groups)
            e_sampled = draws @ np.bincount(cluster[mask], weights=errors.mean(axis=0), minlength=n_groups)
            samples = np.divide(e_sampled, n_sampled, out=np.full(DRAWS, np.nan), where=n_sampled > 0)
            boot_by_set[group] = samples
            low, high = percentile_interval(samples)
            summary.append({"model": model, "test_set": group, "n": int(mask.sum()), "fits": len(SEEDS),
                            "mean_MAE": float(per_fit.mean()), "training_seed_SD": float(per_fit.std(ddof=1)),
                            "test_bootstrap_95_low": low, "test_bootstrap_95_high": high})
            for seed, mae in zip(SEEDS, per_fit, strict=True):
                per_seed.append({"model": model, "test_set": group, "n": int(mask.sum()),
                                 "training_seed": seed, "MAE": float(mae)})
        delta = means_by_set["ood_40"] - means_by_set["ood_99"]
        low, high = percentile_interval(boot_by_set["ood_40"] - boot_by_set["ood_99"])
        contrasts.append({"model": model, **{f"seed_{seed}_delta": float(value)
                                            for seed, value in zip(SEEDS, delta, strict=True)},
                          "mean_delta": float(delta.mean()), "training_seed_SD": float(delta.std(ddof=1)),
                          "test_bootstrap_95_low": low, "test_bootstrap_95_high": high})
    return summary, per_seed, contrasts


def plot(summary, per_seed, output, *, metric="MAE", ylabel=r"MAE of $\log_{10} k_{\mathrm{cat}}$",
         stem="catpred_experiment_02_training_seed_repeats"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    font_dir = Path("/System/Library/Fonts/Supplemental")
    for name in ("Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf", "Arial Bold Italic.ttf"):
        path = font_dir / name
        if path.is_file():
            font_manager.fontManager.addfont(path)
    font_manager.findfont(font_manager.FontProperties(family="Arial"), fallback_to_default=False)
    plt.rcParams.update({"font.family": "Arial", "font.size": 9, "pdf.fonttype": 42,
                         "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                         "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "mathtext.fallback": None,
                         "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True})
    figure, axes = plt.subplots(1, len(MODELS), figsize=(12.4, 3.15), sharey=True)
    by_set = {(row["model"], row["test_set"]): row for row in summary}
    by_seed = {(row["model"], row["test_set"], row["training_seed"]): row[metric] for row in per_seed}
    markers = ("o", "s", "D")
    x = np.arange(len(SIZES))
    labels = ("Held out", *(f"{level}%" for level in THRESHOLDS))
    for i, (axis, model) in enumerate(zip(axes, MODELS, strict=True)):
        points = [by_set[model, group] for group in SIZES]
        estimates = np.array([row[f"mean_{metric}"] for row in points])
        lower = np.array([row["test_bootstrap_95_low"] for row in points])
        upper = np.array([row["test_bootstrap_95_high"] for row in points])
        color = MODEL_COLORS[model]
        axis.plot(x[1:], estimates[1:], color=color, linewidth=1.55, zorder=2)
        axis.vlines(x, lower, upper, color=color, linewidth=0.85, zorder=2)
        axis.hlines(lower, x - 0.045, x + 0.045, color=color, linewidth=0.85)
        axis.hlines(upper, x - 0.045, x + 0.045, color=color, linewidth=0.85)
        axis.scatter(x, estimates, color=color, marker=MODEL_MARKERS[model], s=15, linewidths=0.6, zorder=3)
        for seed, marker, offset in zip(SEEDS, markers, (-0.30, 0.15, 0.30), strict=True):
            axis.scatter(x + offset, [by_seed[model, group, seed] for group in SIZES],
                         s=8.5, marker=marker, facecolors="white", edgecolors="#667684",
                         linewidths=0.65, zorder=4)
        name = "MPEK (adapted)" if model == "MPEK" else model
        axis.set_title(f"({chr(97 + i)})   {name}", loc="center", color="black", fontweight="bold")
        axis.set_xticks(x, labels, fontsize=8)
        axis.set_xlim(-0.41, x[-1] + 0.41)
        axis.axvline(0.5, color="#C8D0D7", linewidth=0.8, linestyle="--")
        axis.grid(axis="y", color="#E3E7EA", linewidth=0.7)
    if metric == "p1mag_pct":
        axes[0].yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    if metric == "R2":
        for axis in axes:
            axis.axhline(0, color="#A9B5BF", linewidth=0.65, zorder=0)
    figure.subplots_adjust(left=0.064, right=0.989, bottom=0.41, top=0.86, wspace=0.23)
    figure.supylabel(ylabel, x=0.016, y=0.64, fontsize=9)
    legend = [Line2D([0], [0], marker="o", color="#334956", markersize=3.8, label="Mean across fits")]
    legend.extend(Line2D([0], [0], marker=marker, linestyle="none", markerfacecolor="white",
                         markeredgecolor="#667684", markersize=3, label=f"Seed {seed}")
                  for seed, marker in zip(SEEDS, markers, strict=True))
    figure.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.526, 0.229), ncols=4, frameon=False)
    figure.text(0.526, 0.173, "Published sequence cluster cutoff", ha="center", fontweight="semibold")
    counts = "   ·   ".join(f"{label} {n:,}" for label, n in zip(labels, SIZES.values(), strict=True))
    figure.text(0.526, 0.112, counts, ha="center", fontsize=8, color="#495762")
    figure.text(0.526, 0.053, "Bars show 95% test-cluster bootstrap intervals for the mean across the three fixed fits.",
                ha="center", fontsize=8, color="#495762")
    for extension in ("pdf", "png"):
        figure.savefig(output / f"{stem}.{extension}", dpi=280)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "original-catpred-args", "repeats", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    rows, masks, y, models, sources = read_repeats(args.original, args.repeats, args.original_catpred_args)
    summary, per_seed, contrasts = analyze(rows, masks, y, models)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, records in (("summary.csv", summary), ("per_seed_mae.csv", per_seed), ("contrasts.csv", contrasts)):
        write_csv(args.output / name, records)
    manifest = {"train_records": 20835, "held_out_records": len(rows), "training_seeds": SEEDS,
                "seed_uncertainty": "sample SD across independent training runs on a fixed split",
                "test_uncertainty": "paired test-cluster bootstrap CI conditional on three fitted models",
                "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": DRAWS, "inputs": sources}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    plot(summary, per_seed, args.output)


if __name__ == "__main__":
    main()
