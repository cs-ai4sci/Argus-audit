#!/usr/bin/env python3
"""Score matched model predictions on the locked CatPred kcat test set."""

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np


EXPERIMENT_ONE = Path(__file__).resolve().parents[1] / "catpred_single"
SCORED = EXPERIMENT_ONE / "run_01" / "scored"
AUDIT = EXPERIMENT_ONE / "dependency_audit_01"
THRESHOLDS = (99, 80, 60, 40)
SIZES = {"held_out": 2315, "ood_99": 343, "ood_80": 286, "ood_60": 213, "ood_40": 133}
BASELINE_MODELS = {
    "TrainMean": "mean_baseline",
    "GroupMean": "hierarchical_group_mean",
    "HashedRidge": "hashed_ridge",
}
MODEL_COLORS = {
    "CatPred": "#18638A", "UniKP": "#AC4828", "CataPro": "#597632",
    "DLKcat": "#7C518B", "MPEK": "#137B74", "TrainMean": "#596773",
    "GroupMean": "#875A94", "HashedRidge": "#137B74",
}
MODEL_MARKERS = {
    "CatPred": "o", "UniKP": "s", "CataPro": "^", "DLKcat": "D", "MPEK": "P",
    "TrainMean": "o", "GroupMean": "s", "HashedRidge": "^",
}


def prediction_paths(args):
    paths = {name: path for name, path in (
        ("CatPred", args.catpred_predictions),
        ("UniKP", args.unikp_predictions),
        ("CataPro", args.catapro_predictions),
        ("DLKcat", args.dlkcat_predictions),
        ("MPEK", args.mpek_predictions),
    ) if path is not None}
    if args.baseline_dir:
        paths.update({name: args.baseline_dir / f"{stem}.csv" for name, stem in BASELINE_MODELS.items()})
    return paths


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def indexed(path, id_column):
    rows = read_csv(path)
    by_id = {row[id_column]: row for row in rows}
    if not rows or "" in by_id or len(by_id) != len(rows):
        raise ValueError(f"{path} has missing or duplicate record IDs")
    return by_id


def require_ids(expected, observed, name):
    if expected.keys() != observed.keys():
        missing = sorted(expected.keys() - observed.keys())
        unexpected = sorted(observed.keys() - expected.keys())
        raise ValueError(
            f"{name} record IDs differ: {len(missing)} missing {missing[:5]}, "
            f"{len(unexpected)} unexpected {unexpected[:5]}"
        )


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_membership(data_dir):
    train_path = data_dir / "kcat-random_trainval.csv"
    test_path = data_dir / "kcat-random_test.csv"
    input_hashes = {name: sha256(path) for name, path in (("train", train_path), ("test", test_path))}
    frozen = json.loads((SCORED / "inputs.json").read_text())
    for name, digest in input_hashes.items():
        if digest != frozen[f"{name}_sha256"]:
            raise ValueError(f"Published {name} CSV differs from the experiment-one snapshot")

    train = indexed(train_path, "Unnamed: 0")
    test = indexed(test_path, "Unnamed: 0")
    if train.keys() & test.keys() or len(train) != frozen["training_records"]:
        raise ValueError("Training and test ID boundaries differ from the frozen design")
    for excluded in frozen["excluded_test"]:
        row = test.pop(excluded["record_id"])
        if row["reactant_smiles"] != excluded["reactant_smiles"]:
            raise ValueError("Frozen CatPred exclusion does not match the published test record")
    cluster_columns = {threshold: f"sequence_{threshold}cluster" for threshold in THRESHOLDS}
    train_clusters = {
        threshold: {row[column] for row in train.values()}
        for threshold, column in cluster_columns.items()
    }
    for row in test.values():
        for threshold, column in cluster_columns.items():
            row[f"ood_{threshold}"] = str(row[column] not in train_clusters[threshold])
    return test, input_hashes, frozen["excluded_test"]


def load_predictions(args):
    test, raw_hashes, exclusions = load_membership(args.data_dir)
    models = {name: indexed(path, "record_id") for name, path in prediction_paths(args).items()}
    catpred = models["CatPred"]
    evidence = indexed(AUDIT / "per_test_evidence.csv", "test_id")
    membership = indexed(AUDIT / "query_memberships.csv", "test_id")
    for name, rows in {**models, "Argus evidence": evidence, "Argus membership": membership}.items():
        require_ids(test, rows, name)

    result = []
    for record_id, published in test.items():
        cat = catpred[record_id]
        audit = evidence[record_id]
        query = membership[record_id]
        label = float(published["log10kcat_max"])
        if label != float(cat["actual_log10_kcat"]) or any(
            published[field] != cat[field] for field in ("sequence", "reactant_smiles")
        ):
            raise ValueError(f"CatPred input or label mismatch at record {record_id}")
        if audit["query"] != query["query"]:
            raise ValueError(f"Argus sequence query mismatch at record {record_id}")
        row = {
            "record_id": record_id,
            "actual_log10_kcat": label,
            "sequence_40cluster": published["sequence_40cluster"],
            "reactant_set_seen": cat["reactant_set_seen"],
            "L3": audit["L3"],
            "L3_train_witness": audit["L3_train_witness"],
            "L3_identity_pct": audit["L3_identity_pct"],
        }
        for threshold in THRESHOLDS:
            field = f"ood_{threshold}"
            if any(source[field] != published[field] for source in (cat, audit, query)):
                raise ValueError(f"Published {field} membership differs at record {record_id}")
            row[field] = published[field]
        if (row["reactant_set_seen"] == "True") != bool(audit["L2_reactant_set_witness"]):
            raise ValueError(f"Reactant-set evidence differs at record {record_id}")
        for name, predictions in models.items():
            model_row = predictions[record_id]
            if "actual_log10_kcat" in model_row and float(model_row["actual_log10_kcat"]) != label:
                raise ValueError(f"{name} label mismatch at record {record_id}")
            prediction = float(model_row["predicted_log10_kcat"])
            row[f"{name}_prediction"] = prediction
            row[f"{name}_absolute_error"] = abs(label - prediction)
        if not np.isfinite([label, *(row[f"{name}_prediction"] for name in models)]).all():
            raise ValueError(f"Nonfinite label or prediction at record {record_id}")
        result.append(row)
    return result, list(models), raw_hashes, exclusions


def collect_masks(rows):
    masks = {"held_out": np.ones(len(rows), dtype=bool)}
    for name, expected in SIZES.items():
        if name != "held_out":
            masks[name] = np.array([row[name] == "True" for row in rows])
        if masks[name].sum() != expected:
            raise ValueError(f"{name} membership count differs from the frozen design")
    status = np.array([row["L3"] for row in rows])
    l3_masks = {
        "confirmed": masks["ood_40"] & (status == "confirmed"),
        "not_detected": masks["ood_40"] & (status == "not_detected"),
    }
    if [mask.sum() for mask in l3_masks.values()] != [36, 97]:
        raise ValueError("OOD40 Argus L3 strata differ from the experiment-one evidence")
    return masks, l3_masks


def percentile_interval(values):
    valid = values[np.isfinite(values)]
    if len(valid) < 0.95 * len(values):
        return [None, None]
    return np.quantile(valid, [0.025, 0.975]).tolist()


def summarize(rows, models, masks, l3_masks, repetitions):
    labels = np.array([row["actual_log10_kcat"] for row in rows])
    errors = {name: np.array([row[f"{name}_absolute_error"] for row in rows]) for name in models}
    l3 = np.array([row["L3"] == "confirmed" for row in rows])
    reactant = np.array([row["reactant_set_seen"] == "True" for row in rows])
    cluster_labels, clusters = np.unique([row["sequence_40cluster"] for row in rows], return_inverse=True)
    group_count = len(cluster_labels)
    weights = np.random.default_rng(20261110).multinomial(
        group_count, np.full(group_count, 1 / group_count), size=repetitions
    ).astype(float)
    summaries, sampled_mae = {}, {}
    for name, mask in {**masks, **l3_masks}.items():
        group_sizes = np.bincount(clusters[mask], minlength=group_count)
        sampled_sizes = weights @ group_sizes
        variation = np.square(labels[mask] - labels[mask].mean()).sum()
        summary = {
            "group": name,
            "n": int(mask.sum()),
            "sequence_clusters_40": int(np.count_nonzero(group_sizes)),
            "L3_confirmed_n": int(l3[mask].sum()),
            "reactant_set_seen_n": int(reactant[mask].sum()),
            "reactant_set_seen_pct": 100 * float(reactant[mask].mean()),
        }
        sampled_mae[name] = {}
        for model, error in errors.items():
            group_error = np.bincount(clusters[mask], weights=error[mask], minlength=group_count)
            replicate_mae = np.divide(
                weights @ group_error, sampled_sizes,
                out=np.full(repetitions, np.nan), where=sampled_sizes > 0,
            )
            sampled_mae[name][model] = replicate_mae
            summary[f"{model}_MAE"] = float(error[mask].mean())
            summary[f"{model}_R2"] = 1 - float(np.square(error[mask]).sum() / variation) if variation else None
            summary[f"{model}_MAE_low"], summary[f"{model}_MAE_high"] = percentile_interval(replicate_mae)
        for first, second in combinations(models, 2):
            delta = f"{second}_minus_{first}_MAE"
            summary[delta] = summary[f"{second}_MAE"] - summary[f"{first}_MAE"]
            summary[f"{delta}_low"], summary[f"{delta}_high"] = percentile_interval(
                sampled_mae[name][second] - sampled_mae[name][first]
            )
        summaries[name] = summary

    contrasts = []
    for model in models:
        for comparison, left, right in (
            ("OOD40_minus_OOD99", "ood_40", "ood_99"),
            ("OOD40_L3_confirmed_minus_not_detected", "confirmed", "not_detected"),
        ):
            difference = summaries[left][f"{model}_MAE"] - summaries[right][f"{model}_MAE"]
            low, high = percentile_interval(sampled_mae[left][model] - sampled_mae[right][model])
            contrasts.append({"comparison": comparison, "model": model, "MAE_difference": difference,
                              "MAE_difference_low": low, "MAE_difference_high": high})
    return summaries, contrasts


def strict_case_rows(rows, models):
    test = {row["record_id"]: row for row in rows}
    cases = read_csv(AUDIT / "pilot40_direct_identity_gt40.csv")
    if len({case["test_id"] for case in cases}) != 2:
        raise ValueError("Expected two distinct OOD40 test records with a verified >40% witness")
    for case in cases:
        row = test[case["test_id"]]
        if (row["ood_40"] != "True" or row["L3"] != "confirmed"
                or float(case["identity_pct"]) <= 40
                or min(float(case["test_coverage_pct"]), float(case["train_coverage_pct"])) < 80
                or case["test_40cluster"] != row["sequence_40cluster"]
                or case["test_40cluster"] == case["train_40cluster"]):
            raise ValueError(f"Strict case evidence differs at record {case['test_id']}")
        case["actual_log10_kcat"] = row["actual_log10_kcat"]
        for model in models:
            for field in ("prediction", "absolute_error"):
                case[f"{model}_{field}"] = row[f"{model}_{field}"]
    return cases


def plot(output, summaries, models, stem="catpred_threshold_performance", *,
         include_strata=True, one_row=False, uncertainty=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True})
    separate = len(models) >= 3 or not include_strata
    compact = not include_strata and len(models) == 5
    if uncertainty is not None and not one_row:
        raise ValueError("Contrast annotations require the one-row layout")
    if one_row:
        if not compact:
            raise ValueError("One-row layout requires five models and no L3 panel")
        figure, curves = plt.subplots(1, 5, figsize=(12.4, 3.35 if uncertainty else 2.7), sharey=True)
        strata = None
    elif compact:
        figure = plt.figure(figsize=(7.6, 4.25))
        grid = figure.add_gridspec(2, 6)
        slots = ((0, 0), (0, 2), (0, 4), (1, 1), (1, 3))
        curves = []
        for index, (row, start) in enumerate(slots):
            axis = figure.add_subplot(grid[row, start:start + 2], sharey=curves[0] if curves else None)
            axis.tick_params(labelleft=index in (0, 3))
            curves.append(axis)
        strata = None
    elif not include_strata:
        height = (len(models) + 1) // 2
        figure = plt.figure(figsize=(8.5, 3 * height + 0.2))
        grid = figure.add_gridspec(height, 4)
        curves = []
        for index in range(len(models)):
            row, side = divmod(index, 2)
            start = 1 if index == len(models) - 1 and side == 0 else 2 * side
            axis = figure.add_subplot(grid[row, start:start + 2], sharey=curves[0] if curves else None)
            axis.tick_params(labelleft=side == 0)
            curves.append(axis)
        strata = None
    elif separate:
        height = 2 if len(models) == 3 else 3
        figure, axes = plt.subplots(height, 2, figsize=(8.5, 3 * height + 0.2), sharey=True)
        panels = axes.ravel()
        curves, strata = panels[:len(models)], panels[len(models)]
        for unused in panels[len(models) + 1:]:
            unused.set_visible(False)
    else:
        figure, (curve, strata) = plt.subplots(1, 2, figsize=(8.5, 3.5), sharey=True, width_ratios=[2.2, 1])
        curves = [curve] * len(models)
    labels_by_model = {"TrainMean": "Training mean", "GroupMean": "Hierarchical mean",
                       "HashedRidge": "Hashed Ridge", "MPEK": "MPEK (adapted)"}
    legend_labels = {**labels_by_model, "TrainMean": "Train mean", "GroupMean": "Group mean", "MPEK": "MPEK"}
    for index, (model, curve) in enumerate(zip(models, curves, strict=True)):
        style = {"color": MODEL_COLORS[model], "marker": MODEL_MARKERS[model], "markersize": 5,
                 "linewidth": 1.4, "capsize": 3}
        offset = index - (len(models) - 1) / 2
        curve_offset = 0 if separate else 0.08 * offset
        means = np.array([summaries[name][f"{model}_MAE"] for name in SIZES])
        low = np.array([summaries[name][f"{model}_MAE_low"] for name in SIZES], dtype=float)
        high = np.array([summaries[name][f"{model}_MAE_high"] for name in SIZES], dtype=float)
        intervals = np.array([np.maximum(0, means - low), np.maximum(0, high - means)])
        curve.errorbar([curve_offset], means[:1], yerr=intervals[:, :1], linestyle="none", **style)
        curve.errorbar(np.arange(1, 5) + curve_offset, means[1:], yerr=intervals[:, 1:], label=model, **style)
        if strata is None:
            continue
        groups = [summaries[name] for name in ("confirmed", "not_detected")]
        positions = np.arange(2) + (0.14 if len(models) > 3 else 0.18) * offset
        means = np.array([group[f"{model}_MAE"] for group in groups])
        low = np.array([group[f"{model}_MAE_low"] for group in groups], dtype=float)
        high = np.array([group[f"{model}_MAE_high"] for group in groups], dtype=float)
        intervals = np.array([np.maximum(0, means - low), np.maximum(0, high - means)])
        strata.errorbar(positions, means, yerr=intervals, linestyle="none", label=legend_labels.get(model, model), **style)
    labels = ["Held out", *(f"{n}%" for n in THRESHOLDS)]
    curve_axes = curves if separate else curves[:1]
    tick_labels = labels if compact else [f"{label}\n{summaries[group]['n']:,} | {summaries[group]['L3_confirmed_n']:,}"
                                          for label, group in zip(labels, SIZES, strict=True)]
    for curve in curve_axes:
        curve.set_xticks(range(5), tick_labels, fontsize=8 if separate else 9)
        curve.axvline(0.5, color="#C8D0D7", linewidth=0.8, linestyle="--")
        if not compact:
            curve.set_xlabel("Published sequence cluster cutoff\nTest records | records with confirmed L3")
    ylabel = r"MAE of $\log_{10} k_{\mathrm{cat}}$"
    if not compact:
        curves[0].set_ylabel(ylabel)
    if separate:
        for index, (curve, model) in enumerate(zip(curves, models, strict=True)):
            if index % 2 == 0 and not compact:
                curve.set_ylabel(ylabel)
            curve.set_title(f"{chr(97 + index)}   {labels_by_model.get(model, model)}", loc="left",
                            fontweight="bold", color=MODEL_COLORS[model] if compact else "black")
        if strata is not None:
            strata.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), frameon=False, ncols=3)
    else:
        curves[0].set_title("a   Published test sets", loc="left", fontweight="bold")
        curves[0].legend(loc="best", frameon=False, ncols=len(models))
    if strata is not None:
        strata.set_xticks([0, 1], ["Confirmed\n(n = 36)", "Not detected\n(n = 97)"])
        strata.set_xlim(-0.45, 1.45)
        strata.set_xlabel("Argus L3 status")
        strata_letter = chr(97 + len(models)) if separate else "b"
        strata.set_title(f"{strata_letter}   40% test subset", loc="left", fontweight="bold")
        if separate and len(models) % 2 == 0:
            strata.set_ylabel(ylabel)
        if not separate:
            strata.set_ylim(bottom=0)
    for axis in figure.axes:
        axis.grid(axis="y", color="#E3E7EA", linewidth=0.7)
    if one_row:
        figure.subplots_adjust(left=0.064, right=0.989, bottom=0.44 if uncertainty else 0.35, top=0.866, wspace=0.23)
        curves[0].set_yticks([0.75, 1.0, 1.25, 1.5])
        figure.supylabel(ylabel, x=0.016, y=0.65 if uncertainty else 0.605, fontsize=9)
        figure.text(0.526, 0.184 if uncertainty else 0.194, "Published sequence cluster cutoff",
                    ha="center", fontweight="semibold")
        sample_sizes = "   ·   ".join(f"{label} {summaries[group]['n']:,}"
                                       for label, group in zip(labels, SIZES, strict=True))
        figure.text(0.526, 0.126, sample_sizes, ha="center", fontsize=8, color="#495762")
        if uncertainty is None:
            figure.text(0.526, 0.060, "Error bars are 95% intervals from resampling test sequence clusters.",
                        ha="center", fontsize=8, color="#495762")
        else:
            figure.text(0.526, 0.32, r"$\Delta$MAE (40% − 99%)  [paired 95% interval]", ha="center",
                        fontsize=8, color="#495762")
            for model, curve in zip(models, curves, strict=True):
                value, low, high = uncertainty["contrasts"][model]
                position = curve.get_position()
                text = f"{value:+.3f}  [{low:+.3f}, {high:+.3f}]".replace("-", "−")
                figure.text((position.x0 + position.x1) / 2, 0.262, text, ha="center", fontsize=8,
                            color=MODEL_COLORS[model], fontweight="semibold")
            repetitions = uncertainty["repetitions"]
            seed = uncertainty["bootstrap_seed"]
            training_seed = uncertainty["training_seed"]
            figure.text(0.526, 0.066,
                        f"95% intervals: {repetitions:,} test-sequence-cluster bootstrap draws (seed {seed}). "
                        f"One fit per model (seed {training_seed}).",
                        ha="center", fontsize=8, color="#495762")
    elif compact:
        figure.subplots_adjust(left=0.104, right=0.983, bottom=0.245, top=0.914, hspace=0.63, wspace=0.68)
        figure.supylabel(ylabel, x=0.031, y=0.58, fontsize=9)
        figure.text(0.55, 0.128, "Published sequence cluster cutoff", ha="center", fontweight="semibold")
        sample_sizes = "   ·   ".join(f"{label} {summaries[group]['n']:,}"
                                       for label, group in zip(labels, SIZES, strict=True))
        figure.text(0.55, 0.086, sample_sizes, ha="center", fontsize=8, color="#495762")
        figure.text(0.55, 0.045, "Error bars are 95% intervals from resampling test sequence clusters.",
                    ha="center", fontsize=8, color="#495762")
    elif len(models) > 3:
        figure.text(0.5, 0.018, "Error bars are 95% intervals from resampling test sequence clusters.",
                    ha="center", fontsize=8, color="#596773")
        figure.tight_layout(rect=(0, 0.04, 1, 1))
    else:
        figure.tight_layout()
    for extension in ("pdf", "png"):
        figure.savefig(output / f"{stem}.{extension}", dpi=300)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing the published kcat CSVs")
    parser.add_argument("--catpred-predictions", type=Path, default=SCORED / "per_test.csv")
    parser.add_argument("--unikp-predictions", type=Path, help="CSV with record_id and predicted_log10_kcat")
    parser.add_argument("--catapro-predictions", type=Path, help="CSV with record_id and predicted_log10_kcat")
    parser.add_argument("--dlkcat-predictions", type=Path, help="CSV with record_id and predicted_log10_kcat")
    parser.add_argument("--mpek-predictions", type=Path, help="CSV with record_id and predicted_log10_kcat")
    parser.add_argument("--baseline-dir", type=Path, help="Directory with the three Argus baseline prediction CSVs")
    parser.add_argument("--without-l3-panel", action="store_true", help="Omit the L3 panel from the main figure")
    parser.add_argument("--one-row", action="store_true", help="Draw the five-model main figure in one row")
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap_reps < 100:
        parser.error("--bootstrap-reps must be at least 100")
    rows, models, raw_hashes, exclusions = load_predictions(args)
    masks, l3_masks = collect_masks(rows)
    summaries, contrasts = summarize(rows, models, masks, l3_masks, args.bootstrap_reps)
    cases = strict_case_rows(rows, models)
    manifest = {
        "models": models,
        "status": "complete" if len(models) > 1 else "CatPred only",
        "input_sha256": {
            **raw_hashes,
            **{f"{name}_predictions": sha256(path) for name, path in prediction_paths(args).items()},
            **{name: sha256(AUDIT / f"{name}.csv")
               for name in ("per_test_evidence", "query_memberships", "pilot40_direct_identity_gt40")},
        },
        "excluded_test": exclusions,
        "metric_target": "log10kcat_max",
        "bootstrap": {
            "repetitions": args.bootstrap_reps,
            "seed": 20261110,
            "resampling_unit": "published test sequence_40cluster",
            "method": "sample held-out clusters with replacement, reuse weights for all models and subsets",
            "scope": "conditional test-sample uncertainty for fixed fitted models, percentile 95% intervals",
        },
        "L3_definition": "verified nonidentical local alignment, identity >=30%, both coverages >=80%",
    }
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "metrics.csv", [summaries[name] for name in masks])
    write_csv(args.output / "contrasts.csv", contrasts)
    write_csv(args.output / "ood40_l3.csv", [summaries[name] for name in l3_masks])
    write_csv(args.output / "ood40_strict_cases.csv", cases)
    write_csv(args.output / "per_test.csv", rows)
    plot(args.output, summaries, [name for name in models if name not in BASELINE_MODELS],
         include_strata=not (args.without_l3_panel or args.one_row), one_row=args.one_row)
    if args.baseline_dir:
        plot(args.output, summaries, list(BASELINE_MODELS), stem="catpred_classical_baselines")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
