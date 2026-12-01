"""Strict, three-way protocols using existing Argus grouping and verification.

No model training is performed by prepare(). Labels enter only descriptive
diagnostics and the declared Matched Random design, never grouped assignment.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import sys
import traceback

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance, t

from argus.core.policy_verification import verify_policy
from argus.models.policy import AuditPolicy
from argus_experiments.repair import _component_groups

SIDES = ("train", "val", "test")
RULES = {
    "exact_sequence": ("normalized_sequence", "protein_sequence", "Remove whitespace and uppercase; exact full protein sequence equality"),
    "exact_substrate": ("canonical_smiles", "none", "RDKit canonical isomeric SMILES equality; no tautomer or salt merging"),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def environment():
    versions = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "rdkit", "torch", "transformers", "pydantic"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version, "executable": sys.executable, "platform": platform.platform(), "packages": versions}


def load_dataset(path, target="log10_label_value"):
    from rdkit import Chem
    df = pd.read_csv(path, keep_default_na=False, low_memory=False).reset_index(drop=True)
    required = ["record_id", "original_index", "sequence", "substrate_smiles", "label_value", "label_unit", target, "split"]
    missing = set(required) - set(df)
    if missing:
        raise ValueError(f"Missing data columns: {sorted(missing)}")
    if df.empty or df.record_id.eq("").any() or df.record_id.duplicated().any():
        raise ValueError("record_id must be nonempty and unique")
    for col in ("label_value", target):
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not np.isfinite(df[col]).all():
            raise ValueError(f"Nonfinite labels in {col}; records cannot be silently removed")
    if (df.label_value <= 0).any() or not df.label_unit.eq("s^(-1)").all():
        raise ValueError("Expected positive kcat in s^(-1)")
    if not np.allclose(np.log10(df.label_value), df[target], atol=5.1e-9, rtol=0):
        raise ValueError("Inconsistent log10 labels")
    if not df.split.isin(SIDES).all():
        raise ValueError("Invalid reconstructed split labels")
    df["normalized_sequence"] = df.sequence.map(lambda s: "".join(s.split()).upper())
    failures, canonical = [], []
    for row in df.itertuples():
        mol = Chem.MolFromSmiles(row.substrate_smiles)
        if not row.normalized_sequence or mol is None or mol.GetNumAtoms() == 0:
            failures.append({"record_id": row.record_id, "reason": "empty sequence or invalid/empty molecular structure"})
            canonical.append("")
        else:
            canonical.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
    if failures:
        raise ValueError(f"Failed records (no silent exclusion): {json.dumps(failures)}")
    df["canonical_smiles"] = canonical
    return df


def check_assignment(df, assignment):
    if not assignment.index.equals(df.index) or assignment.isna().any():
        raise ValueError("Assignment must align exactly to dataset indices")
    if not assignment.isin((*SIDES, "unassigned")).all():
        raise ValueError("Unsupported assignment label")
    ids = [set(df.loc[assignment.eq(side), "record_id"]) for side in SIDES]
    if any(a & b for a, b in combinations(ids, 2)):
        raise ValueError("Cross-split record ID overlap")
    if any(not x for x in ids):
        raise ValueError("Empty train/validation/test partition: protocol infeasible")


def random_split(df, seed, fractions=(0.8, 0.1, 0.1)):
    order = np.random.RandomState(seed).permutation(len(df))
    ntrain = int(len(df) * fractions[0])
    nval = int((len(df) - ntrain) / 2) if fractions == (0.8, 0.1, 0.1) else int(len(df) * fractions[1])
    out = pd.Series("test", index=df.index, dtype=object)
    out.iloc[order[:ntrain]] = "train"
    out.iloc[order[ntrain:ntrain + nval]] = "val"
    return out


def grouped_split(df, rules, seed, fractions):
    if not rules or len(set(rules)) != len(rules) or set(rules) - set(RULES):
        raise ValueError(f"Unsupported/duplicate/empty audit rules: {rules}")
    fields = tuple(RULES[r][0] for r in rules)
    if any(c not in df or df[c].eq("").any() for c in fields):
        raise ValueError("Missing evidence for enabled constraint")
    # Explicit validated fields prevent legacy _informative_fields silently dropping rules.
    groups = _component_groups(df, fields)
    rng = np.random.default_rng(seed)
    ordered = list(groups.values())
    rng.shuffle(ordered)
    ordered.sort(key=len, reverse=True)
    target = np.asarray(fractions) * len(df)
    count = np.zeros(3, dtype=int)
    assignment = pd.Series("unassigned", index=df.index, dtype=object)
    for members in ordered:
        # Largest component goes to train; then minimize squared absolute size error.
        costs = []
        for side in range(3):
            proposed = count.copy()
            proposed[side] += len(members)
            costs.append(float(np.sum((proposed - target) ** 2)))
        side = int(np.argmin(costs))
        count[side] += len(members)
        assignment.loc[members] = SIDES[side]
    return assignment, {"component_count": len(groups), "largest_component": max(map(len, groups.values())),
                        "target_counts": target.tolist(), "actual_counts": count.tolist(),
                        "target_infeasible_largest_component": bool(max(map(len, groups.values())) > max(target)),
                        "assignment_method": "Argus connected components + descending-size three-way least-square allocation; no labels"}


def matched_random(df, reference, seed, target, bin_width):
    if not math.isfinite(bin_width) or bin_width <= 0:
        raise ValueError("Matched label bin width must be positive")
    out = pd.Series("unassigned", index=df.index, dtype=object)
    retained = reference.isin(SIDES)
    bins = np.floor(df[target] / bin_width).astype(int)
    rng = np.random.default_rng(seed)
    for label_bin in sorted(bins[retained].unique()):
        indices = df.index[retained & bins.eq(label_bin)].to_numpy().copy()
        rng.shuffle(indices)
        start = 0
        for side in SIDES:
            size = int((retained & bins.eq(label_bin) & reference.eq(side)).sum())
            out.loc[indices[start:start + size]] = side
            start += size
    return out


def overlap(df, assignment, cols):
    if any(c not in df for c in cols):
        return None
    result = {}
    valid = df[list(cols)].ne("").all(axis=1)
    for a, b in combinations(SIDES, 2):
        left = df.loc[assignment.eq(a) & valid].groupby(list(cols)).size()
        right = df.loc[assignment.eq(b) & valid].groupby(list(cols)).size()
        keys = left.index.intersection(right.index)
        result[f"{a}--{b}"] = {"shared_keys": len(keys),
            "record_pairs": int((left.loc[keys] * right.loc[keys]).sum()),
            "known_left": int((assignment.eq(a) & valid).sum()), "known_right": int((assignment.eq(b) & valid).sum())}
    return result


def summary(values):
    x = np.asarray(values, dtype=float)
    if not len(x):
        return None
    return {"n": len(x), "mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()),
            "q25": float(np.quantile(x, .25)), "median": float(np.median(x)), "q75": float(np.quantile(x, .75)), "max": float(x.max())}


def diagnostics(df, assignment, target, fractions):
    check_assignment(df, assignment)
    counts = {side: int(assignment.eq(side).sum()) for side in (*SIDES, "unassigned")}
    labels = {s: summary(df.loc[assignment.eq(s), target]) for s in SIDES}
    distributions = {}
    for s in SIDES:
        part = df.loc[assignment.eq(s)]
        distributions[s] = {"label": labels[s], "sequence_length": summary(part.normalized_sequence.str.len()),
            "ec_class": part.ec_number.astype(str).str.split(".").str[0].value_counts().to_dict() if "ec_number" in part else None,
            "substrates": part.canonical_smiles.value_counts().to_dict()}
    na = {
        "sequence_cluster_overlap": "NA: available sequence_cluster is an exact hash, no validated homology clustering",
        "campaign_overlap": "NA: only PMID+EC or source+EC+organism proxies, no verified experimental campaigns",
        "substrate_structural_similarity": "NA: not computed in this bounded validation run; exact substrate overlap is separate",
        "test_to_train_maximum_sequence_similarity": "NA: no exhaustive alignments or validated search completed",
        "test_to_train_maximum_substrate_similarity": "NA: fingerprint search not executed in this bounded validation run",
    }
    return {"total_records": len(df), "counts": counts, "retention_rate": 1 - counts["unassigned"] / len(df),
            "test_coverage": counts["test"] / len(df), "test_coverage_definition": "test / original full dataset",
            "actual_fractions": {s: counts[s] / len(df) for s in SIDES}, "target_fractions": list(fractions),
            "distributions": distributions,
            "label_wasserstein_train_test": float(wasserstein_distance(df.loc[assignment.eq("train"), target], df.loc[assignment.eq("test"), target])),
            "dependencies": {"exact_sequence": overlap(df, assignment, ["normalized_sequence"]),
                "exact_substrate": overlap(df, assignment, ["canonical_smiles"]),
                "exact_enzyme_substrate_pair": overlap(df, assignment, ["normalized_sequence", "canonical_smiles"])},
            "unavailable": na}


def reaudit(saved_csv, rules):
    result = []
    for rule in rules:
        if rule not in RULES:
            raise ValueError(f"Unsupported audit rule: {rule}")
        column, normalization, definition = RULES[rule]
        for a, b in combinations(SIDES, 2):
            policy = AuditPolicy(policy_id=f"{rule}_{a}_{b}", generalization_target=definition,
                policy_source="author_defined_downstream_v1; original record evidence, not publication promises",
                criterion="exact_key_exclusivity", columns=[column], normalization=normalization,
                train_values=[a], test_values=[b], ignored_split_values=[s for s in (*SIDES, "unassigned") if s not in (a, b)])
            verification = verify_policy(saved_csv, policy)
            result.append({"rule": rule, "definition": definition, "threshold": "exact equality",
                "evidence_source": column, "boundary": f"{a}--{b}", "verification": verification})
            if not verification["verification_complete"] or verification["verdict"] != "clean":
                raise ValueError(f"Constraint re-audit failed: {rule} {a}--{b}: {verification['reason']}")
    return result


def validate_config(config):
    if config["target"] != "log10_label_value":
        raise ValueError("Only log10_label_value is supported")
    if config["protocols"] != ["random", "sequence_disjoint", "matched_random", "multi_constraint"]:
        raise ValueError("This version prepares all four protocols in the declared order")
    if set(config["multi_rules"]) - set(RULES) or not config["multi_rules"]:
        raise ValueError("Unsupported or empty multi rules")
    for key in ("split_seeds", "training_seeds"):
        if not config[key] or len(config[key]) != len(set(config[key])) or any(type(x) is not int for x in config[key]):
            raise ValueError(f"Expected distinct integer {key}")
    fractions = config["fractions"]
    if len(fractions) != 3 or any(x <= 0 for x in fractions) or not np.isclose(sum(fractions), 1):
        raise ValueError("Expected three positive fractions summing to one")
    if not set(config["models"]) <= {"hashed_ridge", "dlkcat", "unikp"}:
        raise ValueError("Unsupported model")
    if not all(config[x] for x in ("save_predictions", "save_splits", "save_checkpoints")):
        raise ValueError("This implementation requires complete provenance outputs")


def prepare(config, output_dir):
    validate_config(config)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    try:
        df = load_dataset(config["dataset"], config["target"])
        write_json(output / "environment.json", environment())
        manifest = {"status": "preparing", "source_sha256": digest(config["dataset"]),
                    "source": str(Path(config["dataset"]).resolve()), "protocols": [],
                    "model_status": {"hashed_ridge": "not_run", "dlkcat": "pending_real_architecture_adapter_and_CPU_budget",
                                     "unikp": "blocked_missing_ProtT5_and_transformers"}}
        diagnostics_rows = []
        split_path = output / "splits"
        split_path.mkdir()
        seeds = list(dict.fromkeys([config["reconstructed_seed"], *config["split_seeds"]]))
        for seed in seeds:
            multi, allocation = grouped_split(df, config["multi_rules"], seed, config["fractions"])
            seq, seq_allocation = grouped_split(df, ["exact_sequence"], seed, config["fractions"])
            protocols = {"random": random_split(df, seed, tuple(config["fractions"]))}
            if seed != config["reconstructed_seed"] or seed in config["split_seeds"]:
                protocols.update(sequence_disjoint=seq, multi_constraint=multi,
                    matched_random=matched_random(df, multi, seed, config["target"], config["matched_label_bin_width"]))
            for protocol, assignment in protocols.items():
                check_assignment(df, assignment)
                if protocol == "random" and seed == config["reconstructed_seed"] and not assignment.equals(df.split):
                    raise ValueError("Reconstructed split does not match existing CSV")
                key = f"{protocol}_{seed}"
                path = split_path / f"{key}.csv"
                saved = df.copy()
                saved["split"] = assignment
                saved["protocol"] = protocol
                saved["split_seed"] = seed
                saved.to_csv(path, index=False)
                diag = diagnostics(df, assignment, config["target"], config["fractions"])
                rules = config["multi_rules"] if protocol == "multi_constraint" else ["exact_sequence"] if protocol == "sequence_disjoint" else []
                verification = reaudit(path, rules)
                before = diagnostics(df, df.split, config["target"], config["fractions"])
                for rule in rules:
                    for item in verification:
                        if item["rule"] == rule:
                            item["detected_before_record_pairs"] = before["dependencies"][rule][item["boundary"]]["record_pairs"]
                            item["residual_record_pairs"] = item["verification"]["pair_count"]
                diag.update(protocol=protocol, split_seed=seed, enabled_rules=rules, policy_reaudit=verification)
                if protocol in ("multi_constraint", "sequence_disjoint"):
                    diag["allocation"] = allocation if protocol == "multi_constraint" else seq_allocation
                if protocol == "matched_random":
                    if set(df.loc[assignment.isin(SIDES), "record_id"]) != set(df.loc[multi.isin(SIDES), "record_id"]):
                        raise ValueError("Matched Random retained set mismatch")
                    diag["matching"] = {"reference": f"multi_constraint_{seed}", "bin_width_log10": config["matched_label_bin_width"],
                        "label_use": "predeclared split composition control only; no model selection",
                        "size_errors": {s: int(assignment.eq(s).sum() - multi.eq(s).sum()) for s in SIDES},
                        "label_wasserstein_to_reference": {s: float(wasserstein_distance(df.loc[assignment.eq(s), config["target"]], df.loc[multi.eq(s), config["target"]])) for s in SIDES},
                        "limitation": "Does not equalize OOD difficulty or enforce scientific isolation"}
                write_json(split_path / f"{key}_diagnostics.json", diag)
                # Tidy CSV preserves numeric distributions, categorical counts, dependencies and NA reasons.
                tidy = []
                def flatten(value, prefix=""):
                    if isinstance(value, dict):
                        for k, v in value.items():
                            flatten(v, f"{prefix}.{k}" if prefix else str(k))
                    elif not isinstance(value, list):
                        tidy.append({"metric": prefix, "value": value})
                flatten({k: v for k, v in diag.items() if k not in ("policy_reaudit", "allocation")})
                pd.DataFrame(tidy).to_csv(split_path / f"{key}_diagnostics.csv", index=False)
                entry = {"protocol": protocol, "split_seed": seed, "file": str(path.resolve()), "sha256": digest(path),
                         "role": "reconstructed_reference" if seed == config["reconstructed_seed"] else "independent_split_repeat"}
                manifest["protocols"].append(entry)
                diagnostics_rows.append({"protocol": protocol, "split_seed": seed, **diag["counts"],
                    "retention_rate": diag["retention_rate"], "test_coverage": diag["test_coverage"],
                    "sequence_overlap_pairs": sum(x["record_pairs"] for x in diag["dependencies"]["exact_sequence"].values()),
                    "substrate_overlap_pairs": sum(x["record_pairs"] for x in diag["dependencies"]["exact_substrate"].values()),
                    "residual_enabled_rule_pairs": sum(x["residual_record_pairs"] for x in verification) if rules else None,
                    "label_distribution_shift_wasserstein": diag["label_wasserstein_train_test"]})
        pd.DataFrame(diagnostics_rows).to_csv(output / "table1_protocol_diagnostics.csv", index=False)
        manifest["status"] = "splits_verified"
        write_json(output / "manifest.json", manifest)
        return manifest
    except Exception:
        (output / "failure.log").write_text(traceback.format_exc())
        raise


def metrics(y, pred):
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    if y.ndim != 1 or y.shape != pred.shape or not len(y) or not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError("Predictions must be finite and one-to-one with evaluation targets")
    error = y - pred
    denominator = np.sum((y - y.mean()) ** 2)
    return {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error))),
            "r2": float(1 - np.sum(error ** 2) / denominator) if denominator > 0 else None,
            "pcc": float(np.corrcoef(y, pred)[0, 1]) if len(y) > 1 and y.std() > 0 and pred.std() > 0 else None}


def fit_ridge(train, val, test, target):
    from argus_experiments.downstream import HashedRidgeRegressor
    # Explicit feature whitelist keeps labels out of predictor inputs.
    fields = [c for c in (*HashedRidgeRegressor.categorical_fields, *HashedRidgeRegressor.numeric_fields) if c in train]
    model = HashedRidgeRegressor().fit(train[fields], train[target])
    validation = metrics(val[target], model.predict(val[fields]))
    prediction = model.predict(test[fields])
    return model, validation, prediction


def run_ridge(prepared_dir):
    import pickle
    root = Path(prepared_dir)
    config = json.loads((root / "config.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["status"] != "splits_verified":
        raise ValueError("All split validation must complete before training")
    output = root / "hashed_ridge"
    output.mkdir(exist_ok=False)
    rows = []
    try:
        for entry in manifest["protocols"]:
            if digest(entry["file"]) != entry["sha256"]:
                raise ValueError("Immutable split hash mismatch")
            df = pd.read_csv(entry["file"], keep_default_na=False)
            check_assignment(df, df.split)
            # Ridge has no training randomness; a single fit is reported, never 3 pseudo-repeats.
            seed = config["training_seeds"][0]
            fitted, validation, pred = fit_ridge(*(df.loc[df.split.eq(s)] for s in SIDES), config["target"])
            test = df.loc[df.split.eq("test")]
            if len(pred) != len(test):
                raise ValueError("Prediction and record ID count mismatch")
            key = f"{entry['protocol']}_{entry['split_seed']}_{seed}"
            prediction = test[["record_id", "original_index", config["target"]]].copy().rename(columns={config["target"]: "y_true_log10"})
            prediction["y_pred_log10"] = pred
            prediction["model"] = "hashed_ridge"
            prediction["protocol"] = entry["protocol"]
            prediction["split_seed"] = entry["split_seed"]
            prediction["training_seed"] = seed
            prediction.to_csv(output / f"{key}_predictions.csv", index=False)
            with (output / f"{key}_model.pkl").open("xb") as stream:
                pickle.dump(fitted, stream)
            result = {"model": "hashed_ridge", "protocol": entry["protocol"], "split_seed": entry["split_seed"],
                "training_seed": seed, "training_randomness": "none; legacy Ridge random_state=0 unchanged",
                "role": entry["role"], "target_space": "log10_kcat_s^-1", "split_sha256": entry["sha256"],
                "validation_metrics": validation, "test_metrics": metrics(test[config["target"]], pred),
                "n_train": int(df.split.eq("train").sum()), "n_val": int(df.split.eq("val").sum()), "n_test": len(test),
                "test_id_sha256": hashlib.sha256("\n".join(test.record_id).encode()).hexdigest(),
                "model_selection": "none; unchanged fixed alpha=3, n_features=32768"}
            write_json(output / f"{key}_result.json", result)
            rows.append({k: v for k, v in result.items() if k not in ("validation_metrics", "test_metrics")} | result["test_metrics"])
        table = pd.DataFrame(rows)
        table.to_csv(output / "per_run_metrics.csv", index=False)
        aggregates = []
        for protocol, group in table[table.role.eq("independent_split_repeat")].groupby("protocol"):
            row = {"model": "hashed_ridge", "protocol": protocol, "n_split_repetitions": len(group), "n_training_per_split": 1}
            for metric in ("rmse", "r2", "mae", "pcc"):
                values = group[metric].dropna()
                mean = float(values.mean()) if len(values) else None
                std = float(values.std(ddof=1)) if len(values) > 1 else None
                half = float(t.ppf(.975, len(values) - 1) * std / np.sqrt(len(values))) if std is not None else None
                row.update({metric + "_mean": mean, metric + "_std": std,
                            metric + "_ci95_low": mean - half if half is not None else None,
                            metric + "_ci95_high": mean + half if half is not None else None})
            aggregates.append(row)
        pd.DataFrame(aggregates).to_csv(output / "table2_performance.csv", index=False)
        write_json(output / "report.json", {"status": "completed", "actual_fits": len(rows), "source_sha256": manifest["source_sha256"],
            "historical_results_reused": False, "legacy_model_implementation_reused": True,
            "actual_training_seed_count": 1, "planned_training_seeds": config["training_seeds"],
            "ci_scope": "Student-t over independently seeded splits, conditional on one dataset; not independent records/benchmarks",
            "limitations": ["Changed test records across protocols: descriptive association only", "Metadata-derived diagnostic, not biochemical neural prediction", "Matched Random does not remove OOD differences"],
            "dlkcat": "not_implemented_or_trained", "unikp": "blocked_missing_ProtT5_and_transformers"})
        return rows
    except Exception:
        (output / "failure.log").write_text(traceback.format_exc())
        raise
