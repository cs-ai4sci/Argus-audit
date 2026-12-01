"""One bounded repair pass with fresh, policy-scoped deterministic re-audits.

Candidate grouping reuses Argus's existing repair implementations. Verification
reads each saved CSV again; a grouping constraint count is never substituted for
that check. Other legacy detector coverage remains explicit and incomplete.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from ..agents.repair_agent import RepairAgent
from ..models.policy import AuditPolicy
from ..models.report import RiskReport
from .audit_tools import AuditToolSession
from .policy_verification import normalize_policy_value, policy_value_missing, verify_policy
from .provenance import collect_run_manifest


LEGACY_STRATEGIES = {"sequence-cluster", "enzyme-family", "paper-level", "campaign-level", "assay-aware"}
POLICY_KEY_STRATEGY = "policy-key"


def _write_json(path: Path, value: Any) -> None:
    # The containing run directory is exclusive; each individual artifact is
    # exclusive as well so duplicate strategy names can never overwrite results.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def _open_scan(path: Path, policy: AuditPolicy, policy_path: Path, config: dict):
    """Return a fresh live session and actual tool observations, with no LLM."""
    session = AuditToolSession(str(path), {"audit_policy": str(policy_path)}, config=config)
    try:
        evidence = await session.invoke("read_artifact", {"artifact_id": "audit_policy"})
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        mapping = {}
        if policy.split_column != "split":
            mapping[policy.split_column] = "split"
        if policy.criterion == "sequence_identity_exclusivity" and policy.columns[0] != "sequence":
            mapping[policy.columns[0]] = "sequence"
        split_values = {}
        for label in frame[policy.split_column].unique():
            if label in policy.train_values:
                split_values[label] = "train"
            elif label in policy.test_values:
                split_values[label] = "test"
            elif label in policy.ignored_split_values:
                split_values[label] = "val"
        reconstructed = await session.invoke("reconstruct", {
            "column_mapping": mapping, "split_values": split_values,
            "mapping_evidence_ids": [evidence["evidence_id"]],
        })
        if reconstructed["status"] == "ok":
            await session.invoke("scan_dependencies", {})
        report = {
            "scan_complete": session.ctx.metadata.get("scan_complete", False),
            "coverage_complete": session.ctx.metadata.get("coverage_complete", False),
            "rule_coverage": deepcopy(session.ctx.metadata.get("rule_coverage", [])),
            "errors": {key: value for key, value in session.ctx.metadata.items() if key.startswith("error_leakage_")},
            "tool_errors": [entry for entry in session.evidence if entry["status"] != "ok"],
            "candidate_count": len(session.findings) if session.ctx.metadata.get("scan_complete", False) else None,
            "observed_candidate_count": len(session.findings),
            "observations": deepcopy(session.evidence),
            "global_clean": False,
            "scope": "Existing dependency detector methods and their explicit coverage; not global benchmark certification.",
        }
        return session, report
    except Exception:
        session.close()
        raise


def _policy_key_split(frame: pd.DataFrame, policy: AuditPolicy, test_ratio: float, seed: int) -> pd.Series:
    from argus_experiments.repair import RepairStrategy as ExperimentStrategy, repair_split

    # Encode the whole normalized tuple in one column. Passing the individual
    # columns to a component splitter would silently strengthen a pair target to
    # sequence-only/substrate-only disjointness. JSON also avoids || collisions.
    encoded = []
    for values in frame[policy.columns].itertuples(index=False, name=None):
        normalized = [normalize_policy_value(value, policy.normalization) for value in values]
        if any(policy_value_missing(value, policy.unknown_values) for value in (*values, *normalized)):
            raise ValueError("Reassigning every row requires known policy-key values, including originally ignored records.")
        encoded.append(json.dumps(normalized, ensure_ascii=False, separators=(",", ":")))
    working = frame.copy()
    key_column = "__argus_repair_policy_tuple__"
    while key_column in working:
        key_column += "_"
    working[key_column] = encoded
    return repair_split(working, ExperimentStrategy(POLICY_KEY_STRATEGY, (key_column,)),
                        test_ratio=test_ratio, seed=seed)


def _label_diagnostics(original, repaired, policy, columns):
    diagnostics = {}
    for column in columns:
        if column not in original or column == policy.split_column:
            continue
        values = pd.to_numeric(original[column], errors="coerce")
        finite = values.map(lambda value: pd.notna(value) and math.isfinite(float(value)))
        scale = float(values[finite].std(ddof=0)) if finite.any() else None
        summaries = {}
        for name, frame in (("original", original), ("repaired", repaired)):
            means = []
            partition_summaries = {}
            for side, labels in (("train", policy.train_values), ("test", policy.test_values)):
                selected = values[finite & frame[policy.split_column].isin(labels)]
                mean = float(selected.mean()) if len(selected) else None
                means.append(mean)
                partition_summaries[side] = {"numeric_records": len(selected), "mean": mean}
            gap = abs(means[0] - means[1]) if None not in means else None
            partition_summaries["standardized_train_test_mean_gap"] = (
                gap / scale if gap is not None and scale else 0.0 if gap == 0 else None)
            summaries[name] = partition_summaries
        diagnostics[column] = {"finite_numeric_records": int(finite.sum()),
                               "non_numeric_or_missing_records": int((~finite).sum()),
                               "full_dataset_population_std": scale, **summaries}
    return {"columns": diagnostics,
            "scope": "Descriptive finite numeric labels from locally inferred schema; not a repair optimization objective or downstream performance result."}


async def repair_and_reaudit(dataset_path, policy, output_dir, strategies=None, config=None,
                            test_ratio=0.2, seed=42) -> dict:
    """Save candidate splits and independently verify the caller's policy.

    ``accepted`` always means the supplied operational policy. An independent
    full benchmark re-audit is never claimed while detector coverage is missing.
    The cycle is one finite pass over explicitly named strategies, without LLMs,
    retraining, network access, retries, or modification of the original CSV.
    """
    policy = policy if isinstance(policy, AuditPolicy) else AuditPolicy.model_validate(policy)
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    if type(test_ratio) not in {int, float} or not 0 < test_ratio < 1:
        raise ValueError("test_ratio must lie strictly between zero and one")
    selected = strategies if strategies is not None else (
        [POLICY_KEY_STRATEGY] if policy.criterion == "exact_key_exclusivity" else
        ["sequence-cluster"] if policy.criterion == "sequence_identity_exclusivity" else [])
    if not isinstance(selected, list) or len(selected) != len(set(selected)):
        raise ValueError("strategies must be a list of unique strategy names")
    if any(name not in LEGACY_STRATEGIES | {POLICY_KEY_STRATEGY} for name in selected):
        raise ValueError("Unsupported repair strategy")
    if POLICY_KEY_STRATEGY in selected and policy.criterion != "exact_key_exclusivity":
        raise ValueError("policy-key requires an exact-key exclusivity policy")

    source = Path(dataset_path).expanduser().resolve(strict=True)
    original_hash = _digest(source)
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)
    policy_path = destination / "audit_policy.json"
    _write_json(policy_path, policy.model_dump(mode="json"))
    settings = deepcopy(config or {})
    settings.setdefault("audit", {})["repair_test_ratio"] = test_ratio
    if policy.criterion == "sequence_identity_exclusivity":
        settings["audit"].update(
            sequence_identity_threshold=policy.identity_threshold,
            sequence_coverage_threshold=policy.coverage_threshold,
        )
    deterministic_settings = deepcopy(settings)
    deterministic_settings.pop("llm", None)
    before = verify_policy(source, policy)
    _write_json(destination / "before_policy_verification.json", before)
    result = {
        "schema_version": "argus-repair-reaudit-v1", "policy": policy.model_dump(mode="json"),
        "original_dataset_path": str(source), "original_dataset_sha256": original_hash,
        "output_dir": str(destination), "test_ratio_requested": test_ratio, "seed": seed,
        "before_policy_verification": before, "strategies": [], "recommended_strategy": None,
        "independent_policy_reaudit": False, "independent_full_reaudit": False,
        "global_clean": False, "residual_count_scope": "caller_supplied_operational_policy_only",
        "stopping_reason": "input_insufficient", "bounded_cycle": {"cycles": 0, "max_cycles": 1, "max_strategy_attempts": len(selected), "strategy_attempts": 0},
        "split_scope": "New two-way split of all input rows; originally ignored rows are reassigned explicitly.",
        "selection_rule": "Among independently policy-accepted finite candidates, minimize deviation from requested test ratio; no label or global dependency optimization is claimed.",
        "limitations": ["Policy acceptance does not certify other dependencies or scientific appropriateness of the policy.",
                        "Legacy detector coverage, including unimplemented literature duplication, remains separate.",
                        "This step does not train or evaluate an enzyme kinetic predictor."],
    }

    def finish():
        result["original_dataset_sha256_after"] = _digest(source)
        result["original_preserved"] = original_hash == result["original_dataset_sha256_after"]
        if not result["original_preserved"]:
            result["stopping_reason"] = "input_insufficient"
            result["recommended_strategy"] = None
            result["input_change_error"] = "Original input changed during the run; acceptance must not be used."
            for attempt in result["strategies"]:
                if attempt["stopping_reason"] == "accepted":
                    attempt.update(stopping_reason="input_insufficient", acceptance_revoked=True,
                                   reason="Original input changed during this run; policy acceptance was revoked.")
                    attempt.pop("acceptance_scope", None)
        for attempt in result["strategies"]:
            _write_json(destination / attempt["name"] / "strategy_report.json", attempt)
        result["run_manifest"] = collect_run_manifest(
            source, settings, runtime_mode="deterministic_policy_repair_reaudit", seed=seed,
            artifacts={"audit_policy": policy_path}, output_path=destination,
        )
        _write_json(destination / "repair_reaudit_report.json", result)
        return result

    if not before["verification_complete"]:
        return finish()
    if policy.criterion == "required_fields":
        result.update(stopping_reason="accepted", repair_needed=False,
                      reason="Required fields are already present; resplitting cannot reconstruct absent scientific metadata.")
        return finish()
    if not selected:
        result["reason"] = "No repair strategies were requested."
        return finish()
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    result["repair_needed"] = before["verdict"] == "confirmed"
    before_session = None
    try:
        before_session, result["before_dependency_scan"] = await _open_scan(source, policy, policy_path, deterministic_settings)
        _write_json(destination / "before_dependency_scan.json", result["before_dependency_scan"])
        for name in selected:
            result["bounded_cycle"]["cycles"] = 1
            result["bounded_cycle"]["strategy_attempts"] += 1
            attempt = {"name": name, "stopping_reason": "input_insufficient", "split_valid": False,
                       "independent_policy_reaudit": False, "independent_full_reaudit": False,
                       "global_clean": False, "repaired_dataset_path": None}
            result["strategies"].append(attempt)
            strategy_dir = destination / name
            strategy_dir.mkdir()
            try:
                if name == POLICY_KEY_STRATEGY:
                    assignment = _policy_key_split(frame, policy, test_ratio, seed)
                    attempt["method"] = "existing_experiment_group_split_on_full_policy_tuple"
                else:
                    if before_session.ctx.task_schema is None or before_session.ctx.entity_registry is None:
                        raise ValueError("Legacy repair requires successful schema/entity reconstruction.")
                    repair_settings = deepcopy(deterministic_settings)
                    repair_settings.setdefault("audit", {})["repair_strategies"] = [name]
                    before_session.ctx.config = repair_settings
                    before_session.ctx.risk_report = RiskReport(findings=before_session.findings)
                    repaired = await RepairAgent(config=repair_settings).run(before_session.ctx)
                    candidate = repaired.strategies[0]
                    assignment = pd.Series({int(row): split for row, split in candidate.per_record_assignments.items()})
                    attempt["method"] = "existing_RepairAgent"
                    attempt["legacy_grouping_diagnostics"] = candidate.model_dump(mode="json")
                if set(assignment.index) != set(frame.index) or not set(assignment).issubset({"train", "test"}):
                    raise ValueError("Repair assignments are incomplete or contain unknown split labels.")
                assignment = assignment.reindex(frame.index)
                train_count, test_count = int((assignment == "train").sum()), int((assignment == "test").sum())
                attempt.update(num_records=len(frame), num_train=train_count, num_test=test_count,
                               test_ratio_requested=test_ratio,
                               test_ratio_observed=test_count / max(len(frame), 1),
                               test_ratio_absolute_deviation=abs(test_count / max(len(frame), 1) - test_ratio),
                               split_valid=train_count > 0 and test_count > 0,
                               per_record_assignments={str(i): value for i, value in assignment.items()})
                repaired_frame = frame.copy()
                repaired_frame[policy.split_column] = assignment.map({"train": policy.train_values[0], "test": policy.test_values[0]})
                candidate_path = strategy_dir / ("repaired.csv" if attempt["split_valid"] else "infeasible_candidate.csv")
                with candidate_path.open("x", encoding="utf-8", newline="") as stream:
                    repaired_frame.to_csv(stream, index=False)
                # Verify saved scientific cells, rather than assuming the writer
                # preserved them, before accepting the independently checked split.
                saved = pd.read_csv(candidate_path, dtype=str, keep_default_na=False)
                scientific_columns = [column for column in frame if column != policy.split_column]
                attempt["data_preserved"] = (len(saved) == len(frame)
                                             and list(saved.columns) == list(frame.columns)
                                             and saved[scientific_columns].equals(frame[scientific_columns]))
                attempt["data_preservation"] = len(saved) / max(len(frame), 1)
                labels = before_session.ctx.task_schema.label_fields if before_session.ctx.task_schema else []
                attempt["label_distribution_diagnostics"] = _label_diagnostics(frame, saved, policy, labels)
                attempt["candidate_dataset_path"] = str(candidate_path)
                attempt["candidate_dataset_sha256"] = _digest(candidate_path)
                if attempt["split_valid"]:
                    attempt["repaired_dataset_path"] = str(candidate_path)
                after = verify_policy(candidate_path, policy)
                attempt.update(after_policy_verification=after, independent_policy_reaudit=True,
                               residual_pair_count=after["pair_count"], residual_affected_test_count=after["affected_test_count"])
                result["independent_policy_reaudit"] = True
                _write_json(strategy_dir / "after_policy_verification.json", after)
                fresh_session, scan = await _open_scan(candidate_path, policy, policy_path, deterministic_settings)
                fresh_session.close()
                attempt["dependency_reaudit"] = scan
                _write_json(strategy_dir / "dependency_reaudit.json", scan)
                if not attempt["split_valid"]:
                    attempt["stopping_reason"] = "infeasible"
                elif not attempt["data_preserved"] or not after["verification_complete"]:
                    attempt["stopping_reason"] = "input_insufficient"
                elif after["verdict"] == "clean":
                    attempt["stopping_reason"] = "accepted"
                    attempt["acceptance_scope"] = "supplied_policy_only"
                else:
                    attempt["stopping_reason"] = "residual_dependencies"
            except Exception as exc:
                attempt["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        if before_session is not None:
            before_session.close()
    reasons = {attempt["stopping_reason"] for attempt in result["strategies"]}
    for stopping_reason in ("accepted", "residual_dependencies", "input_insufficient", "infeasible"):
        if stopping_reason in reasons:
            result["stopping_reason"] = stopping_reason
            break
    accepted = [attempt for attempt in result["strategies"] if attempt["stopping_reason"] == "accepted"]
    if accepted:
        result["recommended_strategy"] = min(accepted, key=lambda attempt: abs(attempt["test_ratio_observed"] - test_ratio))["name"]
    return finish()
