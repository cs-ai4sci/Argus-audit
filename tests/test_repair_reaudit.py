"""Saved split verification uses original scientific cells and a fresh session."""

import hashlib
import json

import pandas as pd
import pytest

from argus.core.repair_reaudit import repair_and_reaudit
from argus.agents.repair_agent import RepairAgent
from argus.core.agent import AgentContext
from argus.models.policy import AuditPolicy
from argus.models.report import RiskReport
from argus.models.schema import EntityRecord, EntityRegistry, TaskSchema


def exact_policy(columns=None, **kwargs):
    return AuditPolicy(policy_id="held-out-pair", generalization_target="unseen enzyme/substrate pairs",
                       policy_source="explicit test protocol", criterion="exact_key_exclusivity",
                       columns=columns or ["sequence", "substrate_smiles"], **kwargs)


def pair_dataset(tmp_path):
    path = tmp_path / "original.csv"
    pd.DataFrame({"sequence": ["AAAA"] * 8,
                  "substrate_smiles": ["C", "O", "N", "CC"] * 2,
                  "raw_identifier": [f"00{i}" for i in range(8)],
                  "label": ["1.00"] * 8,
                  "split": ["train"] * 4 + ["test"] * 4}).to_csv(path, index=False)
    return path


@pytest.mark.asyncio
async def test_full_tuple_repair_preserves_cells_rows_and_requested_test_size(tmp_path):
    source = pair_dataset(tmp_path)
    original = source.read_bytes()
    report = await repair_and_reaudit(source, exact_policy(), tmp_path / "repair", test_ratio=0.25, seed=17)
    assert report["before_policy_verification"]["pair_count"] == 4
    assert report["stopping_reason"] == "accepted" and report["recommended_strategy"] == "policy-key"
    attempt = report["strategies"][0]
    assert attempt["num_train"] == 6 and attempt["num_test"] == 2
    assert attempt["data_preserved"] and attempt["data_preservation"] == 1.0
    assert attempt["after_policy_verification"]["verification_complete"]
    assert attempt["residual_pair_count"] == 0
    assert set(attempt["per_record_assignments"]) == {str(i) for i in range(8)}
    repaired = pd.read_csv(attempt["repaired_dataset_path"], dtype=str, keep_default_na=False)
    assert set(repaired.loc[repaired.split == "train", "sequence"]) & set(repaired.loc[repaired.split == "test", "sequence"]) == {"AAAA"}
    assert repaired.raw_identifier.tolist() == [f"00{i}" for i in range(8)]
    assert repaired.label.tolist() == ["1.00"] * 8
    assert source.read_bytes() == original
    assert report["original_preserved"]
    assert report["original_dataset_sha256"] == hashlib.sha256(original).hexdigest()
    assert report["run_manifest"]["random_seed"] == 17
    assert report["run_manifest"]["llm"]["effective_provider"] == "disabled"
    diagnostics = attempt["label_distribution_diagnostics"]["columns"]["label"]
    assert diagnostics["finite_numeric_records"] == 8
    assert diagnostics["repaired"]["standardized_train_test_mean_gap"] == 0
    saved = json.loads((tmp_path / "repair" / "repair_reaudit_report.json").read_text())
    assert saved["stopping_reason"] == report["stopping_reason"]


@pytest.mark.asyncio
async def test_policy_acceptance_never_claims_global_clean_from_incomplete_scanner(tmp_path):
    source = pair_dataset(tmp_path)
    report = await repair_and_reaudit(source, exact_policy(), tmp_path / "repair")
    assert report["stopping_reason"] == "accepted" and report["independent_policy_reaudit"]
    assert not report["independent_full_reaudit"] and not report["global_clean"]
    attempt = report["strategies"][0]
    assert attempt["acceptance_scope"] == "supplied_policy_only"
    scan = attempt["dependency_reaudit"]
    assert scan["scan_complete"] and not scan["coverage_complete"] and not scan["global_clean"]
    literature = next(entry for entry in scan["rule_coverage"] if entry["rule_id"] == "literature_duplication")
    assert literature["status"] == "not_implemented"
    assert report["before_dependency_scan"]["observations"][0]["evidence_id"] == "E0001"
    assert scan["observations"][0]["evidence_id"] == "E0001"
    assert scan["observations"][-1]["tool"] == "scan_dependencies"


@pytest.mark.asyncio
async def test_one_giant_policy_component_is_infeasible_not_zero_residual_success(tmp_path):
    source = tmp_path / "giant.csv"
    pd.DataFrame({"key": ["same"] * 10, "split": ["train"] * 5 + ["test"] * 5}).to_csv(source, index=False)
    report = await repair_and_reaudit(source, exact_policy(["key"]), tmp_path / "repair")
    assert report["stopping_reason"] == "infeasible"
    attempt = report["strategies"][0]
    assert not attempt["split_valid"] and attempt["repaired_dataset_path"] is None
    assert attempt["after_policy_verification"]["verdict"] == "insufficient"
    assert attempt["residual_pair_count"] is None
    assert attempt["num_train"] == 0 or attempt["num_test"] == 0
    assert not attempt["dependency_reaudit"]["scan_complete"]
    assert attempt["dependency_reaudit"]["errors"]


@pytest.mark.asyncio
async def test_existing_directory_is_refused_and_formal_files_are_unchanged(tmp_path):
    source = pair_dataset(tmp_path)
    original = source.read_bytes()
    output = tmp_path / "existing"
    output.mkdir()
    report_file = output / "repair_reaudit_report.json"
    report_file.write_text("existing result")
    with pytest.raises(FileExistsError):
        await repair_and_reaudit(source, exact_policy(), output)
    assert report_file.read_text() == "existing result" and source.read_bytes() == original


@pytest.mark.asyncio
async def test_missing_policy_evidence_is_not_repaired_or_reported_as_zero(tmp_path):
    source = pair_dataset(tmp_path)
    report = await repair_and_reaudit(source, exact_policy(["missing_source"]), tmp_path / "repair")
    assert report["stopping_reason"] == "input_insufficient"
    assert report["before_policy_verification"]["pair_count"] is None
    assert report["strategies"] == []
    assert not report["independent_policy_reaudit"]
    assert report["bounded_cycle"]["strategy_attempts"] == 0


@pytest.mark.asyncio
async def test_deterministic_policy_split_repeats_with_same_seed(tmp_path):
    source = pair_dataset(tmp_path)
    reports = [await repair_and_reaudit(source, exact_policy(), tmp_path / f"run-{i}", seed=123) for i in range(2)]
    assert reports[0]["strategies"][0]["per_record_assignments"] == reports[1]["strategies"][0]["per_record_assignments"]


@pytest.mark.asyncio
async def test_full_tuple_encoding_has_no_delimiter_collision(tmp_path):
    source = tmp_path / "delimiter.csv"
    pd.DataFrame({"a": ["x||y", "x", "x||y", "x"], "b": ["z", "y||z", "z", "y||z"],
                  "split": ["train", "train", "test", "test"]}).to_csv(source, index=False)
    report = await repair_and_reaudit(source, exact_policy(["a", "b"]), tmp_path / "repair", test_ratio=0.5)
    assert report["stopping_reason"] == "accepted"
    assert report["strategies"][0]["num_test"] == 2


@pytest.mark.asyncio
async def test_explicit_doi_normalization_is_shared_by_grouping_and_verification(tmp_path):
    source = tmp_path / "doi.csv"
    pd.DataFrame({"source_doi": ["https://doi.org/10.1/A", "10.1/b", "DOI: 10.1/a", "10.1/c"],
                  "split": ["train", "train", "test", "test"]}).to_csv(source, index=False)
    report = await repair_and_reaudit(source, exact_policy(["source_doi"], normalization="doi"), tmp_path / "repair", test_ratio=0.5)
    assert report["before_policy_verification"]["pair_count"] == 1
    assert report["stopping_reason"] == "accepted"
    assert report["strategies"][0]["residual_pair_count"] == 0


@pytest.mark.asyncio
async def test_custom_boundary_labels_are_bound_by_saved_policy_for_actual_scanning(tmp_path):
    source = tmp_path / "custom.csv"
    pd.DataFrame({"key": ["a", "b", "a", "b"], "partition": ["exposed", "exposed", "held", "held"]}).to_csv(source, index=False)
    policy = exact_policy(["key"], split_column="partition", train_values=["exposed"], test_values=["held"])
    report = await repair_and_reaudit(source, policy, tmp_path / "repair", test_ratio=0.5)
    assert report["stopping_reason"] == "accepted"
    attempt = report["strategies"][0]
    saved = pd.read_csv(attempt["repaired_dataset_path"])
    assert set(saved.partition) == {"exposed", "held"}
    assert attempt["dependency_reaudit"]["scan_complete"]


@pytest.mark.asyncio
async def test_existing_legacy_repair_can_leave_policy_dependencies(tmp_path):
    source = tmp_path / "source-split.csv"
    pd.DataFrame({"key": ["same"] * 10, "source_doi": [f"10.1/{i}" for i in range(10)],
                  "split": ["train"] * 5 + ["test"] * 5}).to_csv(source, index=False)
    report = await repair_and_reaudit(source, exact_policy(["key"]), tmp_path / "repair", strategies=["paper-level"])
    attempt = report["strategies"][0]
    assert attempt["method"] == "existing_RepairAgent" and attempt["split_valid"]
    assert attempt["stopping_reason"] == report["stopping_reason"] == "residual_dependencies"
    assert attempt["residual_pair_count"] > 0
    assert report["recommended_strategy"] is None


@pytest.mark.asyncio
async def test_homology_repair_uses_existing_clusters_then_fresh_pair_verification(tmp_path):
    source = tmp_path / "homology.csv"
    sequences = ["AAAAAA", "CCCCCC", "GGGGGG", "TTTTTT", "VVVVVV"] * 2
    pd.DataFrame({"sequence": sequences, "split": ["train"] * 5 + ["test"] * 5}).to_csv(source, index=False)
    policy = AuditPolicy(policy_id="homology", generalization_target="unseen sequence families",
                         policy_source="explicit threshold", criterion="sequence_identity_exclusivity",
                         columns=["sequence"], identity_threshold=0.9, coverage_threshold=0.9)
    report = await repair_and_reaudit(source, policy, tmp_path / "repair", test_ratio=0.4)
    assert report["before_policy_verification"]["pair_count"] == 5
    attempt = report["strategies"][0]
    assert attempt["method"] == "existing_RepairAgent" and attempt["split_valid"]
    assert attempt["num_test"] == 4 and attempt["test_ratio_observed"] == 0.4
    assert attempt["after_policy_verification"]["counts"]["compared_pairs"] == attempt["num_train"] * attempt["num_test"]
    assert report["stopping_reason"] == "accepted"


@pytest.mark.asyncio
@pytest.mark.parametrize("ratio", [0, 1, -0.1, True])
async def test_invalid_ratio_is_rejected_before_creating_output(tmp_path, ratio):
    source = pair_dataset(tmp_path)
    with pytest.raises(ValueError):
        await repair_and_reaudit(source, exact_policy(), tmp_path / "repair", test_ratio=ratio)
    assert not (tmp_path / "repair").exists()


@pytest.mark.asyncio
async def test_original_change_revokes_all_acceptance_and_saved_recommendations(tmp_path, monkeypatch):
    import argus.core.repair_reaudit as repair_module
    source = pair_dataset(tmp_path)
    original = source.read_bytes()
    actual_verify = repair_module.verify_policy
    def verify_then_simulate_concurrent_input_change(path, policy):
        result = actual_verify(path, policy)
        if str(path) != str(source):
            source.write_bytes(original + b"\n")
        return result
    monkeypatch.setattr(repair_module, "verify_policy", verify_then_simulate_concurrent_input_change)
    report = await repair_and_reaudit(source, exact_policy(), tmp_path / "repair")
    assert not report["original_preserved"]
    assert report["recommended_strategy"] is None and report["stopping_reason"] == "input_insufficient"
    assert all(attempt["stopping_reason"] != "accepted" for attempt in report["strategies"])
    saved = json.loads((tmp_path / "repair" / "policy-key" / "strategy_report.json").read_text())
    assert saved["stopping_reason"] == "input_insufficient" and saved["acceptance_revoked"]
    assert "acceptance_scope" not in saved


def repair_context(tmp_path, ratio):
    source = tmp_path / "runtime.csv"
    pd.DataFrame({"split": ["train"] * 5 + ["test"] * 5}).to_csv(source, index=False)
    registry = EntityRegistry()
    for row in range(10):
        registry.add(EntityRecord(entity_id=f"enzyme_{row}", entity_type="enzyme", canonical_name=f"e{row}",
                                  properties={"sequence_cluster": f"c{row}"},
                                  external_ids={"ec_number": f"1.1.{row}.1"}, dataset_indices=[row]))
        for entity_type in ("source", "assay"):
            registry.add(EntityRecord(entity_id=f"{entity_type}_{row}", entity_type=entity_type,
                                      canonical_name=f"{entity_type}{row}", dataset_indices=[row]))
    return AgentContext(dataset_path=str(source), entity_registry=registry,
                        task_schema=TaskSchema(task_type="kinetics", split_field="split", num_train=5, num_test=5),
                        risk_report=RiskReport(), config={"audit": {"repair_test_ratio": ratio}})


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["sequence-cluster", "enzyme-family", "paper-level", "campaign-level", "assay-aware"])
async def test_all_existing_runtime_strategies_honor_context_test_ratio(tmp_path, strategy):
    ctx = repair_context(tmp_path, 0.4)
    ctx.config["audit"]["repair_strategies"] = [strategy]
    report = await RepairAgent().run(ctx)
    assert report.strategies[0].num_test_repaired == 4
    assert report.strategies[0].num_train_repaired == 6


@pytest.mark.parametrize("ratio", [0, 1, -0.1, True, "0.4", None])
def test_configured_runtime_ratio_is_validated_even_for_direct_strategy_call(tmp_path, ratio):
    ctx = repair_context(tmp_path, 0.2)
    agent = RepairAgent(config={"audit": {"repair_test_ratio": ratio}})
    with pytest.raises(ValueError, match="repair_test_ratio"):
        agent._paper_level_split(pd.read_csv(ctx.dataset_path), ctx.entity_registry)


@pytest.mark.asyncio
async def test_invalid_runtime_context_ratio_fails_before_generating_strategies(tmp_path):
    ctx = repair_context(tmp_path, True)
    with pytest.raises(ValueError, match="repair_test_ratio"):
        await RepairAgent().run(ctx)
