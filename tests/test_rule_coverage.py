"""Offline regressions: successful execution is not complete scientific coverage."""

import pandas as pd
import pytest

from argus.agents.leakage_agent import LeakageAgent, ParallelLeakageScanner, RULE_SPECS
from argus.core.agent import AgentContext
from argus.models.schema import EntityRecord, EntityRegistry, TaskSchema


def context(tmp_path, *, shared=True):
    path = tmp_path / "records.csv"
    frame = pd.DataFrame({"split": ["train", "test"], "label": [1.0, 1.0 if shared else 2.0]})
    frame.to_csv(path, index=False)
    registry = EntityRegistry()
    for entity_type in ("enzyme", "reaction", "substrate", "source", "assay"):
        groups = [[0, 1]] if shared else [[0], [1]]
        for number, members in enumerate(groups):
            properties = {}
            external_ids = {}
            if entity_type == "enzyme":
                properties = {"sequence_cluster": f"cluster_{number}"}
            elif entity_type == "reaction":
                external_ids = {"ec_number": f"1.1.1.{number}"}
            elif entity_type == "assay":
                properties = {"ph": str(6 + number)}
            registry.add(EntityRecord(entity_id=f"{entity_type}_{number}", entity_type=entity_type,
                                      canonical_name=f"observed_{entity_type}_{number}",
                                      properties=properties, external_ids=external_ids,
                                      dataset_indices=members))
    return AgentContext(dataset_path=str(path),
                        task_schema=TaskSchema(task_type="kinetics", split_field="split", label_fields=["label"]),
                        entity_registry=registry)


def by_rule(ctx):
    return {entry["rule_id"]: entry for entry in ctx.metadata["rule_coverage"]}


@pytest.mark.asyncio
async def test_executed_rules_report_real_candidate_counts_and_unimplemented_literature(tmp_path):
    ctx = context(tmp_path)
    findings = await ParallelLeakageScanner().scan(ctx)
    coverage = by_rule(ctx)
    assert len(findings) == 7
    assert list(coverage) == [spec[0] for spec in RULE_SPECS]
    for entry in coverage.values():
        assert {"rule_id", "status", "method", "reason"} <= entry.keys()
        assert entry["reason"]
        if entry["rule_id"] == "literature_duplication":
            assert entry["status"] == "not_implemented"
            assert "candidate_count" not in entry
        else:
            assert entry["status"] == "executed"
            assert entry["candidate_count"] == 1
    assert ctx.metadata["scan_complete"]
    assert not ctx.metadata["coverage_complete"]


@pytest.mark.asyncio
async def test_empty_success_is_scoped_to_executed_methods_not_all_clear(tmp_path):
    ctx = context(tmp_path, shared=False)
    assert await ParallelLeakageScanner().scan(ctx) == []
    assert all(entry["candidate_count"] == 0 for entry in ctx.metadata["rule_coverage"]
               if entry["status"] == "executed")
    assert by_rule(ctx)["literature_duplication"]["status"] == "not_implemented"
    assert ctx.metadata["scan_complete"] and not ctx.metadata["coverage_complete"]


@pytest.mark.asyncio
async def test_absent_registry_and_labels_are_unavailable_not_zero_or_inapplicable(tmp_path):
    ctx = context(tmp_path)
    ctx.entity_registry = EntityRegistry()
    ctx.task_schema.label_fields = []
    assert await ParallelLeakageScanner().scan(ctx) == []
    for entry in ctx.metadata["rule_coverage"]:
        assert entry["status"] == ("not_implemented" if entry["rule_id"] == "literature_duplication" else "unavailable")
        assert "candidate_count" not in entry
    assert ctx.metadata["scan_complete"] and not ctx.metadata["coverage_complete"]


@pytest.mark.asyncio
async def test_legacy_entity_id_fallback_preserves_candidates_without_claiming_homology_coverage(tmp_path):
    ctx = context(tmp_path)
    ctx.entity_registry.entities["enzyme"]["enzyme_0"].properties.clear()
    findings = await LeakageAgent(focus="entity").run(ctx)
    assert any(f.leakage_subtype == "sequence_cluster_overlap" for f in findings)
    entry = by_rule(ctx)["sequence_cluster_overlap"]
    assert entry["status"] == "unavailable" and entry["detector_executed"]
    assert "does not establish homology" in entry["reason"]
    assert "candidate_count" not in entry


@pytest.mark.asyncio
@pytest.mark.parametrize("rule_id,entity_type,attribute", [
    ("reaction_ec_overlap", "reaction", "external_ids"),
    ("assay_context_overlap", "assay", "properties"),
])
async def test_missing_required_entity_properties_are_unavailable(tmp_path, rule_id, entity_type, attribute):
    ctx = context(tmp_path)
    getattr(next(iter(ctx.entity_registry.entities[entity_type].values())), attribute).clear()
    await ParallelLeakageScanner().scan(ctx)
    assert by_rule(ctx)[rule_id]["status"] == "unavailable"
    assert "candidate_count" not in by_rule(ctx)[rule_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("labels", [[], ["missing"]])
async def test_undeclared_or_missing_label_fields_are_unavailable(tmp_path, labels):
    ctx = context(tmp_path)
    ctx.task_schema.label_fields = labels
    await ParallelLeakageScanner().scan(ctx)
    assert by_rule(ctx)["label_value_overlap"]["status"] == "unavailable"


@pytest.mark.asyncio
async def test_explicitly_disabled_rule_records_scope_omission_without_upgrading_coverage(tmp_path):
    ctx = context(tmp_path)
    ctx.config = {"audit": {"disabled_rules": ["label_value_overlap", "literature_duplication"]}}
    findings = await ParallelLeakageScanner().scan(ctx)
    assert not any(f.leakage_subtype == "label_value_overlap" for f in findings)
    for rule_id in ctx.config["audit"]["disabled_rules"]:
        entry = by_rule(ctx)[rule_id]
        assert entry["status"] == "not_applicable"
        assert entry["reason"] == "disabled_by_configuration"
        assert not entry["detector_executed"]
    assert not ctx.metadata["coverage_complete"]


@pytest.mark.asyncio
async def test_rule_failure_is_preserved_and_scanner_still_reports_focus_error(tmp_path, monkeypatch):
    ctx = context(tmp_path)
    async def fail(*args):
        raise RuntimeError("source tool failed")
    monkeypatch.setattr(LeakageAgent, "_detect_source_leakage", fail)
    await ParallelLeakageScanner().scan(ctx)
    entry = by_rule(ctx)["source_overlap"]
    assert entry["status"] == "failed" and entry["detector_executed"]
    assert "source tool failed" in entry["reason"]
    assert ctx.metadata["error_leakage_source"] == "source tool failed"
    assert not ctx.metadata["scan_complete"] and not ctx.metadata["coverage_complete"]
    assert by_rule(ctx)["sequence_cluster_overlap"]["status"] == "executed"


@pytest.mark.asyncio
async def test_missing_split_records_unavailable_rules_and_execution_failure(tmp_path):
    ctx = context(tmp_path)
    pd.DataFrame({"label": [1, 2]}).to_csv(ctx.dataset_path, index=False)
    assert await ParallelLeakageScanner().scan(ctx) == []
    assert set(key for key in ctx.metadata if key.startswith("error_leakage_")) == {
        "error_leakage_entity", "error_leakage_source", "error_leakage_context",
    }
    assert all(entry["status"] in {"unavailable", "not_implemented"} for entry in ctx.metadata["rule_coverage"])
    assert not any(entry["detector_executed"] for entry in ctx.metadata["rule_coverage"])
    assert not ctx.metadata["scan_complete"] and not ctx.metadata["coverage_complete"]


@pytest.mark.asyncio
async def test_rerun_replaces_previous_coverage_and_clears_focus_errors(tmp_path):
    ctx = context(tmp_path)
    scanner = ParallelLeakageScanner()
    await scanner.scan(ctx)
    ctx.metadata["error_leakage_source"] = "stale failure"
    await scanner.scan(ctx)
    assert len(by_rule(ctx)) == len(ctx.metadata["rule_coverage"]) == len(RULE_SPECS)
    assert "error_leakage_source" not in ctx.metadata


@pytest.mark.asyncio
async def test_dataset_load_failure_is_failed_not_empty_execution(tmp_path):
    ctx = context(tmp_path)
    ctx.dataset_path = str(tmp_path / "missing.csv")
    assert await ParallelLeakageScanner().scan(ctx) == []
    assert all(entry["status"] == ("not_implemented" if entry["rule_id"] == "literature_duplication" else "failed")
               for entry in ctx.metadata["rule_coverage"])
    assert not ctx.metadata["scan_complete"] and not ctx.metadata["coverage_complete"]
