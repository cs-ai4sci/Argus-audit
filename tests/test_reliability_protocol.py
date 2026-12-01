"""Offline protocol preparation tests use invented files and no model outputs."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from argus_experiments.reliability_protocol import (
    ReliabilitySpec, conditions_for_arm, policy_examples, prepare_reliability_experiments,
)


def fixture_spec(root):
    (root / "records.csv").write_text("id,split,sequence,substrate_smiles\na,train,AAA,C\nb,test,BBB,O\n")
    (root / "protocol.md").write_text("Invented task fixture: require exact pair isolation.")
    # Private reference bytes are deliberately invalid JSON and must never be read.
    (root / "private").mkdir()
    (root / "private/labels.json").write_text("PRIVATE_SENTINEL_NOT_VALID_JSON")
    task = {"public_task": {"task_id": "t1", "question": "Audit pair isolation in this fixture.",
        "dataset_path": "records.csv", "artifacts": {"protocol": "protocol.md"},
        "policy": policy_examples()["exact_key"]},
        "provenance": {"source_family": "new_source", "cohort_name": "fixture_new",
            "exposed_to_model": False, "used_for_development": False, "not_used_for_development": True,
            "declared_by": "fixture_author", "provenance_record": "fixture acquisition declaration"},
        "reference": {"status": "author_program", "reference_path": "private/labels.json",
            "prepared_by": "fixture_author", "documentation": "Invented reference provenance; not human gold"}}
    return {"tasks": [task], "development_source_families": ["old_dev"],
        "previously_exposed_source_families": ["old_test"], "repeats": 2,
        "planned_model": {"provider": "planned_provider", "model": "planned_model", "prompt_version": "fixture_v1"}}


def prepare(spec, root, name="prepared", mode="unexposed"):
    return prepare_reliability_experiments(spec, project_root=root, output_dir=root / name, evaluation_mode=mode)


def test_count_math_separates_source_families_and_no_fake_trials():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        spec = fixture_spec(root)
        second = deepcopy(spec["tasks"][0])
        second["public_task"]["task_id"] = "t2"
        spec["tasks"].append(second)
        result = prepare(spec, root)
        assert result["planned_counts"]["attempts_total"] == 2 * 13 * 2
        assert result["planned_counts"]["attempts_by_arm"] == {"deterministic": 4, "single": 16, "structured_single": 16, "full_argus": 16}
        assert result["planned_counts"]["declared_source_family_groups"] == 1
        assert result["planned_counts"]["independent_source_families"] is None
        assert result["scientific_trials_executed"] == result["no_api_calls"] == 0
        assert result["execution_status"] == "prepared_not_executed"
        assert result["scoring_policy"]["completion_is_scientific_success"] is False
        assert result["scoring_policy"]["noncompletion_is_abstention"] is False


def test_exclusive_output_refuses_existing_and_preserves_files():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        spec = fixture_spec(root)
        prepare(spec, root)
        before = (root / "prepared/manifest.json").read_bytes()
        with pytest.raises(FileExistsError):
            prepare(spec, root)
        assert (root / "prepared/manifest.json").read_bytes() == before


@pytest.mark.parametrize("key", ["gold_labels", "expected_verdict", "reference", "verdict"])
def test_public_answer_fields_rejected(key):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        spec = fixture_spec(root)
        spec["tasks"][0]["public_task"][key] = "confirmed"
        with pytest.raises(ValueError):
            prepare(spec, root)
        assert not (root / "prepared").exists()


def test_private_reference_not_copied_or_read_and_alias_rejected():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        spec = fixture_spec(root)
        prepare(spec, root)
        public = (root / "prepared/public_tasks.json").read_text()
        assert "PRIVATE_SENTINEL" not in public
        assert "reference_path" not in public
        private = json.loads((root / "prepared/reference_inventory.json").read_text())
        assert private["tasks"][0]["reference"]["contents_read"] is False
        spec["tasks"][0]["public_task"]["artifacts"]["answers"] = "private/labels.json"
        with pytest.raises(ValueError):
            prepare(spec, root, name="invalid")


@pytest.mark.parametrize("kind", ["exposed", "development", "family_overlap", "existing_v2"])
def test_unexposed_rejects_exposure_and_source_overlap(kind):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        spec = fixture_spec(root)
        provenance = spec["tasks"][0]["provenance"]
        if kind == "exposed":
            provenance["exposed_to_model"] = True
        elif kind == "development":
            provenance.update(used_for_development=True, not_used_for_development=False)
        elif kind == "family_overlap":
            provenance["source_family"] = "old_dev"
        else:
            provenance["cohort_name"] = "real_tasks_v2"
        with pytest.raises(ValueError):
            prepare(spec, root)
        assert not (root / "prepared").exists()


def test_existing_v2_allowed_only_exposed_diagnostic():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        spec = fixture_spec(root)
        spec["tasks"][0]["provenance"].update(cohort_name="real_tasks_v2", exposed_to_model=True)
        result = prepare(spec, root, mode="diagnostic")
        assert result["cohort"]["independent_certification"] is False
        spec["tasks"][0]["provenance"]["exposed_to_model"] = False
        with pytest.raises(ValueError):
            prepare(spec, root, name="invalid", mode="diagnostic")


def test_reference_identity_and_public_symlink_escape_rejected():
    with TemporaryDirectory() as temp:
        parent = Path(temp)
        root = parent / "project"
        root.mkdir()
        spec = fixture_spec(root)
        spec["tasks"][0]["reference"]["reference_path"] = "protocol.md"
        with pytest.raises(ValueError, match="reference file cannot"):
            prepare(spec, root)
        spec["tasks"][0]["reference"]["reference_path"] = "private/labels.json"
        (parent / "outside.csv").write_text("not public")
        (root / "alias.csv").symlink_to(parent / "outside.csv")
        spec["tasks"][0]["public_task"]["dataset_path"] = "alias.csv"
        with pytest.raises(ValueError, match="escapes"):
            prepare(spec, root)


def test_typed_policy_and_documented_reference_status_required():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        spec = fixture_spec(root)
        spec["tasks"][0]["public_task"]["policy"]["criterion"] = "model_generated_numbers"
        with pytest.raises(ValueError):
            ReliabilitySpec.model_validate(spec)
        spec["tasks"][0]["public_task"]["policy"] = policy_examples()["sequence_identity_proxy"]
        spec["tasks"][0]["reference"]["status"] = "independent_human"
        with pytest.raises(ValueError):
            ReliabilitySpec.model_validate(spec)


def test_conditions_use_existing_controller_option_names():
    assert conditions_for_arm("deterministic")[0]["feedback_applicability"].startswith("not_applicable")
    assert {(c["verification_enabled"], c["feedback_enabled"]) for c in conditions_for_arm("full_argus")} == {
        (True, True), (True, False), (False, True), (False, False)}
