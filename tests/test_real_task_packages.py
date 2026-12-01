"""Real cohort provenance, label separation, reserved-test and checker tests."""
import ast
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

PROJECT=Path(__file__).resolve().parents[1]
SCRIPTS=PROJECT/"experiments/agent_comparison"
pytestmark = pytest.mark.historical_integration
if not SCRIPTS.is_dir():
    pytest.skip(
        "Historical real-task integration requires the external "
        "experiments/agent_comparison helpers; they are not bundled in the source package.",
        allow_module_level=True,
    )


def load_module(name,filename):
    spec=importlib.util.spec_from_file_location(name,SCRIPTS/filename)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


verify=load_module("real_task_verification","verify_real_tasks.py")
loader=load_module("real_task_loading","real_task_loader.py")


@pytest.fixture(scope="module")
def cohort():
    path=PROJECT/"outputs/agent_comparison/real_tasks_v2"
    if not (path/"public_snapshot.json").exists():pytest.skip("Local real-data task cohort is not built")
    return path


@pytest.fixture(scope="module")
def verification(cohort):
    return verify.verify(cohort)


def test_full_cohort_provenance_and_reference_agreement(verification):
    assert verification["tasks"]==24
    assert verification["native_value_and_source_checks_passed"]
    assert verification["reference_recomputed_without_argus"]
    assert verification["public_input_label_separation_passed"]


def test_selected_entities_sources_and_release_families_do_not_cross_splits(verification):
    assert verification["development_tasks"]==6 and verification["reserved_test_tasks"]==18
    for key in ("exact_sequence_overlap","accession_overlap","primary_table_overlap","benchmark_release_family_overlap"):
        assert verification[key]==0
    assert verification["held_out_benchmark_release_groups"]==3


def test_reference_checker_is_not_the_system_under_test():
    tree=ast.parse((SCRIPTS/"verify_real_tasks.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):
            assert all(not a.name.startswith("argus") for a in node.names)
        if isinstance(node,ast.ImportFrom):
            assert not (node.module or "").startswith(("argus","build_real_tasks"))


def test_development_loader_exposes_only_public_inputs(cohort):
    partitions=json.loads((cohort/"split_manifest.json").read_text())["tasks"]
    cid=next(x["id"] for x in partitions if x["partition"]=="development")
    task=loader.load_task(cohort,cid)
    assert task["question"] and Path(task["dataset_path"]).is_file()
    for path in task["artifacts"].values():assert Path(path).is_relative_to(cohort/"public")
    assert "provisional_verdict" not in json.dumps(task)


def test_reserved_tests_cannot_be_used_for_model_tuning(cohort):
    partitions=json.loads((cohort/"split_manifest.json").read_text())["tasks"]
    cid=next(x["id"] for x in partitions if x["partition"]=="test")
    with pytest.raises(PermissionError):loader.load_task(cohort,cid)
    with pytest.raises(PermissionError):loader.load_task(cohort,cid,for_formal=True)


def test_empty_review_forms_are_not_independent_annotation(verification):
    assert not verification["review"]["two_distinct_complete_reviews"]
    assert not verification["review"]["adjudication_complete"]
    assert not verification["formal_test_ready"]


def test_review_gate_rejects_same_identity_for_both_reviews(tmp_path):
    review=tmp_path/"review";review.mkdir()
    fields=["id","reviewer_id","verdict","evidence_locations","scope_valid"]
    for n in (1,2):
        with (review/f"blind_review_{n}.csv").open("w") as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            writer.writerow(dict(id="one",reviewer_id="same_reviewer",verdict="clean",evidence_locations="article page 3",scope_valid="yes"))
    (review/"adjudication.json").write_text(json.dumps({"status":"completed","adjudicator":"third", "tasks":[{"id":"one","final_verdict":"clean","evidence_locations":"article"}]}))
    result=verify.review_gate(tmp_path,{"one"})
    assert not result["two_distinct_complete_reviews"] and result["adjudication_complete"]


def test_loader_rejects_modified_or_private_input_path(tmp_path):
    public=tmp_path/"public";public.mkdir()
    (public/"records.csv").write_text("sequence\nAAAA\n")
    (public/"question.md").write_text("Audit scoped data")
    (public/"source.txt").write_text("primary material")
    manifest={"id":"one","dataset_path":"records.csv","question_path":"question.md","artifacts":{"source":"source.txt"},"evaluation_track":"released_materials"}
    (public/"tasks.jsonl").write_text(json.dumps(manifest)+"\n")
    (tmp_path/"split_manifest.json").write_text(json.dumps({"tasks":[{"id":"one","partition":"development"}]}))
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in public.iterdir()}
    (tmp_path/"public_snapshot.json").write_text(json.dumps({"files":files}))
    assert loader.load_task(tmp_path,"one")["id"]=="one"
    (public/"source.txt").write_text("changed")
    with pytest.raises(ValueError,match="changed"):loader.load_task(tmp_path,"one")
    manifest["artifacts"]["source"]="../private.json"
    (tmp_path/"private.json").write_text("reference")
    (public/"tasks.jsonl").write_text(json.dumps(manifest)+"\n")
    with pytest.raises(ValueError,match="manifest changed"):loader.load_task(tmp_path,"one")
    files["tasks.jsonl"]=hashlib.sha256((public/"tasks.jsonl").read_bytes()).hexdigest()
    (tmp_path/"public_snapshot.json").write_text(json.dumps({"files":files}))
    with pytest.raises(ValueError,match="escapes"):loader.load_task(tmp_path,"one")


def test_minimal_operational_verifier_does_not_confuse_sequence_and_pair_constraints(tmp_path):
    rows=[{"sequence":"AAAA","smiles":"C","release_file":"train.csv"},
          {"sequence":"AAAA","smiles":"O","release_file":"test.csv"}]
    inventory={"membership":{"audit_side_by_release_file":{"train.csv":"train","test.csv":"test"}}}
    annotation={"criterion":{"type":"exact_key_exclusivity","columns":["sequence","smiles"]},"policy_origin":"published_pair_exclusivity_minimum_invariant"}
    verdict,_=verify.recompute_reference(tmp_path,{},annotation,rows,inventory,{})
    assert verdict=="clean"
    annotation["criterion"]["columns"]=["sequence"]
    verdict,_=verify.recompute_reference(tmp_path,{},annotation,rows,inventory,{})
    assert verdict=="confirmed"
