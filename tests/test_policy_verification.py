"""Independent operational policy checks; no model calls or reference labels."""
import csv
import hashlib
import json

import pytest

from argus.core.policy_verification import verify_candidate, verify_policy
from argus.models.policy import AuditPolicy


def policy(columns=None, **kwargs):
    return AuditPolicy(policy_id="explicit-test-contract", generalization_target="caller-specified holdout",
                       policy_source="explicit test fixture specification", columns=columns or ["sequence"],
                       criterion=kwargs.pop("criterion", "exact_key_exclusivity"), **kwargs)


def dataset(tmp_path, rows, columns=("sequence", "substrate", "split")):
    path = tmp_path / "original.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    return path


def test_same_sequence_is_policy_violation_but_distinct_pair_is_allowed(tmp_path):
    path = dataset(tmp_path, [("MKTAA", "CC", "train"), ("MKTAA", "CCC", "test")])
    sequence = verify_policy(path, policy())
    pair = verify_policy(path, policy(["sequence", "substrate"]))
    assert sequence["verdict"] == "confirmed" and sequence["pair_count"] == 1
    assert sequence["affected_test_count"] == 1
    assert pair["verdict"] == "clean" and pair["pair_count"] == 0
    assert pair["clean_scope"] == "supplied_relation_policy_only"
    assert sequence["semantic_scope"] == "operational_policy_verification_not_free_text_entailment"


def test_exact_keys_preserve_raw_strings_leading_zero_case_and_whitespace(tmp_path):
    path = dataset(tmp_path, [("001", "CC", "train"), ("1", "CC", "test")])
    assert verify_policy(path, policy())["verdict"] == "clean"
    path = dataset(tmp_path, [(" aA ", "CC", "train"), ("AA", "CC", "test")])
    assert verify_policy(path, policy())["verdict"] == "clean"
    normalized = verify_policy(path, policy(normalization="protein_sequence"))
    assert normalized["verdict"] == "confirmed"
    assert normalized["witnesses"][0]["comparison_key"] == ["AA"]


def test_explicit_doi_normalization_and_unknown_sentinels(tmp_path):
    path = dataset(tmp_path, [("https://doi.org/10.1/ABC", "CC", "train"), ("doi:10.1/abc", "CC", "test")])
    assert verify_policy(path, policy())["verdict"] == "clean"
    assert verify_policy(path, policy(normalization="doi"))["verdict"] == "confirmed"
    for missing in ("unknown", "SOURCE_UNKNOWN", "", "None", " "):
        path = dataset(tmp_path, [(missing, "CC", "train"), (missing, "CC", "test")])
        result = verify_policy(path, policy())
        assert result["verdict"] == "insufficient"
        assert result["pair_count"] is None and result["affected_test_count"] is None
        assert not result["witnesses"]


def test_missing_columns_and_split_boundary_abstain(tmp_path):
    path = dataset(tmp_path, [("MKT", "CC", "train"), ("MKT", "CC", "test")])
    missing = verify_policy(path, policy(["original_publication"]))
    assert missing["verdict"] == "insufficient" and missing["absent_columns"] == ["original_publication"]
    path = dataset(tmp_path, [("MKT", "CC"), ("MKT", "CC")], columns=("sequence", "substrate"))
    result = verify_policy(path, policy())
    assert result["verdict"] == "insufficient" and "split" in result["absent_columns"]


@pytest.mark.parametrize("bad_label", ["", "dev", "TRAIN", "unknown"])
def test_invalid_split_labels_never_become_clean_or_ignored(tmp_path, bad_label):
    path = dataset(tmp_path, [("AAA", "CC", "train"), ("BBB", "CC", "test"), ("CCC", "CC", bad_label)])
    result = verify_policy(path, policy())
    assert result["verdict"] == "insufficient"
    assert result["counts"]["unknown_split_records"] == 1
    assert result["insufficiency_kind"] == "conflicting_evidence"


def test_explicit_noncanonical_labels_bind_original_values_without_mutation(tmp_path):
    path = dataset(tmp_path, [("AAA", "CC", "training"), ("BBB", "CC", "heldout"), ("", "", "unused")])
    before = path.read_bytes()
    result = verify_policy(path, policy(train_values=["training"], test_values=["heldout"], ignored_split_values=["unused"]))
    assert result["verdict"] == "clean"
    assert result["counts"]["ignored_records"] == 1
    assert path.read_bytes() == before
    assert result["source_dataset_sha256"] == hashlib.sha256(before).hexdigest()


def test_required_fields_reports_scoped_readiness_and_missing_cell_abstains(tmp_path):
    path = dataset(tmp_path, [("AAA", "CC", "train"), ("BBB", "CC", "test")])
    result = verify_policy(path, policy(["substrate"], criterion="required_fields"))
    assert result["verdict"] == "clean"
    assert result["clean_scope"] == "required_fields_readiness_only"
    assert result["pair_count"] is None and result["affected_test_count"] is None
    path = dataset(tmp_path, [("AAA", "CC", "train"), ("BBB", "", "test")])
    assert verify_policy(path, policy(["substrate"], criterion="required_fields"))["verdict"] == "insufficient"


def test_full_exact_counts_are_independent_of_witness_limit(tmp_path):
    path = dataset(tmp_path, [("AAAA", "CC", "train")] * 5 + [("AAAA", "CC", "test")] * 30)
    result = verify_policy(path, policy())
    assert result["pair_count"] == 150
    assert result["affected_test_count"] == 30
    assert result["counts"]["total_cross_side_pairs"] == 150
    assert len(result["witnesses"]) == 20
    assert result["counts_complete"] and result["verification_complete"]
    assert all(0 <= w["train_row_index"] < 5 and 5 <= w["test_row_index"] < 35 for w in result["witnesses"])


def test_original_records_override_unrelated_candidate_or_citation_claims(tmp_path):
    path = dataset(tmp_path, [("AAAA", "CC", "train"), ("CCCC", "CC", "test")])
    unrelated_claim = {"verdict": "confirmed", "evidence_ids": ["E1234"], "reasoning": "Sequences are identical"}
    assert verify_policy(path, policy())["verdict"] == "clean"
    with pytest.raises(TypeError):
        verify_policy(path, policy(), evidence=unrelated_claim)


def test_homology_checks_all_original_pairs_with_alignment_measurements(tmp_path):
    from Bio.Align import PairwiseAligner  # Missing scientific dependency must fail this regression, not skip it.
    assert PairwiseAligner
    path = dataset(tmp_path, [("AAAA", "CC", "train"), ("CCCC", "CC", "train"),
                              ("AAAT", "CC", "test"), ("GGGG", "CC", "test")])
    before = path.read_bytes()
    result = verify_policy(path, policy(criterion="sequence_identity_exclusivity", identity_threshold=0.7, coverage_threshold=1.0))
    assert result["verdict"] == "confirmed"
    assert result["pair_count"] == 1 and result["affected_test_count"] == 1
    assert result["counts"]["compared_pairs"] == 4
    assert result["witnesses"][0]["identity"] == 0.75
    assert result["witnesses"][0]["method"] == "biopython_global"
    assert path.read_bytes() == before
    json.dumps(result, allow_nan=False)


def test_sequence_pair_budget_abstains_before_computation(tmp_path, monkeypatch):
    path = dataset(tmp_path, [("AAAA", "CC", "train"), ("CCCC", "CC", "train"), ("AAAT", "CC", "test")])
    def forbidden(*args, **kwargs):
        raise AssertionError("Budget must be checked before alignment")
    monkeypatch.setattr("argus.core.policy_verification.SequenceAligner.compute_identity", forbidden)
    result = verify_policy(path, policy(criterion="sequence_identity_exclusivity", max_pair_comparisons=1))
    assert result["verdict"] == "insufficient" and result["insufficiency_kind"] == "execution_blocked"
    assert result["pair_count"] is None and result["counts"]["comparisons_attempted"] == 0
    assert result["counts"]["total_cross_side_pairs"] == 2


def test_kmer_or_unreported_fallback_cannot_certify_homology(tmp_path, monkeypatch):
    path = dataset(tmp_path, [("AAAA", "CC", "train"), ("AAAA", "CC", "test")])
    for method in ("k-mer", None):
        monkeypatch.setattr("argus.core.policy_verification.SequenceAligner.compute_identity",
                            lambda *args, **kwargs: {"identity": 1.0, "coverage": 1.0, "aligned": True, "method": method})
        result = verify_policy(path, policy(criterion="sequence_identity_exclusivity"))
        assert result["verdict"] == "insufficient" and not result["verification_complete"]
        assert result["pair_count"] is None and result["observed_pair_count"] == 0


def test_ambiguous_csv_header_and_row_shape_abstain(tmp_path):
    path = tmp_path / "ambiguous.csv"
    for content in ("sequence,sequence,split\nAAAA,CCCC,train\n", "sequence,split\nAAAA,train,extra\n"):
        path.write_text(content)
        result = verify_policy(path, policy())
        assert result["verdict"] == "insufficient"
        assert result["insufficiency_kind"] == "conflicting_evidence"


def test_candidate_pairs_cannot_borrow_an_unrelated_global_violation(tmp_path):
    path = dataset(tmp_path, [("AAAA", "CC", "train"), ("CCCC", "CC", "train"), ("AAAA", "CC", "test")])
    assert verify_policy(path, policy())["verdict"] == "confirmed"
    candidate = verify_candidate(path, policy(), test_row=2, train_rows=[1])
    assert candidate["verdict"] == "clean" and candidate["pair_count"] == 0
    assert candidate["verification_scope"] == "candidate_relation"
    assert candidate["clean_scope"] == "implicated_pairs_under_supplied_policy_only"
    assert candidate["source_dataset_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert verify_candidate(path, policy(), test_row=2, train_rows=[0, 1])["pair_count"] == 1


def test_candidate_pair_policy_rejects_same_sequence_different_substrate(tmp_path):
    path = dataset(tmp_path, [("AAAA", "CC", "train"), ("AAAA", "CCC", "test")])
    assert verify_candidate(path, policy(), 1, [0])["verdict"] == "confirmed"
    assert verify_candidate(path, policy(["sequence", "substrate"]), 1, [0])["verdict"] == "clean"


@pytest.mark.parametrize("test_row,train_rows", [(0, [1]), (1, []), (1, [5]), (4, [0]), (True, [0]), (1, [False]), (1, [1])])
def test_invalid_candidate_rows_and_memberships_abstain(tmp_path, test_row, train_rows):
    path = dataset(tmp_path, [("AAAA", "CC", "train"), ("AAAA", "CC", "test")])
    result = verify_candidate(path, policy(), test_row, train_rows)
    assert result["verdict"] == "insufficient"
    assert result["pair_count"] is None


def test_candidate_unknown_values_and_readiness_do_not_confirm_a_relation(tmp_path):
    path = dataset(tmp_path, [("unknown", "CC", "train"), ("unknown", "CC", "test")])
    assert verify_candidate(path, policy(), 1, [0])["verdict"] == "insufficient"
    result = verify_candidate(path, policy(["substrate"], criterion="required_fields"), 1, [0])
    assert result["verdict"] == "insufficient"


def test_candidate_homology_uses_selected_original_pairs_only(tmp_path):
    path = dataset(tmp_path, [("AAAA", "CC", "train"), ("CCCC", "CC", "train"), ("AAAT", "CC", "test")])
    contract = policy(criterion="sequence_identity_exclusivity")
    confirmed = verify_candidate(path, contract, 2, [0])
    assert confirmed["verdict"] == "confirmed" and confirmed["counts"]["compared_pairs"] == 1
    assert confirmed["witnesses"][0]["train_row_index"] == 0
    assert verify_candidate(path, contract, 2, [1])["verdict"] == "clean"


def test_homology_threshold_uses_unrounded_alignment_identity(tmp_path):
    import pandas as pd
    path=tmp_path/'precision.csv'
    pd.DataFrame({'sequence':['AAA','AAT'],'split':['train','test']}).to_csv(path,index=False)
    threshold_policy=AuditPolicy(policy_id='precision',generalization_target='sequence threshold',
        policy_source='test fixture',criterion='sequence_identity_exclusivity',columns=['sequence'],
        identity_threshold=0.66669,coverage_threshold=1.0)
    result=verify_policy(path,threshold_policy)
    assert result['verdict']=='clean'  # exact 2/3 < threshold; rounded .6667 would be a false positive


def test_batched_candidates_preserve_single_pair_results_and_read_one_snapshot(tmp_path,monkeypatch):
    from argus.core.policy_verification import verify_candidates
    from pathlib import Path
    path=dataset(tmp_path,[('AAA','A','train'),('AAA','B','test'),('AAA','A','test')])
    selected={'different_pair':(1,[0]),'same_pair':(2,[0])}
    expected={key:verify_candidate(path,policy(['sequence','substrate']),*rows) for key,rows in selected.items()}
    original=Path.read_bytes;reads=[]
    def observed(source):
        reads.append(source)
        return original(source)
    monkeypatch.setattr(Path,'read_bytes',observed)
    actual=verify_candidates(path,policy(['sequence','substrate']),selected)
    assert actual==expected and len(reads)==1


def test_sequence_clustering_threshold_uses_unrounded_identity():
    from argus.tools.sequence import SequenceAligner
    assert not SequenceAligner(identity_threshold=0.66669,coverage_threshold=1.0).is_homologous('AAA','AAT')


def test_split_membership_cannot_make_exclusivity_a_tautology():
    with pytest.raises(ValueError,match='split-membership'):
        policy(['sequence','split'])
