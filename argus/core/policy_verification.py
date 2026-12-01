"""Independently recompute explicit audit policies from the original CSV.

This module consumes neither candidate findings, evidence IDs, LLM reasoning nor
experiment reference labels. A clean verdict only concerns the supplied policy.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import io
import math
from pathlib import Path
import re
from typing import Any

from ..models.policy import AuditPolicy
from ..tools.sequence import SequenceAligner


METHOD_VERSION = "argus-operational-policy-verification-v1"
MAX_WITNESSES = 20


def policy_value_missing(value: str | None, unknown_values: list[str] | set[str]) -> bool:
    """Shared missing-value semantics; sentinel matching is case-insensitive."""
    unknown = {str(v).strip().casefold() for v in unknown_values}
    return value is None or not value.strip() or value.strip().casefold() in unknown


def normalize_policy_value(value: str, method: str) -> str:
    """Apply only explicitly supported normalization; never infer a column role."""
    if method == "protein_sequence":
        return "".join(value.split()).upper()
    if method == "doi":
        value = value.strip().lower()
        value = re.sub(r"^https?://(dx\.)?doi\.org/", "", value)
        return re.sub(r"^doi\s*:\s*", "", value).strip()
    if method != "none":
        raise ValueError("Unsupported policy normalization")
    return value


def _insufficient(result: dict[str, Any], reason: str, missing: list[str],
                  kind: str = "input_missing") -> dict[str, Any]:
    result.update(verdict="insufficient", reason=reason, missing_evidence=missing,
                  insufficiency_kind=kind, verification_complete=False, counts_complete=False)
    return result


def _finish_relation(result: dict[str, Any], pair_count: int, affected: set[int]) -> dict[str, Any]:
    result.update(verdict="confirmed" if pair_count else "clean",
                  reason="The supplied operational policy is violated." if pair_count else "No prohibited relation was found within the supplied policy and evaluated boundary.",
                  verification_complete=True, counts_complete=True,
                  pair_count=pair_count, affected_test_count=len(affected),
                  observed_pair_count=pair_count, observed_affected_test_count=len(affected),
                  clean_scope=("implicated_pairs_under_supplied_policy_only" if result["verification_scope"] == "candidate_relation"
                               else "supplied_relation_policy_only"))
    return result


def verify_policy(dataset_path: str | Path, policy: AuditPolicy) -> dict[str, Any]:
    """Check an explicit policy against raw zero-based CSV record positions.

    Exact keys are CSV strings: ``001`` and ``1`` remain different, whitespace
    and case remain different unless the caller explicitly chooses normalization.
    Missing/unknown cells are never matching keys. Relation counts are null when
    incomplete, rather than an invented zero. ``pair_count`` counts violating
    train--test record pairs; ``counts.total_cross_side_pairs`` is their search
    space. At most 20 witnesses are retained, independently of full counts.
    """
    return _verify(dataset_path, policy)


def verify_candidate(dataset_path: str | Path, policy: AuditPolicy,
                     test_row: int, train_rows: list[int]) -> dict[str, Any]:
    """Independently check the implicated original pairs, never a global verdict.

    The complete original byte hash is retained. Unrelated matching records,
    candidate scores and cited evidence IDs cannot authenticate these pairs.
    Readiness policies cannot verify a candidate dependency relation.
    """
    return _verify(dataset_path, policy, (test_row, train_rows))


def verify_candidates(dataset_path: str | Path, policy: AuditPolicy, candidates: dict) -> dict:
    """Verify implicated pairs against one immutable, session-local raw snapshot.

    This avoids reparsing the entire benchmark for every hypothesis. It changes
    neither the scientific predicate nor the original record numbering/hash.
    """
    if not candidates:
        return {}
    try:
        raw=Path(dataset_path).expanduser().resolve().read_bytes()
        table=list(csv.reader(io.StringIO(raw.decode('utf-8-sig'),newline=''),strict=True))
        snapshot={'sha256':hashlib.sha256(raw).hexdigest(),'table':table,
                  'malformed':([i for i,row in enumerate(table[1:]) if len(row)!=len(table[0])] if table else [])}
    except (OSError,UnicodeError,csv.Error):
        # The established single-candidate path records the precise failure.
        return {key:verify_candidate(dataset_path,policy,*value) for key,value in candidates.items()}
    return {key:_verify(dataset_path,policy,value,_snapshot=snapshot) for key,value in candidates.items()}


def _verify(dataset_path: str | Path, policy: AuditPolicy,
            candidate: tuple[int, list[int]] | None = None, _snapshot=None) -> dict[str, Any]:
    if not isinstance(policy, AuditPolicy):
        raise TypeError("policy must be a validated AuditPolicy")
    source = Path(dataset_path).expanduser().resolve()
    result: dict[str, Any] = {
        "method_version": METHOD_VERSION,
        "semantic_scope": "operational_policy_verification_not_free_text_entailment",
        "verification_scope": "candidate_relation" if candidate is not None else "full_policy",
        "policy": policy.model_dump(mode="json"),
        "dataset_path": str(source), "source_dataset_sha256": None,
        "verdict": "insufficient", "reason": "Verification has not completed.",
        "verification_complete": False, "counts_complete": False,
        "pair_count": None, "affected_test_count": None,
        "observed_pair_count": 0, "observed_affected_test_count": 0,
        "counts": {"total_records": None, "train_records": 0, "test_records": 0,
                   "ignored_records": 0, "unknown_split_records": 0,
                   "total_cross_side_pairs": None, "compared_pairs": 0,
                   "comparisons_attempted": 0, "missing_value_records": 0},
        "witnesses": [], "witness_limit": MAX_WITNESSES,
        "row_indexing": "zero-based original CSV data row positions; header excluded",
        "missing_evidence": [], "insufficiency_kind": None,
        "limitations": ["Verifies only the caller-supplied operational relation or readiness policy.",
                        "Does not establish that the policy is scientifically appropriate or that free-text conclusions are entailed.",
                        "Does not certify other dependency types or the entire benchmark as leakage-free."],
    }
    try:
        if _snapshot is None:
            raw = source.read_bytes()
            result["source_dataset_sha256"] = hashlib.sha256(raw).hexdigest()
            table = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True))
        else:
            result["source_dataset_sha256"] = _snapshot['sha256']
            table = _snapshot['table']
    except (OSError, UnicodeError, csv.Error) as exc:
        return _insufficient(result, "The supplied dataset could not be read as a UTF-8 CSV.",
                             [f"Readable CSV dataset ({type(exc).__name__})."], "execution_blocked")
    if not table or not table[0]:
        return _insufficient(result, "The dataset has no CSV header.", ["Original dataset fields and records."])
    header, data = table[0], table[1:]
    result["counts"]["total_records"] = len(data)
    if len(set(header)) != len(header):
        return _insufficient(result, "Duplicate CSV column names make raw-column binding ambiguous.",
                             ["Unique original CSV column names."], "conflicting_evidence")
    malformed = _snapshot['malformed'] if _snapshot is not None else [i for i, row in enumerate(data) if len(row) != len(header)]
    if malformed:
        result["invalid_record_indices"] = malformed[:MAX_WITNESSES]
        return _insufficient(result, "Some CSV rows have a different field count from the header.",
                             ["Unambiguous original CSV records."], "conflicting_evidence")
    absent = [c for c in policy.columns if c not in header]
    if policy.split_column not in header:
        absent.append(policy.split_column)
    if absent:
        result["absent_columns"] = list(dict.fromkeys(absent))
        return _insufficient(result, "Required raw columns or the original split boundary are absent.",
                             [f"Original column: {c}" for c in dict.fromkeys(absent)])
    selected = list(range(len(data)))
    if candidate is not None:
        test_row, train_rows = candidate
        if (type(test_row) is not int or not isinstance(train_rows, list) or not train_rows
                or any(type(i) is not int for i in train_rows)
                or any(i < 0 or i >= len(data) for i in [test_row, *train_rows])):
            return _insufficient(result, "Candidate pairs require valid original integer row positions and at least one implicated train record.",
                                 ["Original candidate test row and implicated train row positions."], "conflicting_evidence")
        train_rows = sorted(set(train_rows))
        result["candidate"] = {"test_row_index": test_row, "train_row_indices": train_rows}
        if policy.criterion == "required_fields":
            return _insufficient(result, "A field-readiness policy does not define a candidate dependency relation.",
                                 ["An explicit relation policy for candidate verification."], "conflicting_evidence")
        selected = sorted({test_row, *train_rows})
    rows = {i:dict(zip(header,data[i])) for i in selected}
    train_values, test_values, ignored_values = map(set, (policy.train_values, policy.test_values, policy.ignored_split_values))
    train, test, ignored, invalid = [], [], [], []
    for i in selected:
        row = rows[i]
        label = row[policy.split_column]
        if label in train_values:
            train.append(i)
        elif label in test_values:
            test.append(i)
        elif label in ignored_values:
            ignored.append(i)
        else:
            invalid.append(i)
    result["counts"].update(train_records=len(train), test_records=len(test), ignored_records=len(ignored),
                            unknown_split_records=len(invalid), total_cross_side_pairs=len(train) * len(test))
    if invalid:
        result["invalid_split_row_indices"] = invalid[:MAX_WITNESSES]
        return _insufficient(result, "Unrecognized or missing original split labels prevent a verified boundary.",
                             ["Explicit policy binding for every observed split label."], "conflicting_evidence")
    if candidate is not None and (test != [test_row] or set(train) != set(train_rows)):
        return _insufficient(result, "Implicated candidate rows do not have the required original train/test memberships.",
                             ["Candidate test record on the declared evaluation side and all implicated train records on the exposure side."],
                             "conflicting_evidence")
    if not train or not test:
        return _insufficient(result, "The supplied boundary does not contain both exposure and evaluation records.",
                             ["At least one original record on each declared train/test side."])
    unknown = {str(v).strip().casefold() for v in policy.unknown_values}
    active = sorted(train + test)
    values: dict[int, tuple[str, ...]] = {}
    missing_rows = []
    for i in active:
        raw_values = [rows[i][c] for c in policy.columns]
        normalized = tuple(normalize_policy_value(v, policy.normalization) for v in raw_values)
        if any(policy_value_missing(v, unknown) for v in (*raw_values, *normalized)):
            missing_rows.append(i)
        else:
            values[i] = normalized
    result["counts"]["missing_value_records"] = len(missing_rows)
    if missing_rows:
        result["missing_value_row_indices"] = missing_rows[:MAX_WITNESSES]
        return _insufficient(result, "Missing or unknown policy-field values cannot establish equality or completeness.",
                             ["Known nonmissing values for each policy column on both evaluated sides."])

    if policy.criterion == "required_fields":
        result.update(verdict="clean", reason="Required fields are present and nonmissing on both declared sides.",
                      verification_complete=True, counts_complete=True,
                      clean_scope="required_fields_readiness_only")
        result["counts"]["verified_readiness_records"] = len(active)
        return result

    if policy.criterion == "exact_key_exclusivity":
        train_groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
        test_groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
        for i in train:
            train_groups[values[i]].append(i)
        for i in test:
            test_groups[values[i]].append(i)
        shared_keys = sorted(train_groups.keys() & test_groups.keys())
        pair_count = sum(len(train_groups[key]) * len(test_groups[key]) for key in shared_keys)
        affected = {i for key in shared_keys for i in test_groups[key]}
        result["counts"].update(exposure_unique_keys=len(train_groups), evaluation_unique_keys=len(test_groups),
                                overlapping_keys=len(shared_keys), exact_key_records_compared=len(active))
        for key in shared_keys:
            for test_row in test_groups[key]:
                for train_row in train_groups[key]:
                    if len(result["witnesses"]) >= MAX_WITNESSES:
                        break
                    result["witnesses"].append({"train_row_index": train_row, "test_row_index": test_row,
                                                "comparison_key": list(key), "normalization": policy.normalization})
                if len(result["witnesses"]) >= MAX_WITNESSES:
                    break
            if len(result["witnesses"]) >= MAX_WITNESSES:
                break
        return _finish_relation(result, pair_count, affected)

    total_pairs = len(train) * len(test)
    if total_pairs > policy.max_pair_comparisons:
        return _insufficient(result, "All-pair sequence verification exceeds the explicit comparison budget.",
                             [f"Budget for {total_pairs} cross-side comparisons; policy limit is {policy.max_pair_comparisons}."],
                             "execution_blocked")
    invalid_sequences = [i for i in active if re.fullmatch(r"[A-Za-z]+", values[i][0]) is None]
    if invalid_sequences:
        result["invalid_sequence_row_indices"] = invalid_sequences[:MAX_WITNESSES]
        return _insufficient(result, "Sequence fields contain non-letter symbols after the declared normalization.",
                             ["Valid protein sequence strings; whitespace removal must be explicitly authorized by policy."],
                             "conflicting_evidence")
    aligner = SequenceAligner(identity_threshold=policy.identity_threshold, coverage_threshold=policy.coverage_threshold)
    result["alignment_method"] = "biopython_global"
    result["alignment_scope"] = "Every original train-test record pair; existing SequenceAligner uses case-insensitive global alignment and its unrounded identity/coverage when available (legacy measurements retain their reported precision)."
    pair_count, affected = 0, set()
    for test_row in test:
        for train_row in train:
            result["counts"]["comparisons_attempted"] += 1
            try:
                measurement = aligner.compute_identity(values[train_row][0], values[test_row][0])
            except Exception as exc:
                result.update(observed_pair_count=pair_count, observed_affected_test_count=len(affected))
                return _insufficient(result, "An independent sequence alignment failed.",
                                     [f"Successful Biopython alignment ({type(exc).__name__})."], "execution_blocked")
            identity = measurement.get("identity_exact", measurement.get("identity"))
            coverage = measurement.get("coverage_exact", measurement.get("coverage"))
            if (measurement.get("method") != "biopython_global" or measurement.get("aligned") is not True
                    or any(type(v) not in {int, float} or not math.isfinite(v) or not 0 <= v <= 1 for v in (identity, coverage))):
                result.update(observed_pair_count=pair_count, observed_affected_test_count=len(affected),
                              rejected_alignment_method=measurement.get("method", "unreported"))
                return _insufficient(result, "No valid alignment-based identity measurement is available; approximate fallback is not homology evidence.",
                                     ["Biopython global identity and coverage for every pair."], "execution_blocked")
            result["counts"]["compared_pairs"] += 1
            if identity >= policy.identity_threshold and coverage >= policy.coverage_threshold:
                pair_count += 1
                affected.add(test_row)
                if len(result["witnesses"]) < MAX_WITNESSES:
                    result["witnesses"].append({"train_row_index": train_row, "test_row_index": test_row,
                                                "identity": identity, "coverage": coverage,
                                                "method": measurement["method"]})
    return _finish_relation(result, pair_count, affected)
