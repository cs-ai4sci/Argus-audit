"""Gold-label oracle and deterministic leakage rules."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from .schemas import Evidence, GoldLeakage, LEAKAGE_SEVERITY


RuleSpec = tuple[str, str, tuple[str, ...], str, float]


RULES: list[RuleSpec] = [
    (
        "L1_exact_duplicate",
        "same_record_signature",
        (
            "enzyme_id",
            "substrate_id",
            "reaction_id",
            "assay_id",
            "source_doi",
            "label_pipeline_id",
            "kcat_value",
            "km_value",
        ),
        "Exact duplicate across train/test after ignoring record_id and split.",
        1.0,
    ),
    (
        "L2_near_duplicate_entity",
        "same_enzyme_substrate_pair",
        ("enzyme_id", "substrate_id"),
        "Same canonical enzyme and substrate appear across train/test.",
        0.78,
    ),
    (
        "L3_homology",
        "same_sequence_cluster",
        ("sequence_cluster",),
        "Train/test records share a sequence cluster.",
        0.82,
    ),
    (
        "L4_experimental_campaign",
        "same_campaign",
        ("campaign_id",),
        "Train/test records share a literature-source/enzyme/assay campaign.",
        0.88,
    ),
    (
        "L5_label_construction",
        "same_label_pipeline",
        ("label_pipeline_id",),
        "Train/test labels were constructed by the same label pipeline.",
        0.66,
    ),
    (
        "L6_assay_context",
        "same_assay_context",
        ("assay_id",),
        "Train/test records share an assay context.",
        0.58,
    ),
    (
        "L7_literature_source",
        "same_source",
        ("source_doi",),
        "Train/test records originate from the same paper/source.",
        0.62,
    ),
]


def build_gold_leakage(
    df: pd.DataFrame,
    split_col: str = "split",
    max_train_matches_per_test_type: int = 3,
    leakage_types: Iterable[str] | None = None,
) -> list[GoldLeakage]:
    """Build deterministic pair-level gold leakage annotations.

    The cap makes the benchmark annotation representative rather than
    exhaustively quadratic. Auditors use the same cap for fair pair-level
    evaluation, while repair evaluation can change it to estimate residual risk.
    """

    enabled = set(leakage_types) if leakage_types else None
    train_df = df[df[split_col] == "train"].copy()
    test_df = df[df[split_col] == "test"].copy()

    gold: list[GoldLeakage] = []
    for leakage_type, subtype, fields, _description, severity in RULES:
        if enabled is not None and leakage_type not in enabled:
            continue
        missing = [field for field in fields if field not in df.columns]
        if missing:
            continue
        gold.extend(
            _rule_pairs(
                train_df=train_df,
                test_df=test_df,
                leakage_type=leakage_type,
                subtype=subtype,
                fields=fields,
                severity=severity,
                max_train_matches_per_test_type=max_train_matches_per_test_type,
            )
        )
    return _deduplicate_gold(gold)


def _rule_pairs(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    leakage_type: str,
    subtype: str,
    fields: tuple[str, ...],
    severity: float,
    max_train_matches_per_test_type: int,
) -> list[GoldLeakage]:
    by_key: dict[tuple[str, ...], list[pd.Series]] = {}
    for _, train_row in train_df.iterrows():
        key = _row_key(train_row, fields)
        if not _valid_key(key):
            continue
        by_key.setdefault(key, []).append(train_row)

    findings: list[GoldLeakage] = []
    for _, test_row in test_df.iterrows():
        key = _row_key(test_row, fields)
        if not _valid_key(key):
            continue
        matches = by_key.get(key, [])
        for train_row in matches[:max_train_matches_per_test_type]:
            findings.append(
                GoldLeakage(
                    test_record_id=str(test_row["record_id"]),
                    train_record_id=str(train_row["record_id"]),
                    leakage_type=leakage_type,
                    leakage_subtype=subtype,
                    evidence=[
                        Evidence(
                            field=field,
                            test_value=str(test_row[field]),
                            train_value=str(train_row[field]),
                            relation="same",
                            score=1.0,
                        )
                        for field in fields
                    ],
                    severity=severity,
                )
            )
    return findings


def _row_key(row: pd.Series, fields: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(str(row.get(field, "")).strip().lower() for field in fields)


def _valid_key(key: tuple[str, ...]) -> bool:
    return all(value not in {"", "nan", "none"} for value in key)


def _deduplicate_gold(gold: list[GoldLeakage]) -> list[GoldLeakage]:
    out: dict[tuple[str, str, str], GoldLeakage] = {}
    for item in gold:
        out[item.key.as_tuple()] = item
    return list(out.values())

