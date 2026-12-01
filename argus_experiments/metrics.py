"""Evaluation metrics for detection and repair experiments."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import pandas as pd

from .schemas import AuditFinding, DetectionMetrics, GoldLeakage, LEAKAGE_TYPES


def evaluate_detection(
    auditor: str,
    findings: Iterable[AuditFinding],
    gold: Iterable[GoldLeakage],
) -> tuple[DetectionMetrics, pd.DataFrame]:
    pred_list = list(findings)
    gold_list = list(gold)
    pred_keys = {item.key.as_tuple() for item in pred_list}
    gold_keys = {item.key.as_tuple() for item in gold_list}

    tp = len(pred_keys & gold_keys)
    fp = len(pred_keys - gold_keys)
    fn = len(gold_keys - pred_keys)

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)

    pred_tests = {item.test_record_id for item in pred_list}
    gold_tests = {item.test_record_id for item in gold_list}

    summary = DetectionMetrics(
        auditor=auditor,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        predicted_pairs=len(pred_keys),
        gold_pairs=len(gold_keys),
        predicted_affected_tests=len(pred_tests),
        gold_affected_tests=len(gold_tests),
        affected_test_recall=_safe_div(len(pred_tests & gold_tests), len(gold_tests)),
    )

    by_type_rows = []
    pred_by_type = _keys_by_type(pred_keys)
    gold_by_type = _keys_by_type(gold_keys)
    for leakage_type in LEAKAGE_TYPES:
        p = pred_by_type.get(leakage_type, set())
        g = gold_by_type.get(leakage_type, set())
        type_tp = len(p & g)
        type_fp = len(p - g)
        type_fn = len(g - p)
        type_precision = _safe_div(type_tp, type_tp + type_fp)
        type_recall = _safe_div(type_tp, type_tp + type_fn)
        type_f1 = _safe_div(2 * type_precision * type_recall, type_precision + type_recall)
        by_type_rows.append(
            {
                "auditor": auditor,
                "leakage_type": leakage_type,
                "tp": type_tp,
                "fp": type_fp,
                "fn": type_fn,
                "precision": type_precision,
                "recall": type_recall,
                "f1": type_f1,
                "predicted_pairs": len(p),
                "gold_pairs": len(g),
            }
        )

    return summary, pd.DataFrame(by_type_rows)


def evaluate_all(
    predictions: dict[str, list[AuditFinding]],
    gold: Iterable[GoldLeakage],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries = []
    by_type = []
    for auditor, findings in predictions.items():
        summary, type_df = evaluate_detection(auditor, findings, gold)
        summaries.append(summary.to_dict())
        by_type.append(type_df)
    return pd.DataFrame(summaries), pd.concat(by_type, ignore_index=True)


def _keys_by_type(keys: set[tuple[str, str, str]]) -> dict[str, set[tuple[str, str, str]]]:
    out: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    for key in keys:
        out[key[2]].add(key)
    return out


def _safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return round(float(numerator) / float(denominator), 6)

