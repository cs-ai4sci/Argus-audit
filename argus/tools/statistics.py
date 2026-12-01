"""
Statistical tools for risk scoring, split evaluation, and bootstrap analysis.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)


class RiskScorer:
    """
    Compute multi-level risk scores for leakage findings.
    """

    def __init__(
        self,
        high_threshold: float = 0.7,
        medium_threshold: float = 0.3,
    ) -> None:
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold

    def score_finding(
        self,
        leakage_type: str,
        evidence_strength: float,
        path_length: int,
        entity_confidence: float,
    ) -> dict[str, Any]:
        """
        Score a single leakage finding.
        0-1 scale, combining evidence strength, path proximity, and entity confidence.
        """
        # Base risk by leakage type
        type_weights = {
            "L1_exact_duplicate": 1.0,
            "L2_near_duplicate": 0.9,
            "L3_homology": 0.75,
            "L4_campaign": 0.85,
            "L5_label": 0.95,
            "L6_assay": 0.6,
            "L7_literature": 0.55,
        }
        base = type_weights.get(leakage_type, 0.5)

        # Path proximity: shorter path → higher risk
        path_factor = max(0.3, 1.0 - 0.2 * (path_length - 1))

        # Weighted combination
        score = (0.4 * base + 0.35 * evidence_strength + 0.15 * path_factor + 0.1 * entity_confidence)
        score = min(max(score, 0.0), 1.0)

        risk_level = (
            "high" if score >= self.high_threshold
            else "medium" if score >= self.medium_threshold
            else "low"
        )

        return {
            "risk_score": round(score, 4),
            "risk_level": risk_level,
            "components": {
                "type_base": base,
                "evidence_strength": evidence_strength,
                "path_proximity": round(path_factor, 4),
                "entity_confidence": entity_confidence,
            },
        }

    def benchmark_contamination_score(
        self, findings: list[dict[str, Any]], num_test_samples: int
    ) -> float:
        """
        Compute overall benchmark contamination score.
        Fraction of test samples with at least one medium/high risk finding.
        """
        if num_test_samples == 0:
            return 0.0
        affected = set()
        for f in findings:
            if f.get("risk_level") in ("medium", "high"):
                affected.add(f.get("test_sample", ""))
        return round(len(affected) / num_test_samples, 4)

    def risk_distribution(self, findings: list[dict[str, Any]]) -> dict[str, int]:
        """Count findings by risk level."""
        dist = {"high": 0, "medium": 0, "low": 0, "clean": 0}
        for f in findings:
            level = f.get("risk_level", "clean")
            dist[level] = dist.get(level, 0) + 1
        return dist


class SplitEvaluator:
    """
    Evaluate the quality of train/test splits before and after repair.
    """

    @staticmethod
    def evaluate_split_quality(
        train_ids: list[str],
        test_ids: list[str],
        entity_groups: dict[str, list[int]],  # entity_group_id → list of record indices
    ) -> dict[str, Any]:
        """
        Evaluate split quality by checking entity group leakage.
        A good split should keep all records of the same entity group together.
        """
        train_set = set(train_ids)
        test_set = set(test_ids)

        total_groups = 0
        split_groups = 0
        for group, members in entity_groups.items():
            total_groups += 1
            member_set = set(members)
            has_train = bool(member_set & train_set)
            has_test = bool(member_set & test_set)
            if has_train and has_test:
                split_groups += 1

        leakage_rate = split_groups / total_groups if total_groups > 0 else 0.0
        return {
            "total_entity_groups": total_groups,
            "split_groups": split_groups,
            "leakage_rate": round(leakage_rate, 4),
            "is_clean": leakage_rate == 0,
        }

    @staticmethod
    def bootstrap_confidence_interval(
        values: list[float],
        n_bootstrap: int = 5000,
        confidence: float = 0.95,
    ) -> dict[str, float]:
        """Bootstrap confidence interval for a metric."""
        arr = np.array(values)
        n = len(arr)
        if n < 10:
            return {"mean": float(np.mean(arr)), "ci_lower": float(np.min(arr)),
                    "ci_upper": float(np.max(arr)), "n": n}
        rng = np.random.default_rng(42)
        means = []
        for _ in range(n_bootstrap):
            sample = rng.choice(arr, size=n, replace=True)
            means.append(float(np.mean(sample)))
        alpha = (1 - confidence) / 2
        return {
            "mean": float(np.mean(arr)),
            "ci_lower": float(np.percentile(means, alpha * 100)),
            "ci_upper": float(np.percentile(means, (1 - alpha) * 100)),
            "n": n,
        }
