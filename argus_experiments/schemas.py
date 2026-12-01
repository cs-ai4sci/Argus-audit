"""Shared schemas for Argus experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


LEAKAGE_TYPES = [
    "L1_exact_duplicate",
    "L2_near_duplicate_entity",
    "L3_homology",
    "L4_experimental_campaign",
    "L5_label_construction",
    "L6_assay_context",
    "L7_literature_source",
]


LEAKAGE_SHORT_NAMES = {
    "L1_exact_duplicate": "L1",
    "L2_near_duplicate_entity": "L2",
    "L3_homology": "L3",
    "L4_experimental_campaign": "L4",
    "L5_label_construction": "L5",
    "L6_assay_context": "L6",
    "L7_literature_source": "L7",
}


LEAKAGE_SEVERITY = {
    "L1_exact_duplicate": 1.00,
    "L2_near_duplicate_entity": 0.78,
    "L3_homology": 0.82,
    "L4_experimental_campaign": 0.88,
    "L5_label_construction": 0.66,
    "L6_assay_context": 0.58,
    "L7_literature_source": 0.62,
}


@dataclass(frozen=True)
class LeakageKey:
    """Evaluation key for pair-level leakage detection."""

    test_record_id: str
    train_record_id: str
    leakage_type: str

    def as_tuple(self) -> tuple[str, str, str]:
        return (self.test_record_id, self.train_record_id, self.leakage_type)


@dataclass
class Evidence:
    """A compact, inspectable evidence item supporting one finding."""

    field: str
    test_value: str
    train_value: str
    relation: str = "same"
    score: float = 1.0

    def to_text(self) -> str:
        return (
            f"{self.field}: test={self.test_value!r}, "
            f"train={self.train_value!r}, relation={self.relation}, score={self.score:.2f}"
        )


@dataclass
class GoldLeakage:
    """Gold annotation for Argus-AuditBench."""

    test_record_id: str
    train_record_id: str
    leakage_type: str
    leakage_subtype: str
    evidence: list[Evidence] = field(default_factory=list)
    severity: float = 0.5

    @property
    def key(self) -> LeakageKey:
        return LeakageKey(self.test_record_id, self.train_record_id, self.leakage_type)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["evidence_text"] = [item.to_text() for item in self.evidence]
        return data


@dataclass
class AuditFinding:
    """Prediction emitted by an auditor or baseline."""

    auditor: str
    test_record_id: str
    train_record_id: str
    leakage_type: str
    leakage_subtype: str
    risk_score: float
    confidence: float
    evidence: list[Evidence] = field(default_factory=list)

    @property
    def key(self) -> LeakageKey:
        return LeakageKey(self.test_record_id, self.train_record_id, self.leakage_type)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["evidence_text"] = [item.to_text() for item in self.evidence]
        return data


@dataclass
class DetectionMetrics:
    """Pair-level detection metrics."""

    auditor: str
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    predicted_pairs: int
    gold_pairs: int
    predicted_affected_tests: int
    gold_affected_tests: int
    affected_test_recall: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RepairMetrics:
    """Split repair metrics for a single strategy."""

    strategy: str
    original_gold_pairs: int
    residual_gold_pairs: int
    leakage_reduction: float
    repair_score: float
    train_records: int
    test_records: int
    test_ratio: float
    data_preservation: float
    label_shift: float
    constraints: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
