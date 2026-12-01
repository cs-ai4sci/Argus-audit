"""
Audit report models: RiskReport, LeakageFinding, AuditReport, RepairResult.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Single finding
# ---------------------------------------------------------------------------

class EvidenceStep(BaseModel):
    """One step in an evidence chain."""
    step: str
    tool: str
    query: str
    result: str
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class VerificationVote(BaseModel):
    verifier_id: str
    verdict: str  # "confirmed" | "clean" | "uncertain"
    reasoning: str


class LeakageFinding(BaseModel):
    """A single detected leakage between train and test samples."""
    finding_id: str
    test_sample: str
    train_samples: list[str] = Field(default_factory=list)
    leakage_type: str  # L1-L7
    leakage_subtype: str = ""
    description: str = ""
    evidence_chain: list[EvidenceStep] = Field(default_factory=list)
    risk_score: float = 0.0  # 0-1
    confidence: float = 0.0  # 0-1
    verification: list[VerificationVote] = Field(default_factory=list)
    repair_action: str = ""
    status: str = "pending"  # pending | confirmed | clean | uncertain | rejected
    risk_level: str = "unassessed"  # separate from the verification verdict
    verification_scope: str = "legacy_review"
    original_candidate_type: str = ""
    original_candidate_subtype: str = ""
    original_candidate_description: str = ""
    policy_verification: dict[str, Any] = Field(default_factory=dict)
    evidence_chain_scope: str = "original_detector_measurements_or_hypotheses"


# ---------------------------------------------------------------------------
# Risk Report
# ---------------------------------------------------------------------------

class RiskReport(BaseModel):
    """Aggregated risk analysis for a benchmark."""
    benchmark_name: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    findings: list[LeakageFinding] = Field(default_factory=list)

    # Aggregate stats
    num_test_samples: int = 0
    num_test_with_leakage: int = 0
    benchmark_contamination_score: float = 0.0  # fraction of test samples affected

    leakage_by_type: dict[str, int] = Field(default_factory=dict)
    leakage_by_subtype: dict[str, int] = Field(default_factory=dict)

    high_risk_samples: list[str] = Field(default_factory=list)
    medium_risk_samples: list[str] = Field(default_factory=list)

    risk_distribution: dict[str, int] = Field(default_factory=dict)
    # {"high": N, "medium": M, "low": K, "clean": L}

    # Summary
    executive_summary: str = ""
    metric_scope: str = "legacy_detector_candidates"


# ---------------------------------------------------------------------------
# Repair Result
# ---------------------------------------------------------------------------

class RepairStrategy(BaseModel):
    name: str
    description: str
    constraints: list[str] = Field(default_factory=list)
    num_train_original: int = 0
    num_test_original: int = 0
    num_train_repaired: int = 0
    num_test_repaired: int = 0
    leakage_after_repair: int = 0  # legacy: residual selected grouping constraints, not full re-audit
    residual_count_scope: str = "selected_grouping_constraints"
    per_record_assignments: dict[str, str] = Field(default_factory=dict)
    split_valid: bool = False


class RepairResult(BaseModel):
    original_split: dict[str, Any] = Field(default_factory=dict)
    strategies: list[RepairStrategy] = Field(default_factory=list)
    recommended_strategy: str = ""


# ---------------------------------------------------------------------------
# Full Audit Report
# ---------------------------------------------------------------------------

class AuditReport(BaseModel):
    """Complete output of an Argus audit run."""
    audit_id: str = Field(default_factory=lambda: f"argus-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    benchmark_name: str = ""
    task_schema: Optional[Any] = None  # TaskSchema
    risk_report: Optional[RiskReport] = None
    repair_result: Optional[RepairResult] = None
    verification_summary: str = ""
    run_time_seconds: float = 0.0
    agent_stats: dict[str, int] = Field(default_factory=dict)
    execution_status: str = "completed"
    rule_coverage: list[dict[str, Any]] = Field(default_factory=list)
    coverage_complete: bool = False
    run_manifest: dict[str, Any] = Field(default_factory=dict)
    audit_verdict: str = "unassessed"
    audit_policy: dict[str, Any] = Field(default_factory=dict)
    independent_policy_verification: dict[str, Any] = Field(default_factory=dict)
    repair_reaudit: dict[str, Any] = Field(default_factory=dict)
    execution_trace: list[dict[str, Any]] = Field(default_factory=list)
    trace_origin: str = "not_recorded"
