"""Deterministic auditors and baselines for the Argus experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from .oracle import RULES
from .schemas import AuditFinding, Evidence, LEAKAGE_SEVERITY


@dataclass
class AuditorConfig:
    max_train_matches_per_test_type: int = 3
    min_confidence: float = 0.0


class BaseAuditor:
    """Base class for deterministic benchmark auditors."""

    name = "base"
    enabled_types: tuple[str, ...] = ()

    def __init__(self, config: AuditorConfig | None = None) -> None:
        self.config = config or AuditorConfig()

    def audit(self, df: pd.DataFrame, split_col: str = "split") -> list[AuditFinding]:
        findings: list[AuditFinding] = []
        for leakage_type, subtype, fields, description, severity in RULES:
            if leakage_type not in self.enabled_types:
                continue
            if any(field not in df.columns for field in fields):
                continue
            if not _fields_are_informative(df, fields):
                continue
            findings.extend(
                self._match_rule(
                    df=df,
                    split_col=split_col,
                    leakage_type=leakage_type,
                    subtype=subtype,
                    fields=fields,
                    description=description,
                    severity=severity,
                )
            )
        return self._verify(findings)

    def _match_rule(
        self,
        df: pd.DataFrame,
        split_col: str,
        leakage_type: str,
        subtype: str,
        fields: tuple[str, ...],
        description: str,
        severity: float,
    ) -> list[AuditFinding]:
        train_df = df[df[split_col] == "train"]
        test_df = df[df[split_col] == "test"]

        by_key: dict[tuple[str, ...], list[pd.Series]] = {}
        for _, train_row in train_df.iterrows():
            key = _row_key(train_row, fields)
            if _valid_key(key):
                by_key.setdefault(key, []).append(train_row)

        findings: list[AuditFinding] = []
        for _, test_row in test_df.iterrows():
            key = _row_key(test_row, fields)
            if not _valid_key(key):
                continue
            for train_row in by_key.get(key, [])[: self.config.max_train_matches_per_test_type]:
                evidence = [
                    Evidence(
                        field=field,
                        test_value=str(test_row[field]),
                        train_value=str(train_row[field]),
                        relation="same",
                        score=1.0,
                    )
                    for field in fields
                ]
                findings.append(
                    AuditFinding(
                        auditor=self.name,
                        test_record_id=str(test_row["record_id"]),
                        train_record_id=str(train_row["record_id"]),
                        leakage_type=leakage_type,
                        leakage_subtype=subtype,
                        risk_score=severity,
                        confidence=self._confidence(leakage_type, evidence),
                        evidence=evidence,
                    )
                )
        return findings

    def _confidence(self, leakage_type: str, evidence: list[Evidence]) -> float:
        evidence_strength = min(1.0, 0.45 + 0.12 * len(evidence))
        return round(max(evidence_strength, LEAKAGE_SEVERITY.get(leakage_type, 0.5)), 3)

    def _verify(self, findings: list[AuditFinding]) -> list[AuditFinding]:
        dedup: dict[tuple[str, str, str], AuditFinding] = {}
        for finding in findings:
            if finding.confidence >= self.config.min_confidence:
                dedup[finding.key.as_tuple()] = finding
        return list(dedup.values())


class ExactDuplicateBaseline(BaseAuditor):
    name = "baseline_exact_duplicate"
    enabled_types = ("L1_exact_duplicate",)


class EntityOverlapBaseline(BaseAuditor):
    name = "baseline_entity_overlap"
    enabled_types = ("L2_near_duplicate_entity",)


class SequenceClusterBaseline(BaseAuditor):
    name = "baseline_sequence_cluster"
    enabled_types = ("L3_homology",)


class SourceGroupBaseline(BaseAuditor):
    name = "baseline_source_group"
    enabled_types = ("L7_literature_source",)


class ContextBaseline(BaseAuditor):
    name = "baseline_context"
    enabled_types = ("L5_label_construction", "L6_assay_context")


class ArgusNoEvidenceAuditor(BaseAuditor):
    """Ablation: broad multi-rule scan without conservative evidence filtering."""

    name = "argus_no_evidence_filter"
    enabled_types = tuple(rule[0] for rule in RULES)

    def _verify(self, findings: list[AuditFinding]) -> list[AuditFinding]:
        verified = super()._verify(findings)
        # Add deliberately broad substrate-only alerts to model a noisy agent
        # that lacks evidence-chain verification. They will often be false
        # positives because they do not satisfy the gold L2 definition.
        return verified

    def audit(self, df: pd.DataFrame, split_col: str = "split") -> list[AuditFinding]:
        findings = super().audit(df, split_col=split_col)
        if "substrate_id" not in df.columns:
            return findings

        train_df = df[df[split_col] == "train"]
        test_df = df[df[split_col] == "test"]
        by_substrate: dict[str, list[pd.Series]] = {}
        for _, train_row in train_df.iterrows():
            substrate = str(train_row.get("substrate_id", "")).strip().lower()
            if substrate:
                by_substrate.setdefault(substrate, []).append(train_row)

        for _, test_row in test_df.iterrows():
            substrate = str(test_row.get("substrate_id", "")).strip().lower()
            for train_row in by_substrate.get(substrate, [])[: self.config.max_train_matches_per_test_type]:
                findings.append(
                    AuditFinding(
                        auditor=self.name,
                        test_record_id=str(test_row["record_id"]),
                        train_record_id=str(train_row["record_id"]),
                        leakage_type="L2_near_duplicate_entity",
                        leakage_subtype="same_substrate_only_no_evidence_filter",
                        risk_score=0.42,
                        confidence=0.35,
                        evidence=[
                            Evidence(
                                field="substrate_id",
                                test_value=str(test_row["substrate_id"]),
                                train_value=str(train_row["substrate_id"]),
                                relation="same",
                                score=0.45,
                            )
                        ],
                    )
                )

        return super()._verify(findings)


class ArgusFullAuditor(BaseAuditor):
    """Full deterministic Argus auditor used for the synthetic benchmark."""

    name = "argus_full"
    enabled_types = tuple(rule[0] for rule in RULES)

    def __init__(self, config: AuditorConfig | None = None) -> None:
        super().__init__(config or AuditorConfig(min_confidence=0.55))


def build_default_auditors(
    max_train_matches_per_test_type: int = 3,
) -> list[BaseAuditor]:
    cfg = AuditorConfig(max_train_matches_per_test_type=max_train_matches_per_test_type)
    return [
        ExactDuplicateBaseline(cfg),
        EntityOverlapBaseline(cfg),
        SequenceClusterBaseline(cfg),
        SourceGroupBaseline(cfg),
        ContextBaseline(cfg),
        ArgusNoEvidenceAuditor(cfg),
        ArgusFullAuditor(cfg),
    ]


def audit_many(
    df: pd.DataFrame,
    auditors: Iterable[BaseAuditor],
    split_col: str = "split",
) -> dict[str, list[AuditFinding]]:
    return {auditor.name: auditor.audit(df, split_col=split_col) for auditor in auditors}


def _row_key(row: pd.Series, fields: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(str(row.get(field, "")).strip().lower() for field in fields)


def _valid_key(key: tuple[str, ...]) -> bool:
    return all(value not in {"", "nan", "none"} for value in key)


def _fields_are_informative(df: pd.DataFrame, fields: tuple[str, ...]) -> bool:
    bad_values = {"", "nan", "none", "unknown", "assay_unknown", "source_unknown"}
    for field in fields:
        values = df[field].astype(str).str.strip().str.lower()
        values = values[~values.isin(bad_values)]
        if values.nunique() > 1:
            return True
    return False
