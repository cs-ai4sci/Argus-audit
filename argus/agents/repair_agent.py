"""
Repair Agent — Phase 6: generate leakage-aware benchmark splits.

Analogy: The AI Scientist's revision phase — taking reviewer feedback
and generating an improved version.
"""

from __future__ import annotations

from typing import Any, Optional
from collections import defaultdict

import numpy as np
import pandas as pd

from ..core.agent import BaseAgent, AgentContext
from ..models.report import RiskReport, RepairResult, RepairStrategy
from ..models.schema import EntityRegistry


def _validated_test_ratio(value: Any) -> float:
    if type(value) not in {int, float} or not 0 < value < 1:
        raise ValueError("audit.repair_test_ratio must lie strictly between zero and one")
    return float(value)


class RepairAgent(BaseAgent):
    """
    Generates leakage-aware data splits that prevent entity/provenance/context
    overlap between train and test.

    Supports multiple repair strategies:
    - sequence-cluster split
    - enzyme-family split
    - paper-level split
    - campaign-level split
    - assay-aware split
    - multi-constraint split
    """

    def __init__(self, **kwargs):
        super().__init__(
            name="RepairAgent",
            description=(
                "You are a benchmark repair specialist. Your job is to generate "
                "new train/test splits that prevent the leakage patterns identified "
                "by the audit, while maintaining representative data distributions."
            ),
            **kwargs,
        )

    async def run(self, ctx: AgentContext) -> RepairResult:
        """Phase 6: generate repaired splits."""
        risk_report: RiskReport = ctx.risk_report
        registry: EntityRegistry = ctx.entity_registry
        schema = ctx.task_schema

        if risk_report is None or registry is None or schema is None:
            raise ValueError("RiskReport, EntityRegistry, and TaskSchema required.")
        test_ratio = _validated_test_ratio(ctx.config.get("audit", {}).get(
            "repair_test_ratio", self.config.get("audit", {}).get("repair_test_ratio", 0.2)))

        df = pd.read_csv(ctx.dataset_path) if ctx.dataset_path else pd.DataFrame()
        split_col = schema.split_field or "split"

        # Extract original split info
        original_split = self._extract_original_split(df, split_col)

        strategies = []
        repair_config = ctx.config.get("audit", {}).get("repair_strategies",
            ["sequence-cluster", "paper-level", "assay-aware"])

        for strategy_name in repair_config:
            strategy_result = self._apply_strategy(
                strategy_name, df, registry, schema, risk_report, test_ratio=test_ratio,
            )
            strategies.append(strategy_result)

        # Recommend best strategy
        recommended = self._recommend_strategy(strategies, risk_report)

        result = RepairResult(
            original_split=original_split,
            strategies=strategies,
            recommended_strategy=recommended,
        )

        self._log_action("repair_done", {
            "strategies": len(strategies),
            "recommended": recommended,
        })
        return result

    def _extract_original_split(self, df: pd.DataFrame, split_col: str) -> dict:
        if split_col not in df.columns:
            return {"error": f"Split column '{split_col}' not found"}
        counts = df[split_col].value_counts().to_dict()
        return {
            "split_column": split_col,
            "counts": {str(k): int(v) for k, v in counts.items()},
            "train_ratio": round(counts.get("train", 0) / len(df), 3),
        }

    def _apply_strategy(
        self, name: str, df: pd.DataFrame, registry: EntityRegistry,
        schema, risk_report: RiskReport, test_ratio: float | None = None,
    ) -> RepairStrategy:
        """Apply a specific repair strategy and return the result."""
        ratio = _validated_test_ratio(self.config.get("audit", {}).get("repair_test_ratio", 0.2)
                                      if test_ratio is None else test_ratio)
        if name == "sequence-cluster":
            new_split = self._sequence_cluster_split(df, registry, test_ratio=ratio)
        elif name == "enzyme-family":
            new_split = self._enzyme_family_split(df, registry, test_ratio=ratio)
        elif name == "paper-level":
            new_split = self._paper_level_split(df, registry, test_ratio=ratio)
        elif name == "campaign-level":
            new_split = self._campaign_level_split(df, registry, test_ratio=ratio)
        elif name == "assay-aware":
            new_split = self._assay_aware_split(df, registry, test_ratio=ratio)
        else:
            new_split = {"error": f"Unknown strategy: {name}"}

        train_count = new_split.get("assignments", {}).get("train", 0)
        test_count = new_split.get("assignments", {}).get("test", 0)
        per_record = new_split.get("assignments", {}).get("per_record", {})

        return RepairStrategy(
            name=name,
            description=self._strategy_description(name),
            constraints=new_split.get("constraints", []),
            num_train_original=schema.num_train,
            num_test_original=schema.num_test,
            num_train_repaired=train_count,
            num_test_repaired=test_count,
            leakage_after_repair=new_split.get("remaining_leakage", 0),
            per_record_assignments=per_record,
            split_valid=(train_count>0 and test_count>0 and set(per_record)=={str(i) for i in range(len(df))}),
        )

    # ---- individual strategies ----

    def _sequence_cluster_split(
        self, df: pd.DataFrame, registry: EntityRegistry, test_ratio: float | None = None,
    ) -> dict[str, Any]:
        """Split by sequence clusters: all records in a cluster go to the same split."""
        enzymes = registry.entities.get("enzyme", {})
        clusters: dict[str, list[int]] = defaultdict(list)
        for eid, rec in enzymes.items():
            cluster = rec.properties.get("sequence_cluster", eid)
            clusters[cluster].extend(rec.dataset_indices)

        ratio = self.config.get("audit", {}).get("repair_test_ratio", 0.2) if test_ratio is None else test_ratio
        assignments = self._assign_clusters_to_splits(clusters, len(df), test_ratio=ratio)
        remaining = self._count_remaining_leakage(assignments, clusters)

        return {
            "assignments": assignments,
            "num_clusters": len(clusters),
            "constraints": ["sequence_cluster"],
            "remaining_leakage": remaining,
        }

    def _enzyme_family_split(
        self, df: pd.DataFrame, registry: EntityRegistry, test_ratio: float | None = None,
    ) -> dict[str, Any]:
        """Split by EC number hierarchy: same EC family → same split."""
        enzymes = registry.entities.get("enzyme", {})
        families: dict[str, list[int]] = defaultdict(list)
        for eid, rec in enzymes.items():
            ec = rec.external_ids.get("ec_number", rec.external_ids.get("ecnumber", eid))
            # Use top 3 levels of EC (e.g., 1.1.1)
            family = ".".join(ec.split(".")[:3]) if ec else eid
            families[family].extend(rec.dataset_indices)

        ratio = self.config.get("audit", {}).get("repair_test_ratio", 0.2) if test_ratio is None else test_ratio
        assignments = self._assign_clusters_to_splits(families, len(df), test_ratio=ratio)
        remaining = self._count_remaining_leakage(assignments, families)

        return {
            "assignments": assignments,
            "num_families": len(families),
            "constraints": ["enzyme_family"],
            "remaining_leakage": remaining,
        }

    def _paper_level_split(
        self, df: pd.DataFrame, registry: EntityRegistry, test_ratio: float | None = None,
    ) -> dict[str, Any]:
        """Split by paper/source: same paper → same split."""
        sources = registry.entities.get("source", {})
        paper_groups: dict[str, list[int]] = defaultdict(list)
        for sid, rec in sources.items():
            paper_groups[sid].extend(rec.dataset_indices)

        # Unassigned records go to their own group
        all_assigned = set()
        for indices in paper_groups.values():
            all_assigned.update(indices)
        for i in range(len(df)):
            if i not in all_assigned:
                paper_groups[f"paper_individual_{i}"] = [i]

        ratio = self.config.get("audit", {}).get("repair_test_ratio", 0.2) if test_ratio is None else test_ratio
        assignments = self._assign_clusters_to_splits(paper_groups, len(df), test_ratio=ratio)
        remaining = self._count_remaining_leakage(assignments, paper_groups)

        return {
            "assignments": assignments,
            "num_papers": len(paper_groups),
            "constraints": ["paper_level"],
            "remaining_leakage": remaining,
        }

    def _campaign_level_split(
        self, df: pd.DataFrame, registry: EntityRegistry, test_ratio: float | None = None,
    ) -> dict[str, Any]:
        """Split by experimental campaign (source + enzyme combination)."""
        sources = registry.entities.get("source", {})
        enzymes = registry.entities.get("enzyme", {})

        campaigns: dict[str, list[int]] = defaultdict(list)
        for sid, src in sources.items():
            for eid, enz in enzymes.items():
                campaign_key = f"{sid}_{eid}"
                src_set = set(src.dataset_indices)
                enz_set = set(enz.dataset_indices)
                overlap = src_set & enz_set
                if overlap:
                    campaigns[campaign_key].extend(overlap)

        ratio = self.config.get("audit", {}).get("repair_test_ratio", 0.2) if test_ratio is None else test_ratio
        assignments = self._assign_clusters_to_splits(campaigns, len(df), test_ratio=ratio)
        remaining = self._count_remaining_leakage(assignments, campaigns)

        return {
            "assignments": assignments,
            "num_campaigns": len(campaigns),
            "constraints": ["source", "enzyme"],
            "remaining_leakage": remaining,
        }

    def _assay_aware_split(
        self, df: pd.DataFrame, registry: EntityRegistry, test_ratio: float | None = None,
    ) -> dict[str, Any]:
        """Split by assay context: same assay conditions → same split."""
        assays = registry.entities.get("assay", {})
        assay_groups: dict[str, list[int]] = defaultdict(list)
        for aid, rec in assays.items():
            assay_groups[aid].extend(rec.dataset_indices)

        for i in range(len(df)):
            assigned = False
            for indices in assay_groups.values():
                if i in indices:
                    assigned = True
                    break
            if not assigned:
                assay_groups[f"assay_individual_{i}"] = [i]

        ratio = self.config.get("audit", {}).get("repair_test_ratio", 0.2) if test_ratio is None else test_ratio
        assignments = self._assign_clusters_to_splits(assay_groups, len(df), test_ratio=ratio)
        remaining = self._count_remaining_leakage(assignments, assay_groups)

        return {
            "assignments": assignments,
            "num_assay_groups": len(assay_groups),
            "constraints": ["assay_context"],
            "remaining_leakage": remaining,
        }

    # ---- utilities ----

    @staticmethod
    def _assign_clusters_to_splits(
        clusters: dict[str, list[int]], total_records: int, test_ratio: float = 0.2,
    ) -> dict[str, int]:
        """
        Assign clusters to train/test such that ~test_ratio of records are in test.
        Clusters are stratified by size to maintain distribution.
        """
        test_ratio = _validated_test_ratio(test_ratio)
        # Sort clusters by size
        sorted_clusters = sorted(clusters.items(), key=lambda x: len(x[1]), reverse=True)
        target_test = int(total_records * test_ratio)

        assignments: dict[str, str] = {}
        test_count = 0

        for cluster_id, members in sorted_clusters:
            if test_count + len(members) <= target_test:
                assignments[cluster_id] = "test"
                test_count += len(members)
            else:
                assignments[cluster_id] = "train"

        # Produce per-record assignments
        record_assignments = {}
        for cluster_id, members in sorted_clusters:
            split = assignments.get(cluster_id, "train")
            for idx in members:
                record_assignments[str(idx)] = split
        for idx in range(total_records):
            record_assignments.setdefault(str(idx), "train")

        test_count = sum(s=="test" for s in record_assignments.values())
        train_count = sum(s=="train" for s in record_assignments.values())
        return {"train": train_count, "test": test_count, "per_record": record_assignments}

    @staticmethod
    def _count_remaining_leakage(
        assignments: dict, clusters: dict[str, list[int]],
    ) -> int:
        """Count how many clusters still span train and test."""
        per_record = assignments.get("per_record", {})
        if not per_record:
            return 0
        leaking = 0
        for cluster_id, members in clusters.items():
            splits = {per_record.get(str(m), "train") for m in members}
            if len(splits) > 1:
                leaking += 1
        return leaking

    def _recommend_strategy(
        self, strategies: list[RepairStrategy], risk_report: RiskReport,
    ) -> str:
        """Recommend the best strategy based on leakage reduction and data preservation."""
        best = None
        best_score = -1
        for s in strategies:
            if not s.split_valid:
                continue
            # Score: minimize remaining leakage, maximize test set size
            leakage_score = 1.0 - (s.leakage_after_repair / max(
                self._count_total_clusters(risk_report), 1))
            size_score = min(s.num_test_repaired / max(s.num_test_original, 1), 1.0)
            score = 0.7 * leakage_score + 0.3 * size_score
            if score > best_score:
                best_score = score
                best = s.name
        return best or ""

    @staticmethod
    def _count_total_clusters(risk_report: RiskReport) -> int:
        # Rough: count unique subtypes as cluster categories
        return len(risk_report.leakage_by_subtype)

    @staticmethod
    def _strategy_description(name: str) -> str:
        desc = {
            "sequence-cluster": "All records in the same sequence cluster are assigned to the same split.",
            "enzyme-family": "All records with the same EC number family (top 3 levels) go to the same split.",
            "paper-level": "All records from the same paper/DOI go to the same split.",
            "campaign-level": "All records from the same experimental campaign (same source + same enzyme) go to the same split.",
            "assay-aware": "All records with the same assay conditions (pH, temperature, buffer, etc.) go to the same split.",
        }
        return desc.get(name, "")
