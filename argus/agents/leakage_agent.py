"""
Leakage Agent — Phase 3: generate and test leakage hypotheses.

This is the core auditing agent. Multiple instances run in parallel,
each approaching leakage detection from a different angle.

Analogy: The AI Scientist's agentic tree search nodes — each node
is a hypothesis (experiment/leakage check) that is generated, executed,
and scored.
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

import pandas as pd

from ..core.agent import BaseAgent, AgentContext
from ..models.report import LeakageFinding, EvidenceStep
from ..tools.sequence import SequenceAligner
from ..tools.reaction import ReactionSimilarity
from ..tools.literature import SourceOverlapDetector


# This inventory describes the existing detectors, not the complete L1--L7
# taxonomy. A completed invocation does not imply that every rule was evaluable.
RULE_SPECS = (
    ("sequence_cluster_overlap", "entity", "_detect_sequence_leakage", "sequence_cluster_grouping"),
    ("reaction_ec_overlap", "entity", "_detect_reaction_leakage", "ec_number_grouping"),
    ("substrate_identity", "entity", "_detect_substrate_leakage", "canonical_substrate_grouping"),
    ("source_overlap", "source", "_detect_source_leakage", "normalized_source_grouping"),
    ("campaign_overlap", "source", "_detect_campaign_leakage", "source_enzyme_intersection"),
    ("literature_duplication", "source", "_detect_literature_duplication", "not_implemented"),
    ("assay_context_overlap", "context", "_detect_assay_leakage", "assay_context_grouping"),
    ("label_value_overlap", "context", "_detect_label_leakage", "label_value_set_intersection"),
)


def coverage_complete(entries: list[dict[str, Any]]) -> bool:
    """Only all executed rules establish coverage of this declared inventory.

    Disabled rules remain explicit scope omissions until an audit policy can
    establish that they are scientifically inapplicable.
    """
    expected = {spec[0] for spec in RULE_SPECS}
    return (len(entries) == len(expected)
            and {entry["rule_id"] for entry in entries} == expected
            and all(entry["status"] == "executed" for entry in entries))


def _informative(value: Any) -> bool:
    return str(value).strip().lower() not in {
        "", "nan", "none", "null", "unknown", "source_unknown", "assay_unknown",
    }


class LeakageAgent(BaseAgent):
    """
    Detects data leakage between train and test splits.

    Three specializations (set via `focus` parameter):
    - "entity": focuses on sequence/reaction/substrate similarity
    - "source": focuses on provenance and database overlap
    - "context": focuses on assay conditions and label construction
    """

    def __init__(self, focus: str = "entity", **kwargs):
        description = {
            "entity": (
                "You are a leakage detection specialist focused on scientific ENTITY similarity. "
                "You find train-test pairs that share homologous sequences, similar reactions, "
                "or identical substrates — even when they are not exact duplicates."
            ),
            "source": (
                "You are a leakage detection specialist focused on data PROVENANCE. "
                "You find train-test pairs that originate from the same paper, database, "
                "experimental campaign, or literature source."
            ),
            "context": (
                "You are a leakage detection specialist focused on experimental CONTEXT. "
                "You find train-test pairs that share assay conditions (pH, temperature, buffer), "
                "label construction rules, or other contextual overlaps."
            ),
        }
        super().__init__(
            name=f"LeakageAgent[{focus}]",
            description=description.get(focus, description["entity"]),
            **kwargs,
        )
        self.focus = focus
        self._aligner = SequenceAligner()
        self._reaction_sim = ReactionSimilarity()
        self._source_detector = SourceOverlapDetector()

    async def run(self, ctx: AgentContext) -> list[LeakageFinding]:
        """Phase 3: detect leakage candidates."""
        specs = [spec for spec in RULE_SPECS if spec[1] == self.focus]
        if not specs:
            raise ValueError(f"Unknown leakage focus: {self.focus}")
        # Replace this focus's previous entries without overwriting parallel
        # agents' entries. No await occurs while publishing initial coverage.
        own_ids = {spec[0] for spec in specs}
        entries = ctx.metadata.setdefault("rule_coverage", [])
        entries[:] = [entry for entry in entries if entry["rule_id"] not in own_ids]
        own = {}
        disabled = ctx.config.get("audit", {}).get("disabled_rules", [])
        if not isinstance(disabled, list) or any(rule not in {s[0] for s in RULE_SPECS} for rule in disabled):
            raise ValueError("audit.disabled_rules must list known rule IDs")
        for rule_id, focus, _detector, method in specs:
            entry = {"rule_id": rule_id, "focus": focus, "status": "unavailable",
                     "method": method, "reason": "Required audit context has not been validated.",
                     "detector_executed": False}
            if rule_id in disabled:
                entry.update(status="not_applicable", reason="disabled_by_configuration")
            elif rule_id == "literature_duplication":
                entry.update(status="not_implemented", reason="Cross-database literature duplication detector is not implemented.")
            entries.append(entry)
            own[rule_id] = entry
        ctx.metadata["coverage_complete"] = False
        schema = ctx.task_schema
        registry = ctx.entity_registry
        if schema is None or registry is None:
            raise ValueError("TaskSchema and EntityRegistry required in context.")

        try:
            df = pd.read_csv(ctx.dataset_path) if ctx.dataset_path else pd.DataFrame()
        except Exception as exc:
            for entry in own.values():
                if entry["status"] == "unavailable":
                    entry.update(status="failed", reason=f"Dataset loading failed: {type(exc).__name__}: {exc}")
            raise
        split_col = schema.split_field or "split"

        if split_col not in df.columns or not {"train", "test"}.issubset(set(df[split_col].dropna())):
            for entry in own.values():
                if entry["status"] == "unavailable":
                    entry["reason"] = "Record-level train and test assignments are unavailable."
            raise ValueError("Record-level train and test assignments are required; scan is incomplete.")
        if df[split_col].isna().any() or not set(df[split_col]).issubset({"train","val","test"}):
            for entry in own.values():
                if entry["status"] == "unavailable":
                    entry["reason"] = "Missing or unrecognized record-level split labels."
            raise ValueError("Missing or unrecognized split labels must be resolved explicitly before scanning.")

        train_df = df[df[split_col] == "train"] if split_col in df.columns else df
        test_df = df[df[split_col] == "test"] if split_col in df.columns else df

        findings: list[LeakageFinding] = []

        prerequisites = {}
        for rule_id, _focus, _detector_name, _method in specs:
            entry = own[rule_id]
            if entry["status"] in {"not_applicable", "not_implemented"}:
                continue
            reason = self._unavailable_reason(rule_id, schema, registry, train_df, test_df)
            prerequisites[rule_id] = reason
            entry["reason"] = reason or "Required fields and registry values are available; detector not yet completed."
        for rule_id, _focus, detector_name, _method in specs:
            entry = own[rule_id]
            if entry["status"] in {"not_applicable", "not_implemented"}:
                continue
            # Preserve the legacy detector's candidates even when its fallback
            # cannot establish the scientific rule. Coverage records that limit;
            # running a fallback must never upgrade unavailable to executed.
            try:
                entry["detector_executed"] = True
                argument = schema if rule_id == "label_value_overlap" else registry
                found = await getattr(self, detector_name)(train_df, test_df, argument)
            except Exception as exc:
                entry.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
                for pending in own.values():
                    if pending["status"] == "unavailable" and not pending["detector_executed"]:
                        pending["reason"] = f"Not executed after {rule_id} failed. {pending['reason']}"
                raise
            findings.extend(found)
            if not prerequisites[rule_id]:
                entry.update(status="executed", candidate_count=len(found),
                             reason="Existing deterministic detector completed on the available fields; candidate count is scoped to this method.")

        ctx.metadata["coverage_complete"] = coverage_complete(entries)

        self._log_action("leakage_scan_done", {
            "focus": self.focus, "findings_count": len(findings),
        })
        return findings

    @staticmethod
    def _unavailable_reason(rule_id, schema, registry, train_df, test_df) -> str:
        """Check scientific prerequisites without guessing missing values.

        These are structural checks, not independent evidence verification or
        an assertion that an overlap violates the benchmark's target.
        """
        required = {
            "sequence_cluster_overlap": ("enzyme",),
            "reaction_ec_overlap": ("reaction",),
            "substrate_identity": ("substrate",),
            "source_overlap": ("source",),
            "campaign_overlap": ("source", "enzyme"),
            "assay_context_overlap": ("assay",),
        }
        for entity_type in required.get(rule_id, ()):
            records = registry.entities.get(entity_type, {})
            if not records:
                return f"Required {entity_type} registry is absent or empty."
            if any(not _informative(record.canonical_name) for record in records.values()):
                return f"Some {entity_type} entities have missing or unknown canonical values."
        if rule_id == "sequence_cluster_overlap":
            if any(not _informative(record.properties.get("sequence_cluster", ""))
                   for record in registry.entities["enzyme"].values()):
                return "Sequence cluster assignments are missing; legacy entity-ID grouping does not establish homology."
        elif rule_id == "reaction_ec_overlap":
            if any(not _informative(record.external_ids.get("ec_number", record.external_ids.get("ecnumber", "")))
                   for record in registry.entities["reaction"].values()):
                return "Reaction EC identifiers are missing; legacy reaction-ID grouping does not establish EC overlap."
        elif rule_id == "assay_context_overlap":
            if any(not any(_informative(value) for value in record.properties.values())
                   for record in registry.entities["assay"].values()):
                return "Some assay entities lack observed assay-context values."
        elif rule_id == "label_value_overlap":
            if not schema.label_fields:
                return "TaskSchema declares no label fields; applicability has not been established by an audit policy."
            for field in schema.label_fields:
                if field not in train_df or field not in test_df:
                    return f"Declared label field {field!r} is absent."
                if not train_df[field].map(_informative).any() or not test_df[field].map(_informative).any():
                    return f"Declared label field {field!r} has no observed values in one audit partition."
        return ""

    # ---- entity-focused detectors ----

    async def _detect_sequence_leakage(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame, registry
    ) -> list[LeakageFinding]:
        """L2/L3: Detect sequence homology leakage."""
        findings = []
        enzymes = registry.entities.get("enzyme", {})

        # Group records by sequence cluster
        cluster_map: dict[str, list[str]] = {}
        for eid, rec in enzymes.items():
            cluster = rec.properties.get("sequence_cluster", eid)
            cluster_map.setdefault(cluster, []).extend(
                [str(i) for i in rec.dataset_indices]
            )

        train_indices = set(train_df.index.astype(str))
        test_indices = set(test_df.index.astype(str))

        finding_counter = 0
        for cluster, members in cluster_map.items():
            cluster_train = [m for m in members if m in train_indices]
            cluster_test = [m for m in members if m in test_indices]
            if cluster_train and cluster_test:
                finding_counter += 1
                findings.append(LeakageFinding(
                    finding_id=f"seq_{finding_counter:04d}",
                    test_sample=str(cluster_test[0]),
                    train_samples=cluster_train[:5],
                    leakage_type="L3_homology",
                    leakage_subtype="sequence_cluster_overlap",
                    description=f"Sequence cluster {cluster} spans train ({len(cluster_train)}) and test ({len(cluster_test)})",
                    risk_score=0.75,
                    confidence=0.9,
                    evidence_chain=[
                        EvidenceStep(
                            step="sequence_clustering",
                            tool="SequenceClusterer",
                            query=f"cluster={cluster}",
                            result=f"train={len(cluster_train)}, test={len(cluster_test)}",
                        )
                    ],
                ))

        return findings

    async def _detect_reaction_leakage(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame, registry
    ) -> list[LeakageFinding]:
        """L2: Detect reaction similarity leakage."""
        findings = []
        reactions = registry.entities.get("reaction", {})
        if not reactions:
            return findings

        # Group by EC number
        ec_map: dict[str, list[str]] = {}
        for rid, rec in reactions.items():
            ec = rec.external_ids.get("ec_number", rec.external_ids.get("ecnumber", rid))
            ec_map.setdefault(ec, []).extend([str(i) for i in rec.dataset_indices])

        train_set = set(train_df.index.astype(str))
        test_set = set(test_df.index.astype(str))
        counter = 0

        for ec, members in ec_map.items():
            ec_train = [m for m in members if m in train_set]
            ec_test = [m for m in members if m in test_set]
            if ec_train and ec_test:
                counter += 1
                findings.append(LeakageFinding(
                    finding_id=f"rxn_{counter:04d}",
                    test_sample=str(ec_test[0]),
                    train_samples=ec_train[:5],
                    leakage_type="L2_near_duplicate",
                    leakage_subtype="same_ec_number",
                    description=f"EC number {ec} appears in both train and test",
                    risk_score=0.65,
                    confidence=0.85,
                    evidence_chain=[
                        EvidenceStep(
                            step="ec_number_grouping",
                            tool="EntityRegistry",
                            query=f"ec={ec}",
                            result=f"train={len(ec_train)}, test={len(ec_test)}",
                        )
                    ],
                ))
        return findings

    async def _detect_substrate_leakage(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame, registry
    ) -> list[LeakageFinding]:
        """L2: Detect substrate identity leakage (post-normalization)."""
        findings = []
        substrates = registry.entities.get("substrate", {})
        train_set = set(train_df.index.astype(str))
        test_set = set(test_df.index.astype(str))
        counter = 0

        for sid, rec in substrates.items():
            members = [str(i) for i in rec.dataset_indices]
            sub_train = [m for m in members if m in train_set]
            sub_test = [m for m in members if m in test_set]
            if sub_train and sub_test:
                counter += 1
                findings.append(LeakageFinding(
                    finding_id=f"sub_{counter:04d}",
                    test_sample=str(sub_test[0]),
                    train_samples=sub_train[:5],
                    leakage_type="L2_near_duplicate",
                    leakage_subtype="same_substrate_normalized",
                    description=f"Substrate {rec.canonical_name} (aliases: {rec.aliases}) shared across split",
                    risk_score=0.55,
                    confidence=0.8,
                    evidence_chain=[
                        EvidenceStep(
                            step="substrate_normalization",
                            tool="SubstrateNormalizer",
                            query=f"substrate={rec.canonical_name}",
                            result=f"train={len(sub_train)}, test={len(sub_test)}",
                        )
                    ],
                ))
        return findings

    # ---- source-focused detectors ----

    async def _detect_source_leakage(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame, registry
    ) -> list[LeakageFinding]:
        """L7: Source/provenance overlap leakage."""
        findings = []
        sources = registry.entities.get("source", {})
        train_set = set(train_df.index.astype(str))
        test_set = set(test_df.index.astype(str))
        counter = 0

        for sid, rec in sources.items():
            members = [str(i) for i in rec.dataset_indices]
            src_train = [m for m in members if m in train_set]
            src_test = [m for m in members if m in test_set]
            if src_train and src_test:
                counter += 1
                findings.append(LeakageFinding(
                    finding_id=f"src_{counter:04d}",
                    test_sample=str(src_test[0]),
                    train_samples=src_train[:5],
                    leakage_type="L7_literature",
                    leakage_subtype="same_source_overlap",
                    description=f"Source {rec.canonical_name} records span train/test",
                    risk_score=0.55,
                    confidence=0.85,
                    evidence_chain=[
                        EvidenceStep(
                            step="source_dedup",
                            tool="SourceOverlapDetector",
                            query=f"doi={rec.canonical_name}",
                            result=f"train={len(src_train)}, test={len(src_test)}",
                        )
                    ],
                ))
        return findings

    async def _detect_campaign_leakage(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame, registry
    ) -> list[LeakageFinding]:
        """L4: Experimental campaign leakage."""
        findings = []
        # A campaign is defined by same enzyme + same source + same assay
        # If records share these and span train/test, it's campaign leakage
        counter = 0
        # Simple heuristic: same source + same organism
        if "source" in registry.entities and "enzyme" in registry.entities:
            for sid, src in registry.entities.get("source", {}).items():
                src_members = set(str(i) for i in src.dataset_indices)
                for eid, enz in registry.entities.get("enzyme", {}).items():
                    enz_members = set(str(i) for i in enz.dataset_indices)
                    overlap = src_members & enz_members
                    train_overlap = [m for m in overlap if m in set(train_df.index.astype(str))]
                    test_overlap = [m for m in overlap if m in set(test_df.index.astype(str))]
                    if train_overlap and test_overlap:
                        counter += 1
                        findings.append(LeakageFinding(
                            finding_id=f"camp_{counter:04d}",
                            test_sample=str(test_overlap[0]),
                            train_samples=train_overlap[:5],
                            leakage_type="L4_campaign",
                            leakage_subtype="same_source_enzyme_pair",
                            description=f"Same source+enzyme: source={sid}, enzyme={eid}",
                            risk_score=0.85,
                            confidence=0.75,
                            evidence_chain=[
                                EvidenceStep(
                                    step="campaign_detection",
                                    tool="EntityRegistry",
                                    query=f"source={sid}, enzyme={eid}",
                                    result=f"train={len(train_overlap)}, test={len(test_overlap)}",
                                )
                            ],
                        ))
        return findings

    async def _detect_literature_duplication(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame, registry
    ) -> list[LeakageFinding]:
        """L7: Detect records from different databases that originate from the same paper."""
        # This is a heuristic — full implementation would query external DBs
        return []

    # ---- context-focused detectors ----

    async def _detect_assay_leakage(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame, registry
    ) -> list[LeakageFinding]:
        """L6: Assay context leakage."""
        findings = []
        assays = registry.entities.get("assay", {})
        train_set = set(train_df.index.astype(str))
        test_set = set(test_df.index.astype(str))
        counter = 0

        for aid, rec in assays.items():
            members = [str(i) for i in rec.dataset_indices]
            a_train = [m for m in members if m in train_set]
            a_test = [m for m in members if m in test_set]
            if a_train and a_test:
                counter += 1
                findings.append(LeakageFinding(
                    finding_id=f"assay_{counter:04d}",
                    test_sample=str(a_test[0]),
                    train_samples=a_train[:5],
                    leakage_type="L6_assay",
                    leakage_subtype="same_assay_context",
                    description=f"Same assay conditions: {rec.properties}",
                    risk_score=0.6,
                    confidence=0.7,
                    evidence_chain=[
                        EvidenceStep(
                            step="assay_grouping",
                            tool="EntityAgent",
                            query=f"assay={aid}",
                            result=f"train={len(a_train)}, test={len(a_test)}",
                        )
                    ],
                ))
        return findings

    async def _detect_label_leakage(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame, schema
    ) -> list[LeakageFinding]:
        """L5: Label construction leakage."""
        # Heuristic: check if label values in test appear in train's label distribution
        findings = []
        if not schema.label_fields:
            return findings

        for label_field in schema.label_fields:
            if label_field in train_df.columns and label_field in test_df.columns:
                train_vals = set(train_df[label_field].dropna().astype(str))
                test_vals = set(test_df[label_field].dropna().astype(str))
                exact_overlap = train_vals & test_vals
                if len(exact_overlap) > 0:
                    findings.append(LeakageFinding(
                        finding_id=f"label_{label_field}",
                        test_sample="multiple",
                        train_samples=[],
                        leakage_type="L5_label",
                        leakage_subtype="label_value_overlap",
                        description=f"Label field '{label_field}' has {len(exact_overlap)} values in both train and test",
                        risk_score=0.5,
                        confidence=0.6,
                        evidence_chain=[
                            EvidenceStep(
                                step="label_overlap_check",
                                tool="pandas",
                                query=f"field={label_field}",
                                result=f"overlap={len(exact_overlap)}/{len(test_vals)}",
                            )
                        ],
                    ))
        return findings


# ---------------------------------------------------------------------------
# Parallel Leakage Agent Runner
# ---------------------------------------------------------------------------

class ParallelLeakageScanner:
    """
    Runs three LeakageAgent instances in parallel (entity, source, context)
    and merges their findings.
    """

    def __init__(self, llm_client=None, config: Optional[dict] = None):
        self.agents = [
            LeakageAgent(focus="entity", llm_client=llm_client, config=config),
            LeakageAgent(focus="source", llm_client=llm_client, config=config),
            LeakageAgent(focus="context", llm_client=llm_client, config=config),
        ]

    async def scan(self, ctx: AgentContext) -> list[LeakageFinding]:
        ctx.metadata["rule_coverage"] = []
        ctx.metadata["coverage_complete"] = False
        for agent in self.agents:
            ctx.metadata.pop(f"error_leakage_{agent.focus}", None)
        results = await asyncio.gather(
            *[agent.run(ctx) for agent in self.agents],
            return_exceptions=True,
        )
        all_findings: list[LeakageFinding] = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                ctx.metadata[f"error_leakage_{self.agents[i].focus}"] = str(result)
            else:
                all_findings.extend(result)
        ctx.metadata["scan_complete"] = not any(isinstance(r, Exception) for r in results)
        order = {spec[0]: i for i, spec in enumerate(RULE_SPECS)}
        ctx.metadata["rule_coverage"].sort(key=lambda entry: order[entry["rule_id"]])
        ctx.metadata["coverage_complete"] = (
            ctx.metadata["scan_complete"]
            and len(ctx.metadata["rule_coverage"]) == len(RULE_SPECS)
            and coverage_complete(ctx.metadata["rule_coverage"])
        )
        return all_findings
