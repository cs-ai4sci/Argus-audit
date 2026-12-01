"""Condition-controlled benchmark construction for Argus.

This module implements the fourth paper contribution as a deterministic
agent workflow: given a kinetic-parameter table, Argus maps columns into a
canonical evidence schema, groups records into EnzyArena-style
condition-controlled subsets, validates subset readiness, and writes subset
cards plus an auditable trace.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from argus.core.contracts import AgentOutput, AgentTrace, EvidenceContract
from argus.core.workflow import AgentWorkflow
from .adaptation import (
    ColumnMapping,
    build_assay_ids,
    infer_column_mappings,
    infer_label_name,
    normalize_name,
    normalize_split_series,
    read_table_file,
    stable_hash,
)
from .io_utils import ensure_dir, write_json, write_jsonl


DEFAULT_CONDITION_FIELDS = [
    "label_name",
    "ec_number",
    "substrate_id",
    "organism",
    "reaction_id",
    "assay_id",
    "source_doi",
    "source_pmid",
    "campaign_id",
    "ph",
    "temperature",
    "assay_method",
]

VARIANT_FIELDS = ["sequence", "mutation", "enzyme_id", "sequence_cluster", "record_id"]

PLACEHOLDERS = {
    "",
    "nan",
    "none",
    "null",
    "na",
    "n/a",
    "unknown",
    "source_unknown",
    "unknown_source",
    "assay_unknown",
}


@dataclass
class ConstructionConfig:
    benchmark_name: str = "enzyme_kinetics"
    input_table: str = ""
    output_dir: str = "outputs/construction/enzyme_kinetics"
    sheet_name: str = ""
    min_subset_records: int = 6
    min_unique_variants: int = 3
    grouping_fields: list[str] = field(default_factory=list)
    require_wildtype: bool = False


@dataclass
class ConstructionBundle:
    benchmark_name: str
    input_table: Path
    output_dir: Path
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: ConstructionConfig) -> "ConstructionBundle":
        return cls(
            benchmark_name=config.benchmark_name,
            input_table=Path(config.input_table),
            output_dir=ensure_dir(config.output_dir),
            metadata={
                "sheet_name": config.sheet_name,
                "min_subset_records": config.min_subset_records,
                "min_unique_variants": config.min_unique_variants,
                "grouping_fields": config.grouping_fields,
                "require_wildtype": config.require_wildtype,
                "backend": "deterministic",
            },
        )


@dataclass
class ConstructionState:
    source_profile: dict[str, Any] = field(default_factory=dict)
    source_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    schema_mapping: dict[str, Any] = field(default_factory=dict)
    canonical_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    subset_cards: pd.DataFrame = field(default_factory=pd.DataFrame)
    subset_rows: pd.DataFrame = field(default_factory=pd.DataFrame)
    metrics: dict[str, Any] = field(default_factory=dict)
    report: str = ""
    agent_outputs: list[AgentOutput] = field(default_factory=list)


@dataclass
class ConstructionAgentInput:
    bundle: ConstructionBundle
    state: ConstructionState
    config: ConstructionConfig
    trace: AgentTrace


class ConstructionAgent:
    name = "ConstructionAgent"
    contract = EvidenceContract(
        agent="ConstructionAgent",
        consumes=[],
        produces=[],
        guarantees=[],
    )

    def run(self, agent_input: ConstructionAgentInput) -> AgentOutput:  # pragma: no cover - abstract method.
        raise NotImplementedError

    def output(self, state: ConstructionState, status: str, produced: dict[str, Any]) -> AgentOutput:
        result = AgentOutput(
            agent=self.name,
            status=status,
            produced=produced,
            contract=self.contract,
        )
        state.agent_outputs.append(result)
        return result


class ConstructionSourceAgent(ConstructionAgent):
    name = "ConstructionSourceAgent"
    contract = EvidenceContract(
        agent=name,
        consumes=["ConstructionBundle.input_table"],
        produces=["source_profile", "source_table"],
        guarantees=["Input table is loaded once and profiled before construction."],
    )

    def run(self, agent_input: ConstructionAgentInput) -> AgentOutput:
        state = agent_input.state
        state.source_table, state.source_profile = load_source_table(
            agent_input.bundle.input_table,
            sheet_name=agent_input.config.sheet_name,
            trace=agent_input.trace,
        )
        status = "completed" if state.source_profile.get("status") == "completed" else "blocked"
        return self.output(state, status, {"source_profile": state.source_profile})


class ConstructionSchemaAgent(ConstructionAgent):
    name = "ConstructionSchemaAgent"
    contract = EvidenceContract(
        agent=name,
        consumes=["source_table"],
        produces=["schema_mapping", "canonical_construction_table"],
        guarantees=["Source columns are mapped into benchmark-construction roles."],
    )

    def run(self, agent_input: ConstructionAgentInput) -> AgentOutput:
        state = agent_input.state
        state.canonical_table, state.schema_mapping = canonicalize_construction_table(
            state.source_table,
            source_profile=state.source_profile,
            trace=agent_input.trace,
        )
        return self.output(
            state,
            state.schema_mapping.get("status", "blocked"),
            {
                "schema_mapping": state.schema_mapping,
                "canonical_rows": int(len(state.canonical_table)),
            },
        )


class ConditionSubsetAgent(ConstructionAgent):
    name = "ConditionSubsetAgent"
    contract = EvidenceContract(
        agent=name,
        consumes=["canonical_construction_table", "schema_mapping"],
        produces=["condition_controlled_subsets", "subset_cards", "construction_metrics"],
        guarantees=[
            "Retained subsets satisfy minimum size and condition-control checks.",
            "Rejected candidate subsets are retained in subset cards with reasons.",
        ],
    )

    def run(self, agent_input: ConstructionAgentInput) -> AgentOutput:
        state = agent_input.state
        state.subset_rows, state.subset_cards, state.metrics = build_condition_controlled_subsets(
            state.canonical_table,
            config=agent_input.config,
            trace=agent_input.trace,
        )
        return self.output(
            state,
            state.metrics.get("status", "blocked"),
            {
                "retained_subsets": state.metrics.get("retained_subsets", 0),
                "retained_records": state.metrics.get("retained_records", 0),
            },
        )


class ConstructionReportingAgent(ConstructionAgent):
    name = "ConstructionReportingAgent"
    contract = EvidenceContract(
        agent=name,
        consumes=["source_profile", "schema_mapping", "subset_cards", "construction_metrics"],
        produces=["construction_report", "agent_trace"],
        guarantees=["Construction report is generated from shared workflow state."],
    )

    def run(self, agent_input: ConstructionAgentInput) -> AgentOutput:
        state = agent_input.state
        state.report = build_construction_report(
            config=agent_input.config,
            source_profile=state.source_profile,
            schema_mapping=state.schema_mapping,
            subset_cards=state.subset_cards,
            metrics=state.metrics,
            trace=agent_input.trace,
        )
        agent_input.trace.log(
            self.name,
            "build_construction_report",
            "completed" if state.report else "blocked",
            retained_subsets=state.metrics.get("retained_subsets", 0),
        )
        return self.output(
            state,
            "completed" if state.report else "blocked",
            {"report_chars": len(state.report), "trace_events": len(agent_input.trace.events)},
        )


def build_default_construction_agents() -> list[ConstructionAgent]:
    return [
        ConstructionSourceAgent(),
        ConstructionSchemaAgent(),
        ConditionSubsetAgent(),
        ConstructionReportingAgent(),
    ]


def run_condition_controlled_construction(config: ConstructionConfig) -> dict[str, Any]:
    """Run the deterministic condition-controlled benchmark construction workflow."""

    bundle = ConstructionBundle.from_config(config)
    output_dir = bundle.output_dir
    trace = AgentTrace()
    state = ConstructionState()
    agent_input = ConstructionAgentInput(bundle=bundle, state=state, config=config, trace=trace)

    workflow = AgentWorkflow(
        name="condition_controlled_benchmark_construction",
        agents=build_default_construction_agents(),
        backend="deterministic",
    )
    workflow_run = workflow.run(agent_input)

    artifacts = {
        "source_profile": output_dir / "source_profile.json",
        "schema_mapping": output_dir / "schema_mapping.json",
        "canonical_table": output_dir / "canonical_construction_table.csv",
        "subset_cards": output_dir / "condition_controlled_subset_cards.csv",
        "condition_controlled_subsets": output_dir / "condition_controlled_subsets.csv",
        "construction_metrics": output_dir / "construction_metrics.csv",
        "agent_contracts": output_dir / "agent_contracts.json",
        "agent_outputs": output_dir / "agent_outputs.json",
        "agent_trace": output_dir / "agent_trace.jsonl",
        "construction_report": output_dir / "construction_report.md",
    }

    write_json(artifacts["source_profile"], state.source_profile)
    write_json(artifacts["schema_mapping"], state.schema_mapping)
    state.canonical_table.to_csv(artifacts["canonical_table"], index=False)
    state.subset_cards.to_csv(artifacts["subset_cards"], index=False)
    state.subset_rows.to_csv(artifacts["condition_controlled_subsets"], index=False)
    pd.DataFrame([state.metrics]).to_csv(artifacts["construction_metrics"], index=False)
    write_json(artifacts["agent_contracts"], workflow_run.contracts)
    write_json(artifacts["agent_outputs"], workflow_run.outputs)
    write_jsonl(artifacts["agent_trace"], trace.to_rows())
    artifacts["construction_report"].write_text(state.report, encoding="utf-8")

    final = {
        "benchmark_name": config.benchmark_name,
        "input_table": str(bundle.input_table),
        "output_dir": str(output_dir),
        "status": state.metrics.get("status", workflow_run.status),
        "metrics": state.metrics,
        "artifacts": {key: str(value) for key, value in artifacts.items()},
        "workflow": {
            "name": workflow_run.name,
            "backend": workflow_run.backend,
            "status": workflow_run.status,
            "agent_count": len(workflow_run.outputs),
        },
        "agent_contracts": [asdict(contract) for contract in workflow_run.contracts],
    }
    write_json(output_dir / "construction_run_report.json", final)
    return final


def load_source_table(input_table: Path, sheet_name: str, trace: AgentTrace) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not input_table.exists():
        trace.log("ConstructionSourceAgent", "load_source_table", "missing", input_table=str(input_table))
        return pd.DataFrame(), {
            "status": "blocked",
            "reason": "input_table_missing",
            "input_table": str(input_table),
            "rows": 0,
            "columns": [],
        }

    frames = read_table_file(input_table, input_table.suffix.lower())
    selected_name = sheet_name if sheet_name and sheet_name in frames else next(iter(frames))
    df = frames[selected_name].copy()
    df = df.dropna(how="all").reset_index(drop=True)
    profile = {
        "status": "completed",
        "input_table": str(input_table),
        "selected_table": selected_name,
        "file_type": input_table.suffix.lower(),
        "rows": int(len(df)),
        "columns": [str(col) for col in df.columns],
    }
    trace.log(
        "ConstructionSourceAgent",
        "load_source_table",
        "completed",
        input_table=str(input_table),
        selected_table=selected_name,
        rows=len(df),
        columns=len(df.columns),
    )
    return df, profile


def canonicalize_construction_table(
    source_df: pd.DataFrame,
    source_profile: dict[str, Any],
    trace: AgentTrace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if source_df.empty:
        trace.log("ConstructionSchemaAgent", "canonicalize_table", "blocked", reason="empty_source_table")
        return pd.DataFrame(), {
            "status": "blocked",
            "reason": "empty_source_table",
            "mappings": [],
            "mapped_fields": [],
        }

    mappings = infer_column_mappings([str(col) for col in source_df.columns])
    mapping = {item.canonical_field: item.source_column for item in mappings}
    canonical = pd.DataFrame(index=source_df.index)

    def source_series(field: str, default: object = "") -> pd.Series:
        if field in mapping:
            return source_df[mapping[field]]
        return pd.Series(default, index=source_df.index)

    canonical["record_id"] = (
        source_series("record_id").fillna("").astype(str)
        if "record_id" in mapping
        else [f"{source_profile.get('selected_table', 'table')}_{i:05d}" for i in range(len(source_df))]
    )
    canonical["split"] = normalize_split_series(source_series("split")) if "split" in mapping else ""
    if "fold" in mapping:
        canonical["fold"] = source_series("fold").fillna("").astype(str)

    for field in [
        "enzyme_id",
        "sequence",
        "sequence_cluster",
        "substrate_id",
        "substrate_name",
        "substrate_smiles",
        "ec_number",
        "organism",
        "reaction_id",
        "source_doi",
        "source_pmid",
        "campaign_id",
        "assay_id",
        "ph",
        "temperature",
        "assay_method",
        "label_pipeline_id",
        "label_value",
    ]:
        if field in mapping:
            canonical[field] = source_series(field).fillna("").astype(str)

    sequence = canonical.get("sequence", pd.Series("", index=source_df.index)).fillna("").astype(str)
    substrate_basis = first_available_text(
        canonical,
        ["substrate_smiles", "substrate_name", "substrate_id"],
        index=source_df.index,
    )
    ec_number = canonical.get("ec_number", pd.Series("", index=source_df.index)).fillna("").astype(str)
    organism = canonical.get("organism", pd.Series("", index=source_df.index)).fillna("").astype(str)

    if "enzyme_id" not in canonical:
        canonical["enzyme_id"] = "seq_" + sequence.map(stable_hash).str[:12]
    if "sequence_cluster" not in canonical:
        canonical["sequence_cluster"] = "exact_seq_" + sequence.map(stable_hash).str[:12]
    if "substrate_id" not in canonical:
        canonical["substrate_id"] = "substrate_" + substrate_basis.map(stable_hash).str[:12]
    if "substrate_smiles" not in canonical:
        canonical["substrate_smiles"] = substrate_basis
    if "reaction_id" not in canonical:
        canonical["reaction_id"] = "rxn_" + (ec_number + "::" + substrate_basis).map(stable_hash).str[:16]
    if "source_doi" not in canonical:
        canonical["source_doi"] = "source_unknown"
    if "source_pmid" not in canonical:
        canonical["source_pmid"] = ""
    if "campaign_id" not in canonical:
        campaign_basis = canonical["source_doi"] + "::" + ec_number + "::" + organism
        canonical["campaign_id"] = "campaign_" + campaign_basis.map(stable_hash).str[:12]
    if "assay_id" not in canonical:
        canonical["assay_id"] = build_assay_ids(source_df, mapping)
    if "label_pipeline_id" not in canonical:
        canonical["label_pipeline_id"] = f"{source_profile.get('selected_table', 'table')}_label_pipeline"
    if "label_value" not in canonical:
        canonical["label_value"] = ""

    label_source = mapping.get("label_value", "")
    canonical["label_name"] = (
        source_series("label_name").fillna("").astype(str)
        if "label_name" in mapping
        else infer_label_name(label_source)
    )
    canonical["source_table_id"] = source_profile.get("selected_table", "")
    canonical["source_file"] = source_profile.get("input_table", "")

    mapped_fields = sorted({item.canonical_field for item in mappings})
    trace.log(
        "ConstructionSchemaAgent",
        "canonicalize_table",
        "completed",
        mapped_fields=len(mapped_fields),
        canonical_columns=len(canonical.columns),
    )
    return canonical, {
        "status": "completed",
        "selected_table": source_profile.get("selected_table", ""),
        "mappings": [asdict(item) for item in mappings],
        "mapped_fields": mapped_fields,
        "canonical_columns": list(canonical.columns),
        "derived_fields": sorted(set(canonical.columns) - set(mapped_fields)),
    }


def build_condition_controlled_subsets(
    canonical: pd.DataFrame,
    config: ConstructionConfig,
    trace: AgentTrace,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    if canonical.empty:
        trace.log("ConditionSubsetAgent", "build_condition_controlled_subsets", "blocked", reason="empty_table")
        return pd.DataFrame(), pd.DataFrame(), {
            "status": "blocked",
            "reason": "empty_canonical_table",
            "candidate_subsets": 0,
            "retained_subsets": 0,
            "retained_records": 0,
        }

    grouping_fields = select_grouping_fields(canonical, config.grouping_fields)
    if not grouping_fields:
        trace.log(
            "ConditionSubsetAgent",
            "build_condition_controlled_subsets",
            "blocked",
            reason="no_informative_grouping_fields",
        )
        return pd.DataFrame(), pd.DataFrame(), {
            "status": "blocked",
            "reason": "no_informative_grouping_fields",
            "candidate_subsets": 0,
            "retained_subsets": 0,
            "retained_records": 0,
        }

    working = canonical.copy()
    for field in grouping_fields:
        working[field] = clean_group_value(working[field])

    variant_field = select_variant_field(working)
    cards: list[dict[str, Any]] = []
    retained_frames: list[pd.DataFrame] = []
    grouped = working.groupby(grouping_fields, dropna=False, sort=True)

    for group_index, (key, group) in enumerate(grouped, start=1):
        key_values = key if isinstance(key, tuple) else (key,)
        group_key = dict(zip(grouping_fields, [str(value) for value in key_values]))
        subset_id = "ccs_" + stable_hash("|".join(f"{k}={v}" for k, v in group_key.items()))[:12]
        unique_variants = int(group[variant_field].fillna("").astype(str).nunique()) if variant_field else int(len(group))
        label_values = pd.to_numeric(group.get("label_value", pd.Series([], dtype=str)), errors="coerce")
        valid_labels = int(label_values.notna().sum())
        wildtype_records = count_wildtype_records(group)
        reasons = []
        if len(group) < config.min_subset_records:
            reasons.append("below_min_subset_records")
        if unique_variants < config.min_unique_variants:
            reasons.append("below_min_unique_variants")
        if valid_labels < config.min_subset_records:
            reasons.append("insufficient_numeric_labels")
        if config.require_wildtype and wildtype_records == 0:
            reasons.append("missing_wildtype_record")

        retained = not reasons
        card = {
            "subset_id": subset_id,
            "candidate_rank": group_index,
            "retained": retained,
            "rejection_reasons": ";".join(reasons),
            "n_records": int(len(group)),
            "n_unique_variants": unique_variants,
            "variant_field": variant_field,
            "numeric_label_records": valid_labels,
            "wildtype_records": wildtype_records,
            "grouping_fields": ";".join(grouping_fields),
            "condition_consistency": condition_consistency(group, grouping_fields),
        }
        card.update({f"group_{field}": value for field, value in group_key.items()})
        cards.append(card)
        if retained:
            retained_group = group.copy()
            retained_group.insert(0, "subset_id", subset_id)
            retained_frames.append(retained_group)

    subset_cards = pd.DataFrame(cards).sort_values(["retained", "n_records"], ascending=[False, False])
    subset_rows = pd.concat(retained_frames, ignore_index=True) if retained_frames else pd.DataFrame(columns=["subset_id", *working.columns])
    retained_subsets = int(subset_cards["retained"].sum()) if not subset_cards.empty else 0
    retained_records = int(len(subset_rows))
    metrics = {
        "status": "completed",
        "candidate_subsets": int(len(subset_cards)),
        "retained_subsets": retained_subsets,
        "retained_records": retained_records,
        "input_records": int(len(canonical)),
        "record_retention_rate": round(retained_records / max(len(canonical), 1), 6),
        "grouping_fields": ";".join(grouping_fields),
        "variant_field": variant_field,
        "min_subset_records": config.min_subset_records,
        "min_unique_variants": config.min_unique_variants,
        "require_wildtype": config.require_wildtype,
    }
    trace.log(
        "ConditionSubsetAgent",
        "build_condition_controlled_subsets",
        "completed",
        candidate_subsets=len(subset_cards),
        retained_subsets=retained_subsets,
        retained_records=retained_records,
    )
    return subset_rows, subset_cards, metrics


def select_grouping_fields(canonical: pd.DataFrame, requested: list[str]) -> list[str]:
    candidates = requested or DEFAULT_CONDITION_FIELDS
    selected = []
    for field in candidates:
        if field not in canonical.columns:
            continue
        values = clean_group_value(canonical[field])
        meaningful = values[~values.str.lower().isin(PLACEHOLDERS)]
        if meaningful.empty:
            continue
        selected.append(field)
    return selected


def select_variant_field(df: pd.DataFrame) -> str:
    for field in VARIANT_FIELDS:
        if field in df.columns and clean_group_value(df[field]).nunique() > 1:
            return field
    return "record_id" if "record_id" in df.columns else ""


def first_available_text(df: pd.DataFrame, fields: list[str], index: pd.Index) -> pd.Series:
    for field in fields:
        if field in df.columns:
            values = df[field].fillna("").astype(str)
            if not values.str.strip().eq("").all():
                return values
    return pd.Series("", index=index)


def clean_group_value(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().replace({"": "unknown"})


def count_wildtype_records(group: pd.DataFrame) -> int:
    text_columns = [
        col
        for col in group.columns
        if normalize_name(col) in {"enzyme_type", "variant_type", "mutation", "mutant", "mutation_type"}
    ]
    if not text_columns:
        return 0
    text = group[text_columns].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
    return int(text.str.contains("wild|wt|wildtype|wild_type", regex=True).sum())


def condition_consistency(group: pd.DataFrame, grouping_fields: list[str]) -> float:
    if not grouping_fields:
        return 0.0
    consistent = 0
    for field in grouping_fields:
        if clean_group_value(group[field]).nunique(dropna=False) == 1:
            consistent += 1
    return round(consistent / len(grouping_fields), 6)


def build_construction_report(
    config: ConstructionConfig,
    source_profile: dict[str, Any],
    schema_mapping: dict[str, Any],
    subset_cards: pd.DataFrame,
    metrics: dict[str, Any],
    trace: AgentTrace,
) -> str:
    lines = [
        f"# {config.benchmark_name} Condition-Controlled Benchmark Construction",
        "",
        "## Status",
        "",
        f"- Status: `{metrics.get('status', 'blocked')}`",
        f"- Input table: `{config.input_table}`",
        f"- Selected table: `{source_profile.get('selected_table', '')}`",
        f"- Input records: {metrics.get('input_records', 0)}",
        f"- Candidate subsets: {metrics.get('candidate_subsets', 0)}",
        f"- Retained subsets: {metrics.get('retained_subsets', 0)}",
        f"- Retained records: {metrics.get('retained_records', 0)}",
        f"- Record retention rate: {float(metrics.get('record_retention_rate', 0.0)):.3f}",
        f"- Grouping fields: `{metrics.get('grouping_fields', '')}`",
        f"- Variant field: `{metrics.get('variant_field', '')}`",
        "",
        "## Schema Mapping",
        "",
        "| Canonical field | Source column | Confidence | Reason |",
        "|---|---|---:|---|",
    ]
    for item in schema_mapping.get("mappings", []):
        lines.append(
            f"| `{item['canonical_field']}` | `{item['source_column']}` | "
            f"{float(item['confidence']):.2f} | {item['reason']} |"
        )

    lines.extend(
        [
            "",
            "## Top Retained Subsets",
            "",
            "| Subset | Records | Unique variants | Label records | Conditions |",
            "|---|---:|---:|---:|---|",
        ]
    )
    if not subset_cards.empty:
        retained = subset_cards[subset_cards["retained"] == True].head(8)  # noqa: E712
        for _, row in retained.iterrows():
            condition_text = "; ".join(
                f"{col.removeprefix('group_')}={row[col]}"
                for col in subset_cards.columns
                if col.startswith("group_")
            )
            lines.append(
                f"| `{row['subset_id']}` | {int(row['n_records'])} | "
                f"{int(row['n_unique_variants'])} | {int(row['numeric_label_records'])} | "
                f"{condition_text} |"
            )
    lines.extend(
        [
            "",
            "## Trace Summary",
            "",
        ]
    )
    for event in trace.events:
        lines.append(f"- `{event.step}` `{event.agent}` {event.action}: {event.status}")
    lines.append("")
    return "\n".join(lines)
