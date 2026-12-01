"""Held-out benchmark adaptation experiment.

This module instantiates Argus agent roles as deterministic evidence
operations. It is designed for the MPEK held-out benchmark experiment, but the
implementation is intentionally generic enough to inspect any benchmark folder
containing CSV/TSV/Excel files plus papers or README-style documents.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from argus.core.contracts import AgentOutput, AgentTrace, EvidenceContract
from argus.core.workflow import AgentWorkflow
from .case_study import REQUIRED_COLUMNS
from .io_utils import ensure_dir, write_json, write_jsonl


TEXT_SUFFIXES = {".md", ".txt", ".rst"}
TABLE_SUFFIXES = {".csv", ".tsv", ".xlsx", ".xls", ".json", ".pkl", ".pickle"}
PAPER_SUFFIXES = {".pdf"}
ARCHIVE_SUFFIXES = {".zip", ".rar"}


@dataclass
class AdaptationConfig:
    benchmark_name: str = "MPEK"
    raw_dir: str = "data/raw/mpek"
    output_dir: str = "outputs/adaptation/mpek"
    max_preview_rows: int = 5
    max_files: int = 200
    run_audit_plan: bool = True


@dataclass
class TableCandidate:
    path: str
    table_id: str
    file_type: str
    rows: int
    columns: list[str]
    sheet_name: str = ""
    score: float = 0.0
    role_evidence: dict[str, list[str]] = field(default_factory=dict)
    read_error: str = ""


@dataclass
class ColumnMapping:
    canonical_field: str
    source_column: str
    confidence: float
    reason: str


@dataclass
class BenchmarkBundle:
    """Benchmark input bundle passed to adaptation agents.

    The bundle is intentionally benchmark-agnostic: it points to a raw evidence
    directory and records enough metadata for agents to leave auditable traces.
    """

    benchmark_name: str
    raw_dir: Path
    output_dir: Path
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: AdaptationConfig) -> "BenchmarkBundle":
        return cls(
            benchmark_name=config.benchmark_name,
            raw_dir=Path(config.raw_dir),
            output_dir=ensure_dir(config.output_dir),
            metadata={
                "max_preview_rows": config.max_preview_rows,
                "max_files": config.max_files,
                "run_audit_plan": config.run_audit_plan,
                "backend": "deterministic",
            },
        )


@dataclass
class AgentInput:
    bundle: BenchmarkBundle
    state: "AuditState"
    config: AdaptationConfig
    trace: AgentTrace


@dataclass
class AuditState:
    """Shared audit state passed between adaptation agents."""

    source_inventory: dict[str, Any] = field(default_factory=dict)
    table_candidates: list[TableCandidate] = field(default_factory=list)
    schema_mapping: dict[str, Any] = field(default_factory=dict)
    protocol_card: dict[str, Any] = field(default_factory=dict)
    evidence_result: dict[str, Any] = field(default_factory=dict)
    audit_plan: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    evidence_review: dict[str, Any] = field(default_factory=dict)
    repair_decision: dict[str, Any] = field(default_factory=dict)
    report: str = ""
    agent_outputs: list[AgentOutput] = field(default_factory=list)


class AdaptationAgent:
    """Base class for reproducible benchmark-adaptation agents."""

    name = "AdaptationAgent"
    contract = EvidenceContract(
        agent="AdaptationAgent",
        consumes=[],
        produces=[],
        guarantees=[],
    )

    def run(self, agent_input: AgentInput) -> AgentOutput:  # pragma: no cover - abstract method.
        raise NotImplementedError

    def output(self, state: AuditState, status: str, produced: dict[str, Any]) -> AgentOutput:
        result = AgentOutput(
            agent=self.name,
            status=status,
            produced=produced,
            contract=self.contract,
        )
        state.agent_outputs.append(result)
        return result


class ScopedAgentTrace:
    """Attribute internal tool events to one top-level agent."""

    def __init__(self, trace: AgentTrace, agent: str) -> None:
        self._trace = trace
        self.agent = agent

    @property
    def events(self) -> list[Any]:
        return self._trace.events

    def log(self, tool: str, action: str, status: str, **detail: Any) -> None:
        self._trace.log(self.agent, action, status, tool=tool, **detail)


class EvidenceReconstructionAgent(AdaptationAgent):
    """Reconstruct source, schema, protocol, and standardized evidence."""

    name = "EvidenceReconstructionAgent"
    contract = EvidenceContract(
        agent=name,
        consumes=["BenchmarkBundle.raw_dir"],
        produces=[
            "source_inventory",
            "table_candidates",
            "schema_mapping",
            "protocol_card",
            "argus_standard_evidence_table",
            "evidence_result",
        ],
        guarantees=[
            "Supported source files are classified and retained with provenance.",
            "Candidate tables are mapped to Argus semantic roles.",
            "Protocol evidence is separated from evaluation-only artifacts.",
            "The standardized evidence table is materialized when derivable.",
        ],
    )

    def run(self, agent_input: AgentInput) -> AgentOutput:
        state = agent_input.state
        trace = ScopedAgentTrace(agent_input.trace, self.name)
        state.source_inventory = build_source_inventory(
            agent_input.bundle.raw_dir,
            config=agent_input.config,
            trace=trace,
        )
        state.table_candidates = profile_table_candidates(state.source_inventory, trace=trace)
        state.schema_mapping = infer_schema_mapping(state.table_candidates, trace=trace)
        state.protocol_card = infer_protocol_card(
            state.source_inventory,
            state.table_candidates,
            state.schema_mapping,
            trace=trace,
        )
        state.evidence_result = build_evidence_table(
            state.schema_mapping,
            state.protocol_card,
            agent_input.bundle.output_dir,
            trace=trace,
        )
        return self.output(
            state,
            state.evidence_result.get("status", "blocked"),
            {
                "source_inventory": state.source_inventory,
                "table_candidate_count": len(state.table_candidates),
                "schema_mapping": state.schema_mapping,
                "protocol_card": state.protocol_card,
                "evidence_result": state.evidence_result,
            },
        )


class DependencyAnalysisAgent(AdaptationAgent):
    """Determine executable dependency rules and quantify audit readiness."""

    name = "DependencyAnalysisAgent"
    contract = EvidenceContract(
        agent=name,
        consumes=["evidence_result", "schema_mapping", "protocol_card"],
        produces=["audit_plan", "adaptation_metrics"],
        guarantees=[
            "Dependency rules are enabled only when their evidence requirements are satisfied.",
            "No leakage conclusion is emitted without record-level split assignments.",
        ],
    )

    def run(self, agent_input: AgentInput) -> AgentOutput:
        state = agent_input.state
        trace = ScopedAgentTrace(agent_input.trace, self.name)
        state.audit_plan = build_audit_plan(
            state.evidence_result,
            state.schema_mapping,
            state.protocol_card,
            trace=trace,
        )
        state.metrics = evaluate_adaptation_outputs(
            state.schema_mapping,
            state.evidence_result,
            state.protocol_card,
        )
        return self.output(
            state,
            state.metrics.get("status", "blocked"),
            {
                "audit_plan": state.audit_plan,
                "metrics": state.metrics,
            },
        )


class EvidenceCriticAgent(AdaptationAgent):
    """Independently decide whether the reconstructed evidence supports an audit."""

    name = "EvidenceCriticAgent"
    contract = EvidenceContract(
        agent=name,
        consumes=[
            "schema_mapping",
            "protocol_card",
            "evidence_result",
            "audit_plan",
            "adaptation_metrics",
        ],
        produces=["evidence_review"],
        guarantees=[
            "Audit execution is accepted only when evidence and protocol requirements are met.",
            "Missing evidence is surfaced as a review request rather than a leakage verdict.",
        ],
    )

    def run(self, agent_input: AgentInput) -> AgentOutput:
        state = agent_input.state
        readiness = state.metrics.get("audit_readiness", "blocked")
        if state.metrics.get("status") != "completed":
            decision = "blocked_input"
            missing = ["readable benchmark evidence"]
            status = "blocked"
        elif readiness == "ready":
            decision = "accept_for_dependency_audit"
            missing = []
            status = "completed"
        else:
            decision = "request_additional_evidence"
            missing = ["record-level train-test assignments or fold identifiers"]
            status = "completed"
        state.evidence_review = {
            "status": status,
            "decision": decision,
            "audit_readiness": readiness,
            "missing_evidence": missing,
            "enabled_rules": state.audit_plan.get("enabled_rules", []),
        }
        agent_input.trace.log(
            self.name,
            "review_evidence_sufficiency",
            status,
            decision=decision,
            audit_readiness=readiness,
            missing_evidence=missing,
        )
        return self.output(state, status, {"evidence_review": state.evidence_review})


class BenchmarkRepairAgent(AdaptationAgent):
    """Choose a repair disposition and emit the traceable adaptation report."""

    name = "BenchmarkRepairAgent"
    contract = EvidenceContract(
        agent=name,
        consumes=[
            "source_inventory",
            "schema_mapping",
            "protocol_card",
            "audit_plan",
            "adaptation_metrics",
            "evidence_review",
        ],
        produces=["repair_decision", "adaptation_report", "agent_trace"],
        guarantees=[
            "Repair is attempted only after evidence review.",
            "The final report is generated from typed shared audit state.",
        ],
    )

    def run(self, agent_input: AgentInput) -> AgentOutput:
        state = agent_input.state
        critic_decision = state.evidence_review.get("decision", "blocked_input")
        if critic_decision == "accept_for_dependency_audit":
            disposition = "audit_ready_no_repair_applied"
        elif critic_decision == "request_additional_evidence":
            disposition = "repair_deferred_missing_protocol_evidence"
        else:
            disposition = "repair_blocked_missing_input"
        state.repair_decision = {
            "disposition": disposition,
            "repair_applied": False,
            "reason": critic_decision,
        }
        agent_input.trace.log(
            self.name,
            "decide_repair_and_reporting",
            "completed" if state.metrics.get("status") == "completed" else "blocked",
            **state.repair_decision,
        )
        state.report = build_adaptation_report(
            config=agent_input.config,
            source_inventory=state.source_inventory,
            table_candidates=state.table_candidates,
            schema_mapping=state.schema_mapping,
            protocol_card=state.protocol_card,
            evidence_result=state.evidence_result,
            audit_plan=state.audit_plan,
            metrics=state.metrics,
            trace=agent_input.trace,
        )
        return self.output(
            state,
            state.metrics.get("status", "blocked"),
            {
                "repair_decision": state.repair_decision,
                "report_chars": len(state.report),
                "trace_events": len(agent_input.trace.events),
            },
        )


def build_default_adaptation_agents() -> list[AdaptationAgent]:
    """Return the generic adaptation agent workflow used in paper experiments."""

    return [
        EvidenceReconstructionAgent(),
        DependencyAnalysisAgent(),
        EvidenceCriticAgent(),
        BenchmarkRepairAgent(),
    ]


def run_adaptation_experiment(config: AdaptationConfig) -> dict[str, Any]:
    """Run a deterministic held-out benchmark adaptation experiment."""

    bundle = BenchmarkBundle.from_config(config)
    output_dir = bundle.output_dir
    trace = AgentTrace()
    state = AuditState()
    agent_input = AgentInput(bundle=bundle, state=state, config=config, trace=trace)

    workflow = AgentWorkflow(
        name="held_out_benchmark_adaptation",
        agents=build_default_adaptation_agents(),
        backend="deterministic",
    )
    workflow_run = workflow.run(agent_input)

    artifacts = {
        "source_inventory": output_dir / "source_inventory.json",
        "table_candidates": output_dir / "table_candidates.csv",
        "schema_mapping_pred": output_dir / "schema_mapping_pred.json",
        "protocol_card_pred": output_dir / "protocol_card_pred.json",
        "argus_standard_evidence_table": output_dir / "argus_standard_evidence_table.csv",
        "audit_plan": output_dir / "audit_plan.json",
        "adaptation_metrics": output_dir / "adaptation_metrics.csv",
        "evidence_review": output_dir / "evidence_review.json",
        "repair_decision": output_dir / "repair_decision.json",
        "agent_contracts": output_dir / "agent_contracts.json",
        "agent_outputs": output_dir / "agent_outputs.json",
        "agent_trace": output_dir / "agent_trace.jsonl",
        "adaptation_report": output_dir / "adaptation_report.md",
    }

    write_json(artifacts["source_inventory"], state.source_inventory)
    write_json(
        artifacts["schema_mapping_pred"],
        state.schema_mapping,
    )
    write_json(artifacts["protocol_card_pred"], state.protocol_card)
    write_json(artifacts["audit_plan"], state.audit_plan)
    write_json(artifacts["evidence_review"], state.evidence_review)
    write_json(artifacts["repair_decision"], state.repair_decision)
    write_json(artifacts["agent_contracts"], workflow_run.contracts)
    write_json(artifacts["agent_outputs"], workflow_run.outputs)
    write_jsonl(artifacts["agent_trace"], trace.to_rows())

    candidate_rows = [asdict(candidate) for candidate in state.table_candidates]
    pd.DataFrame(candidate_rows).to_csv(artifacts["table_candidates"], index=False)
    pd.DataFrame([state.metrics]).to_csv(artifacts["adaptation_metrics"], index=False)
    artifacts["adaptation_report"].write_text(state.report, encoding="utf-8")

    final = {
        "benchmark_name": config.benchmark_name,
        "raw_dir": str(bundle.raw_dir),
        "output_dir": str(output_dir),
        "status": state.metrics["status"],
        "artifacts": {key: str(value) for key, value in artifacts.items()},
        "metrics": state.metrics,
        "selected_table": state.schema_mapping.get("selected_table", {}),
        "workflow": {
            "name": workflow_run.name,
            "backend": workflow_run.backend,
            "status": workflow_run.status,
            "agent_count": len(workflow_run.outputs),
        },
        "agent_contracts": [asdict(contract) for contract in workflow_run.contracts],
    }
    write_json(output_dir / "adaptation_run_report.json", final)
    return final


def build_source_inventory(raw_dir: Path, config: AdaptationConfig, trace: AgentTrace) -> dict[str, Any]:
    """Source agent: list files and classify their audit role."""

    if not raw_dir.exists():
        trace.log(
            "SourceInventoryAgent",
            "scan_raw_dir",
            "missing",
            raw_dir=str(raw_dir),
        )
        return {
            "benchmark_name": config.benchmark_name,
            "raw_dir": str(raw_dir),
            "exists": False,
            "files": [],
            "summary": {
                "total_files": 0,
                "table_files": 0,
                "paper_files": 0,
                "text_files": 0,
            },
        }

    extract_root = ensure_dir(Path(config.output_dir) / "extracted_sources")
    extracted = extract_archives(raw_dir, extract_root, trace=trace, max_files=config.max_files)
    scan_roots = [raw_dir]
    if extracted:
        scan_roots.append(extract_root)

    files = []
    seen_paths: set[str] = set()
    for scan_root in scan_roots:
        for path in sorted(item for item in scan_root.rglob("*") if item.is_file()):
            path_key = str(path.resolve())
            if path_key in seen_paths:
                continue
            seen_paths.add(path_key)
            if len(files) >= config.max_files:
                break
            suffix = path.suffix.lower()
            if suffix in TABLE_SUFFIXES:
                role = "table"
            elif suffix in PAPER_SUFFIXES:
                role = "paper"
            elif suffix in TEXT_SUFFIXES:
                role = "text"
            elif suffix in ARCHIVE_SUFFIXES:
                role = "archive"
            else:
                role = "other"
                if suffix == ".docx":
                    role = "text"
            try:
                relative_path = str(path.relative_to(raw_dir))
            except ValueError:
                relative_path = f"extracted_sources/{path.relative_to(extract_root)}"
            files.append(
                {
                    "path": str(path),
                    "relative_path": relative_path,
                    "suffix": suffix,
                    "role": role,
                    "size_bytes": path.stat().st_size,
                }
            )
        if len(files) >= config.max_files:
            break

    summary = {
        "total_files": len(files),
        "table_files": sum(item["role"] == "table" for item in files),
        "paper_files": sum(item["role"] == "paper" for item in files),
        "text_files": sum(item["role"] == "text" for item in files),
        "archive_files": sum(item["role"] == "archive" for item in files),
        "extracted_archives": len(extracted),
    }
    trace.log("SourceInventoryAgent", "scan_raw_dir", "completed", raw_dir=str(raw_dir), **summary)
    return {
        "benchmark_name": config.benchmark_name,
        "raw_dir": str(raw_dir),
        "exists": True,
        "extracted_root": str(extract_root),
        "extracted_archives": extracted,
        "files": files,
        "summary": summary,
    }


def extract_archives(raw_dir: Path, extract_root: Path, trace: AgentTrace, max_files: int) -> list[dict[str, Any]]:
    """Extract zip/rar archives into the adaptation output directory."""

    extracted: list[dict[str, Any]] = []
    seen: set[str] = set()
    for _round in range(3):
        archive_paths = [
            path
            for root in [raw_dir, extract_root]
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in ARCHIVE_SUFFIXES and str(path.resolve()) not in seen
        ]
        if not archive_paths:
            break
        for archive_path in archive_paths[:max_files]:
            seen.add(str(archive_path.resolve()))
            target = ensure_dir(extract_root / safe_stem(archive_path))
            try:
                extract_archive(archive_path, target)
                extracted.append({"archive": str(archive_path), "target": str(target), "status": "extracted"})
                trace.log("SourceInventoryAgent", "extract_archive", "completed", archive=str(archive_path), target=str(target))
            except Exception as exc:  # pragma: no cover - depends on local archive tools.
                extracted.append({"archive": str(archive_path), "target": str(target), "status": "error", "error": str(exc)})
                trace.log("SourceInventoryAgent", "extract_archive", "error", archive=str(archive_path), error=str(exc))
    return extracted


def extract_archive(archive_path: Path, target: Path) -> None:
    suffix = archive_path.suffix.lower()
    if suffix == ".zip":
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(target)
        return
    if suffix == ".rar":
        bsdtar = shutil.which("bsdtar")
        if not bsdtar:
            raise RuntimeError("RAR archive requires bsdtar on PATH")
        subprocess.run([bsdtar, "-xf", str(archive_path), "-C", str(target)], check=True)
        return
    raise ValueError(f"Unsupported archive suffix: {suffix}")


def safe_stem(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem).strip("_") or "archive"


def profile_table_candidates(source_inventory: dict[str, Any], trace: AgentTrace) -> list[TableCandidate]:
    """Source/schema agents: read candidate data tables and collect columns."""

    candidates: list[TableCandidate] = []
    for file_info in source_inventory.get("files", []):
        if file_info.get("role") != "table":
            continue
        path = Path(file_info["path"])
        suffix = path.suffix.lower()
        try:
            frames = read_table_file(path, suffix)
        except Exception as exc:  # pragma: no cover - depends on external files.
            candidates.append(
                TableCandidate(
                    path=str(path),
                    table_id=path.stem,
                    file_type=suffix,
                    rows=0,
                    columns=[],
                    read_error=str(exc),
                )
            )
            trace.log("SourceInventoryAgent", "read_table", "error", path=str(path), error=str(exc))
            continue

        for table_id, df in frames.items():
            columns = [str(col) for col in df.columns]
            role_evidence = column_role_evidence(columns)
            score = score_table_candidate(df, role_evidence)
            candidates.append(
                TableCandidate(
                    path=str(path),
                    table_id=table_id,
                    file_type=suffix,
                    rows=int(len(df)),
                    columns=columns,
                    sheet_name=table_id if suffix in {".xlsx", ".xls"} else "",
                    score=score,
                    role_evidence=role_evidence,
                )
            )

    candidates.sort(key=lambda item: (item.score, item.rows), reverse=True)
    trace.log(
        "SchemaAgent",
        "profile_table_candidates",
        "completed",
        candidates=len(candidates),
        selected=candidates[0].table_id if candidates else "",
    )
    return candidates


def read_table_file(path: Path, suffix: str) -> dict[str, pd.DataFrame]:
    """Read a supported table file into one or more DataFrames."""

    if suffix == ".csv":
        return {path.stem: pd.read_csv(path, low_memory=False)}
    if suffix == ".tsv":
        return {path.stem: pd.read_csv(path, sep="\t", low_memory=False)}
    if suffix in {".xlsx", ".xls"}:
        sheets = pd.read_excel(path, sheet_name=None)
        return {str(sheet): df for sheet, df in sheets.items() if len(df.columns) > 0}
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return {path.stem: pd.DataFrame(raw)}
        if isinstance(raw, dict):
            frames = {}
            for key, value in raw.items():
                if isinstance(value, list):
                    frames[str(key)] = pd.DataFrame(value)
            if frames:
                return frames
            return {path.stem: pd.json_normalize(raw)}
    if suffix in {".pkl", ".pickle"}:
        obj = pd.read_pickle(path)
        if isinstance(obj, pd.DataFrame):
            return {path.stem: obj}
        return {path.stem: pd.DataFrame(obj)}
    raise ValueError(f"Unsupported table suffix: {suffix}")


def infer_schema_mapping(candidates: list[TableCandidate], trace: AgentTrace) -> dict[str, Any]:
    """Schema/entity agents: map source columns to Argus-standard fields."""

    if not candidates:
        trace.log("SchemaAgent", "infer_schema_mapping", "blocked", reason="no_table_candidates")
        return {
            "status": "blocked",
            "reason": "No readable table candidates found.",
            "selected_table": {},
            "mappings": [],
            "missing_required_fields": sorted(REQUIRED_COLUMNS),
        }

    selected = candidates[0]
    mappings = infer_column_mappings(selected.columns)
    mapped_fields = {item.canonical_field for item in mappings}
    missing = sorted(REQUIRED_COLUMNS - mapped_fields)
    trace.log(
        "SchemaAgent",
        "infer_schema_mapping",
        "completed",
        selected_table=selected.table_id,
        mapped_fields=len(mapped_fields),
        missing_required_fields=missing,
    )
    return {
        "status": "completed",
        "selected_table": asdict(selected),
        "mappings": [asdict(item) for item in mappings],
        "mapped_fields": sorted(mapped_fields),
        "missing_required_fields": missing,
    }


def infer_protocol_card(
    source_inventory: dict[str, Any],
    candidates: list[TableCandidate],
    schema_mapping: dict[str, Any],
    trace: AgentTrace,
) -> dict[str, Any]:
    """Protocol agent: infer split/fold evidence from files and columns."""

    mappings = {item["canonical_field"]: item["source_column"] for item in schema_mapping.get("mappings", [])}
    files = source_inventory.get("files", [])
    file_names = " ".join(item.get("relative_path", "").lower() for item in files)
    selected = schema_mapping.get("selected_table", {})

    split_col = mappings.get("split")
    fold_col = mappings.get("fold")
    protocol_type = "unknown"
    reproducibility_status = "not_assessed"
    evidence = []
    split_signals, evaluation_signals, history_signals = collect_protocol_file_signals(candidates)
    if split_col:
        protocol_type = "released_split_column"
        reproducibility_status = "released_assignments_available"
        evidence.append(f"Detected split column: {split_col}")
    elif fold_col:
        protocol_type = "released_fold_column"
        reproducibility_status = "released_fold_assignments_available"
        evidence.append(f"Detected fold column: {fold_col}")
    elif has_train_test_signal_pair(split_signals):
        protocol_type = "released_split_tables"
        reproducibility_status = "candidate_record_level_split_tables_available"
        signal_text = ", ".join(f"{item['split']}:{item['table_id']}" for item in split_signals[:6])
        evidence.append(f"Detected record-level split table candidates: {signal_text}")
    elif evaluation_signals:
        protocol_type = "published_evaluation_tables_without_train_assignments"
        reproducibility_status = "partial_protocol_evidence"
        signal_text = ", ".join(f"{item['split']}:{item['table_id']}" for item in evaluation_signals[:6])
        evidence.append(f"Detected record-level evaluation table candidates: {signal_text}")
    elif candidates:
        protocol_type = "no_explicit_split_detected"
        reproducibility_status = "requires_manual_or_agent_review"
        evidence.append("No split/fold column or split file token was detected.")
        if history_signals:
            signal_text = ", ".join(item["table_id"] for item in history_signals[:6])
            evidence.append(
                "Ignored train/test/validation tokens found only in metric-history files: "
                f"{signal_text}"
            )

    random_tokens = ["seed", "random", "shuffle", "kfold", "split"]
    if any(token in file_names for token in random_tokens):
        evidence.append("File names contain randomization/protocol tokens: seed/random/shuffle/kfold/split.")

    trace.log(
        "ProtocolAgent",
        "infer_protocol_card",
        "completed" if candidates else "blocked",
        protocol_type=protocol_type,
        reproducibility_status=reproducibility_status,
    )
    return {
        "status": "completed" if candidates else "blocked",
        "protocol_type": protocol_type,
        "reproducibility_status": reproducibility_status,
        "split_column": split_col or "",
        "fold_column": fold_col or "",
        "selected_table": selected.get("table_id", ""),
        "evidence": evidence,
        "split_file_signals": split_signals,
        "evaluation_file_signals": evaluation_signals,
        "ignored_history_signals": history_signals,
    }


def build_evidence_table(
    schema_mapping: dict[str, Any],
    protocol_card: dict[str, Any],
    output_dir: Path,
    trace: AgentTrace,
) -> dict[str, Any]:
    """Evidence table agent: materialize an Argus-standard evidence table."""

    selected = schema_mapping.get("selected_table", {})
    if not selected:
        path = output_dir / "argus_standard_evidence_table.csv"
        empty = pd.DataFrame(columns=sorted(REQUIRED_COLUMNS | {"fold", "label_value", "sequence", "substrate_smiles"}))
        empty.to_csv(path, index=False)
        trace.log("EvidenceTableAgent", "build_evidence_table", "blocked", reason="no_selected_table")
        return {
            "status": "blocked",
            "path": str(path),
            "rows": 0,
            "columns": list(empty.columns),
            "record_retention_rate": 0.0,
            "required_field_coverage": 0.0,
        }

    frames = read_table_file(Path(selected["path"]), selected["file_type"])
    table_id = selected["table_id"]
    source_df = frames.get(table_id)
    if source_df is None:
        source_df = next(iter(frames.values()))

    mapping = {item["canonical_field"]: item["source_column"] for item in schema_mapping.get("mappings", [])}
    evidence = pd.DataFrame(index=source_df.index)
    evidence["record_id"] = (
        source_df[mapping["record_id"]].astype(str)
        if "record_id" in mapping
        else [f"{protocol_card.get('selected_table', 'MPEK')}_{i:05d}" for i in range(len(source_df))]
    )
    evidence["split"] = normalize_split_series(source_df[mapping["split"]]) if "split" in mapping else ""
    if "fold" in mapping:
        evidence["fold"] = source_df[mapping["fold"]].astype(str)

    sequence = source_df[mapping["sequence"]].fillna("").astype(str) if "sequence" in mapping else pd.Series("", index=source_df.index)
    substrate = (
        source_df[mapping["substrate_smiles"]].fillna("").astype(str)
        if "substrate_smiles" in mapping
        else source_df[mapping["substrate_name"]].fillna("").astype(str)
        if "substrate_name" in mapping
        else pd.Series("", index=source_df.index)
    )
    ec_number = source_df[mapping["ec_number"]].fillna("").astype(str) if "ec_number" in mapping else pd.Series("", index=source_df.index)
    organism = source_df[mapping["organism"]].fillna("").astype(str) if "organism" in mapping else pd.Series("", index=source_df.index)

    evidence["enzyme_id"] = (
        source_df[mapping["enzyme_id"]].fillna("").astype(str)
        if "enzyme_id" in mapping
        else "seq_" + sequence.map(stable_hash).str[:12]
    )
    evidence["sequence"] = sequence
    evidence["sequence_cluster"] = (
        source_df[mapping["sequence_cluster"]].fillna("").astype(str)
        if "sequence_cluster" in mapping
        else "exact_seq_" + sequence.map(stable_hash).str[:12]
    )
    evidence["substrate_id"] = (
        source_df[mapping["substrate_id"]].fillna("").astype(str)
        if "substrate_id" in mapping
        else "substrate_" + substrate.map(stable_hash).str[:12]
    )
    evidence["substrate_name"] = source_df[mapping["substrate_name"]].fillna("").astype(str) if "substrate_name" in mapping else ""
    evidence["substrate_smiles"] = source_df[mapping["substrate_smiles"]].fillna("").astype(str) if "substrate_smiles" in mapping else substrate
    evidence["ec_number"] = ec_number
    evidence["organism"] = organism
    evidence["reaction_id"] = (
        source_df[mapping["reaction_id"]].fillna("").astype(str)
        if "reaction_id" in mapping
        else "rxn_" + (ec_number + "::" + substrate).map(stable_hash).str[:16]
    )
    evidence["source_doi"] = source_df[mapping["source_doi"]].fillna("").astype(str) if "source_doi" in mapping else "source_unknown"
    evidence["source_pmid"] = source_df[mapping["source_pmid"]].fillna("").astype(str) if "source_pmid" in mapping else ""
    evidence["campaign_id"] = (
        source_df[mapping["campaign_id"]].fillna("").astype(str)
        if "campaign_id" in mapping
        else "campaign_" + (evidence["source_doi"] + "::" + ec_number + "::" + organism).map(stable_hash).str[:12]
    )
    evidence["assay_id"] = (
        source_df[mapping["assay_id"]].fillna("").astype(str)
        if "assay_id" in mapping
        else build_assay_ids(source_df, mapping)
    )
    evidence["label_pipeline_id"] = (
        source_df[mapping["label_pipeline_id"]].fillna("").astype(str)
        if "label_pipeline_id" in mapping
        else f"{protocol_card.get('selected_table', 'MPEK')}_label_pipeline"
    )
    evidence["label_value"] = source_df[mapping["label_value"]] if "label_value" in mapping else ""
    evidence["label_name"] = infer_label_name(mapping.get("label_value", ""))
    if "ph" in mapping:
        evidence["ph"] = source_df[mapping["ph"]].fillna("").astype(str)
    if "temperature" in mapping:
        evidence["temperature"] = source_df[mapping["temperature"]].fillna("").astype(str)
    if "assay_method" in mapping:
        evidence["assay_method"] = source_df[mapping["assay_method"]].fillna("").astype(str)
    evidence["source_table_id"] = protocol_card.get("selected_table", "")
    evidence["source_file"] = selected.get("path", "")

    if evidence["split"].eq("").all() and "fold" in evidence.columns:
        evidence["split"] = "fold_" + evidence["fold"].astype(str)

    path = output_dir / "argus_standard_evidence_table.csv"
    evidence.to_csv(path, index=False)
    required_coverage = len(REQUIRED_COLUMNS & set(evidence.columns)) / len(REQUIRED_COLUMNS)
    field_quality = summarize_required_field_quality(evidence)
    required_value_coverage = required_value_field_coverage(field_quality)
    mapped_required_fields = REQUIRED_COLUMNS & set(mapping)
    derived_required_fields = (REQUIRED_COLUMNS & set(evidence.columns)) - mapped_required_fields
    trace.log(
        "EvidenceTableAgent",
        "build_evidence_table",
        "completed",
        rows=len(evidence),
        columns=len(evidence.columns),
        required_column_coverage=required_coverage,
        required_value_coverage=required_value_coverage,
    )
    return {
        "status": "completed",
        "path": str(path),
        "rows": int(len(evidence)),
        "columns": list(evidence.columns),
        "record_retention_rate": 1.0,
        "required_field_coverage": round(required_coverage, 6),
        "required_value_coverage": round(required_value_coverage, 6),
        "field_quality": field_quality,
        "source_native_required_fields": sorted(mapped_required_fields),
        "derived_required_fields": sorted(derived_required_fields),
    }


def build_audit_plan(
    evidence_result: dict[str, Any],
    schema_mapping: dict[str, Any],
    protocol_card: dict[str, Any],
    trace: AgentTrace,
) -> dict[str, Any]:
    """Leakage/risk agents: state which Argus rules are executable."""

    if evidence_result.get("status") != "completed":
        trace.log("LeakageReadinessAgent", "build_audit_plan", "blocked", reason=evidence_result.get("status"))
        return {
            "status": "blocked",
            "enabled_rules": [],
            "blocked_rules": ["L1-L7"],
            "reason": "Evidence table was not generated.",
        }

    evidence_columns = set(evidence_result.get("columns", []))
    field_quality = evidence_result.get("field_quality", {})
    rules = {
        "L1_exact_duplicate": {"enzyme_id", "substrate_id", "reaction_id", "assay_id", "source_doi", "label_pipeline_id", "label_value"},
        "L2_near_duplicate_entity": {"enzyme_id", "substrate_id"},
        "L3_homology": {"sequence_cluster"},
        "L4_experimental_campaign": {"campaign_id"},
        "L5_label_construction": {"label_pipeline_id"},
        "L6_assay_context": {"assay_id"},
        "L7_literature_source": {"source_doi"},
    }
    available = []
    blocked = {}
    for rule, fields in rules.items():
        missing = sorted(fields - evidence_columns)
        uninformative = sorted(
            field
            for field in fields
            if field in REQUIRED_COLUMNS
            and field in evidence_columns
            and field_quality.get(field, {}).get("status") == "uninformative"
        )
        if missing or uninformative:
            blocked[rule] = {"missing": missing, "uninformative": uninformative}
        else:
            available.append(rule)

    split_quality = field_quality.get("split", {})
    has_split_assignments = split_quality.get("status") in {"available", "partial"}
    enabled = available if has_split_assignments else []
    audit_execution_status = "ready" if has_split_assignments else "blocked_no_split_assignments"

    trace.log(
        "LeakageReadinessAgent",
        "build_audit_plan",
        "completed",
        enabled_rules=len(enabled),
        blocked_rules=len(blocked),
    )
    return {
        "status": "completed",
        "protocol_type": protocol_card.get("protocol_type", ""),
        "enabled_rules": enabled,
        "potential_rules_if_split_available": available,
        "blocked_rules": blocked,
        "audit_execution_status": audit_execution_status,
        "audit_execution_note": (
            "Run audit_csv_benchmark.py only when record-level split assignments are available. "
            "If only folds are present, run fold-wise dependency auditing."
        ),
    }


def evaluate_adaptation_outputs(
    schema_mapping: dict[str, Any],
    evidence_result: dict[str, Any],
    protocol_card: dict[str, Any],
) -> dict[str, Any]:
    """Compute adaptation-level metrics for paper reporting."""

    mapped = set(schema_mapping.get("mapped_fields", []))
    direct_required_coverage = len(REQUIRED_COLUMNS & mapped) / len(REQUIRED_COLUMNS)
    evidence_columns = set(evidence_result.get("columns", []))
    status = "completed" if evidence_result.get("status") == "completed" else "blocked"
    if status == "completed" and int(evidence_result.get("rows", 0)) > 0:
        evidence_required_coverage = len(REQUIRED_COLUMNS & evidence_columns) / len(REQUIRED_COLUMNS)
    else:
        evidence_required_coverage = 0.0
    evidence_required_value_coverage = float(evidence_result.get("required_value_coverage", 0.0))
    if status == "completed" and evidence_required_coverage < 0.55:
        status = "partial"
    audit_readiness = "blocked"
    if status == "completed":
        split_quality = evidence_result.get("field_quality", {}).get("split", {})
        if split_quality.get("status") in {"available", "partial"}:
            audit_readiness = "ready"
        else:
            audit_readiness = "schema_ready_protocol_needs_review"
    return {
        "status": status,
        "schema_required_field_coverage": round(direct_required_coverage, 6),
        "evidence_required_field_coverage": round(evidence_required_coverage, 6),
        "evidence_required_value_coverage": round(evidence_required_value_coverage, 6),
        "mapped_semantic_fields": len(mapped),
        "mapped_required_fields": len(REQUIRED_COLUMNS & mapped),
        "required_fields": len(REQUIRED_COLUMNS),
        "missing_required_fields": ";".join(schema_mapping.get("missing_required_fields", [])),
        "evidence_rows": evidence_result.get("rows", 0),
        "record_retention_rate": evidence_result.get("record_retention_rate", 0.0),
        "protocol_type": protocol_card.get("protocol_type", "unknown"),
        "protocol_reproducibility_status": protocol_card.get("reproducibility_status", "unknown"),
        "audit_readiness": audit_readiness,
    }


def build_adaptation_report(
    config: AdaptationConfig,
    source_inventory: dict[str, Any],
    table_candidates: list[TableCandidate],
    schema_mapping: dict[str, Any],
    protocol_card: dict[str, Any],
    evidence_result: dict[str, Any],
    audit_plan: dict[str, Any],
    metrics: dict[str, Any],
    trace: AgentTrace,
) -> str:
    """Reporting agent: write a human-readable benchmark adaptation report."""

    selected = schema_mapping.get("selected_table", {})
    mappings = schema_mapping.get("mappings", [])
    lines = [
        f"# {config.benchmark_name} Held-out Benchmark Adaptation Report",
        "",
        "## Status",
        "",
        f"- Status: `{metrics['status']}`",
        f"- Raw directory: `{config.raw_dir}`",
        f"- Source files: {source_inventory.get('summary', {}).get('total_files', 0)}",
        f"- Table candidates: {len(table_candidates)}",
        f"- Selected table: `{selected.get('table_id', '')}`",
        f"- Evidence rows: {evidence_result.get('rows', 0)}",
        f"- Mapped semantic fields: {metrics['mapped_semantic_fields']}",
        f"- Source-native required-field coverage: {metrics['schema_required_field_coverage']:.3f}",
        f"- Evidence-table required-field coverage: {metrics['evidence_required_field_coverage']:.3f}",
        f"- Evidence-table non-placeholder required-field coverage: {metrics['evidence_required_value_coverage']:.3f}",
        f"- Audit readiness: `{metrics['audit_readiness']}`",
        "",
        "## Protocol Card",
        "",
        f"- Protocol type: `{protocol_card.get('protocol_type', '')}`",
        f"- Reproducibility status: `{protocol_card.get('reproducibility_status', '')}`",
        f"- Split column: `{protocol_card.get('split_column', '')}`",
        f"- Fold column: `{protocol_card.get('fold_column', '')}`",
        "",
        "Protocol evidence:",
        "",
    ]
    lines.extend(f"- {item}" for item in protocol_card.get("evidence", []))
    lines.extend(
        [
            "",
            "## Top Table Candidates",
            "",
            "| Rank | Table | Rows | Score | File |",
            "|---:|---|---:|---:|---|",
        ]
    )
    for rank, candidate in enumerate(table_candidates[:8], start=1):
        lines.append(
            f"| {rank} | `{candidate.table_id}` | {candidate.rows} | "
            f"{candidate.score:.3f} | `{Path(candidate.path).name}` |"
        )
    lines.extend(
        [
            "",
            "## Schema Mapping",
            "",
            "| Argus field | Source column | Confidence | Reason |",
            "|---|---|---:|---|",
        ]
    )
    for item in mappings:
        lines.append(
            f"| `{item['canonical_field']}` | `{item['source_column']}` | "
            f"{float(item['confidence']):.2f} | {item['reason']} |"
        )
    lines.extend(
        [
            "",
            "## Missing Required Fields",
            "",
            ", ".join(f"`{field}`" for field in schema_mapping.get("missing_required_fields", [])) or "None",
            "",
            "Source-native required fields: "
            + (", ".join(f"`{field}`" for field in evidence_result.get("source_native_required_fields", [])) or "None"),
            "",
            "Materialized required fields without source-native columns: "
            + (", ".join(f"`{field}`" for field in evidence_result.get("derived_required_fields", [])) or "None"),
            "",
            "## Required Field Quality",
            "",
            "| Field | Status | Non-placeholder fraction |",
            "|---|---|---:|",
        ]
    )
    for field, quality in evidence_result.get("field_quality", {}).items():
        lines.append(
            f"| `{field}` | `{quality.get('status', '')}` | "
            f"{float(quality.get('non_placeholder_fraction', 0.0)):.3f} |"
        )
    lines.extend(
        [
            "",
            "## Audit Plan",
            "",
            f"- Audit execution status: `{audit_plan.get('audit_execution_status', '')}`",
            f"- Enabled rules: {', '.join(audit_plan.get('enabled_rules', [])) or 'None'}",
            f"- Potential rules if split available: {', '.join(audit_plan.get('potential_rules_if_split_available', [])) or 'None'}",
            f"- Blocked rules: {', '.join(audit_plan.get('blocked_rules', {}).keys()) if isinstance(audit_plan.get('blocked_rules'), dict) else ', '.join(audit_plan.get('blocked_rules', []))}",
            "",
            "## Trace Summary",
            "",
        ]
    )
    for event in trace.events:
        lines.append(f"- `{event.step}` `{event.agent}` {event.action}: {event.status}")
    lines.append("")
    return "\n".join(lines)


def column_role_evidence(columns: list[str]) -> dict[str, list[str]]:
    roles: dict[str, list[str]] = {}
    for col in columns:
        canonical, confidence, _reason = infer_column_role(col)
        if canonical:
            roles.setdefault(canonical, []).append(col)
    return roles


def score_table_candidate(df: pd.DataFrame, role_evidence: dict[str, list[str]]) -> float:
    required_hits = len(REQUIRED_COLUMNS & set(role_evidence))
    label_bonus = 2 if "label_value" in role_evidence else 0
    row_bonus = min(math.log10(max(len(df), 1) + 1), 4.0)
    protocol_bonus = 2 if ("split" in role_evidence or "fold" in role_evidence) else 0
    return round(required_hits + label_bonus + protocol_bonus + row_bonus, 6)


def collect_protocol_file_signals(
    candidates: list[TableCandidate],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Collect split/evaluation hints without treating metric histories as splits."""

    split_signals: list[dict[str, str]] = []
    evaluation_signals: list[dict[str, str]] = []
    history_signals: list[dict[str, str]] = []
    for candidate in candidates:
        text = f"{Path(candidate.path).as_posix()} {candidate.table_id} {candidate.sheet_name}".lower()
        split = detect_split_token(text)
        if not split:
            continue
        signal = {
            "split": split,
            "table_id": candidate.table_id,
            "path": candidate.path,
        }
        if is_metric_history_candidate(candidate):
            history_signals.append(signal)
            continue
        if not is_record_level_candidate(candidate):
            continue
        if split == "test" and ("dataset" in text or "holdout" in text or "external" in text):
            evaluation_signals.append(signal)
        else:
            split_signals.append(signal)
    return split_signals, evaluation_signals, history_signals


def detect_split_token(text: str) -> str:
    if re.search(r"\btrain(?:ing)?\b", text):
        return "train"
    if re.search(r"\btest(?:ing)?\b", text):
        return "test"
    if re.search(r"\bvalid(?:ation)?\b|\bdev\b", text):
        return "val"
    return ""


def has_train_test_signal_pair(signals: list[dict[str, str]]) -> bool:
    splits = {item["split"] for item in signals}
    return "train" in splits and "test" in splits


def is_record_level_candidate(candidate: TableCandidate) -> bool:
    roles = set(candidate.role_evidence)
    entity_roles = roles & {"sequence", "enzyme_id", "substrate_name", "substrate_smiles", "ec_number", "organism"}
    return "label_value" in roles and len(entity_roles) >= 2 and candidate.rows > 0


def is_metric_history_candidate(candidate: TableCandidate) -> bool:
    columns = {normalize_name(col) for col in candidate.columns}
    history_tokens = {"loss", "rmse", "mae", "r2", "epoch", "history"}
    has_history_metric = any(any(token in col for token in history_tokens) for col in columns)
    roles = set(candidate.role_evidence)
    lacks_record_entities = not (roles & {"sequence", "enzyme_id", "substrate_name", "substrate_smiles", "ec_number"})
    return has_history_metric and lacks_record_entities


def infer_column_mappings(columns: list[str]) -> list[ColumnMapping]:
    best: dict[str, ColumnMapping] = {}
    for col in columns:
        canonical, confidence, reason = infer_column_role(col)
        if not canonical:
            continue
        current = best.get(canonical)
        mapping = ColumnMapping(canonical, col, confidence, reason)
        if current is None or mapping.confidence > current.confidence:
            best[canonical] = mapping
    return sorted(best.values(), key=lambda item: item.canonical_field)


def infer_column_role(column: str) -> tuple[str, float, str]:
    name = normalize_name(column)
    exact_patterns = {
        "id": ("record_id", 0.9, "record identifier"),
    }
    if name in exact_patterns:
        return exact_patterns[name]

    patterns = [
        ("record_id", 0.98, ["record_id", "entry_id", "sample_id", "sample_index", "record"], "record identifier"),
        ("split", 0.98, ["split", "partition", "train_test", "set"], "split assignment"),
        ("fold", 0.98, ["fold", "cv_fold", "kfold"], "fold assignment"),
        ("enzyme_id", 0.92, ["uniprot", "enzyme_id", "protein_id", "accession"], "enzyme identifier"),
        ("sequence", 0.96, ["sequence", "protein_sequence", "seqs", "myseq"], "protein sequence"),
        ("sequence_cluster", 0.94, ["sequence_cluster", "seq_cluster", "cluster"], "sequence cluster"),
        ("substrate_id", 0.86, ["substrate_id", "compound_id", "kegg", "pubchem", "chebi"], "substrate identifier"),
        ("substrate_smiles", 0.94, ["smiles", "substrate_smiles", "reactant_smiles"], "substrate SMILES"),
        ("substrate_name", 0.82, ["substrate", "substrates", "compound", "ligand"], "substrate name"),
        ("reaction_id", 0.86, ["reaction_id", "reaction", "rhea"], "reaction identifier"),
        ("ec_number", 0.9, ["ec", "ec_number", "ecnumber"], "EC number"),
        ("organism", 0.9, ["organism", "species", "taxonomy"], "organism or taxonomy"),
        ("source_doi", 0.95, ["doi", "source_doi"], "publication DOI"),
        ("source_pmid", 0.95, ["pmid", "pubmed", "pubmed_id"], "publication PMID"),
        ("campaign_id", 0.9, ["campaign", "study_id", "paper_id"], "campaign identifier"),
        ("assay_id", 0.88, ["assay_id", "condition_id", "experiment_id"], "assay identifier"),
        ("ph", 0.84, ["ph", "p_h"], "assay pH"),
        ("temperature", 0.84, ["temperature", "temp", "degree"], "assay temperature"),
        ("assay_method", 0.8, ["method", "assay_method"], "assay method"),
        ("label_pipeline_id", 0.82, ["label_pipeline", "aggregation", "pipeline"], "label construction pipeline"),
        ("label_name", 0.9, ["label_name", "task", "parameter", "measurement_name", "target_name"], "kinetic label name"),
        ("label_value", 0.92, ["kcat", "km", "ki", "kcat_km", "kcatkm", "value", "target", "label", "activity", "fitness"], "kinetic or activity label"),
    ]
    for canonical, confidence, tokens, reason in patterns:
        if any(token == name or token in name for token in tokens):
            return canonical, confidence, reason
    return "", 0.0, ""


def normalize_name(value: object) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def normalize_split_series(series: pd.Series) -> pd.Series:
    normalized = series.fillna("").astype(str).str.strip().str.lower()
    replacements = {
        "training": "train",
        "trainval": "train",
        "train_val": "train",
        "validation": "val",
        "valid": "val",
        "dev": "val",
        "testing": "test",
        "holdout": "test",
    }
    return normalized.replace(replacements)


def summarize_required_field_quality(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    quality: dict[str, dict[str, Any]] = {}
    for field in sorted(REQUIRED_COLUMNS):
        if field not in df.columns:
            quality[field] = {
                "present": False,
                "non_placeholder_fraction": 0.0,
                "status": "missing",
            }
            continue
        valid = meaningful_required_values(field, df[field])
        fraction = float(valid.mean()) if len(valid) else 0.0
        if fraction <= 0:
            status = "uninformative"
        elif fraction >= 1:
            status = "available"
        else:
            status = "partial"
        quality[field] = {
            "present": True,
            "non_placeholder_fraction": round(fraction, 6),
            "status": status,
        }
    return quality


def meaningful_required_values(field: str, series: pd.Series) -> pd.Series:
    text = series.fillna("").astype(str).str.strip()
    lower = text.str.lower()
    base_valid = ~lower.isin({"", "nan", "none", "null", "na", "n/a", "unknown"})
    if field == "split":
        return lower.isin({"train", "test", "val", "valid", "validation"}) | lower.str.startswith("fold_")
    if field == "source_doi":
        return base_valid & ~lower.isin({"source_unknown", "unknown_source"})
    if field == "assay_id":
        return base_valid & ~lower.isin({"assay_unknown"})
    return base_valid


def required_value_field_coverage(field_quality: dict[str, dict[str, Any]]) -> float:
    if not REQUIRED_COLUMNS:
        return 0.0
    available = sum(
        1
        for field in REQUIRED_COLUMNS
        if field_quality.get(field, {}).get("status") in {"available", "partial"}
    )
    return available / len(REQUIRED_COLUMNS)


def build_assay_ids(source_df: pd.DataFrame, mapping: dict[str, str]) -> pd.Series:
    assay_cols = [
        col
        for field, col in mapping.items()
        if field in {"ph", "temperature", "assay_method", "organism"}
    ]
    if not assay_cols:
        return pd.Series("assay_unknown", index=source_df.index)
    values = source_df[assay_cols].fillna("").astype(str).agg("::".join, axis=1)
    return "assay_" + values.map(stable_hash).str[:12]


def infer_label_name(source_column: str) -> str:
    name = normalize_name(source_column)
    if "kcat" in name and "km" in name:
        return "kcat/Km"
    if "kcat" in name:
        return "kcat"
    if "km" in name:
        return "Km"
    if "ki" in name:
        return "Ki"
    return source_column or "label"


def stable_hash(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    import hashlib

    return hashlib.sha1(text.encode("utf-8")).hexdigest()
