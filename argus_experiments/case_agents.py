"""Agent-contract wrappers for released benchmark audit case studies.

The released DLKcat, UniKP, CatPred, and CataPro audits use benchmark-specific
deterministic parsers for reproducibility. This module records those parsers and
audit steps through the same AgentContract + AgentTrace artifact format used by
held-out benchmark adaptation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from argus.core.contracts import AgentOutput, AgentTrace, EvidenceContract
from argus.core.workflow import AgentWorkflow
from .io_utils import ensure_dir, write_json, write_jsonl


@dataclass(frozen=True)
class CaseAgentStep:
    """One reproducible agent step in a released benchmark audit."""

    agent: str
    action: str
    consumes: list[str]
    produces: list[str]
    guarantees: list[str]
    artifacts: dict[str, str | Path] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    detail: dict[str, Any] = field(default_factory=dict)
    status: str = "completed"
    backend: str = "deterministic"
    parent_agent: str = ""


@dataclass(frozen=True)
class CaseAgentInput:
    benchmark_name: str
    workflow_name: str
    trace: AgentTrace


class ReleasedCaseAgent:
    """Top-level agent that executes one or more deterministic evidence tools."""

    def __init__(self, name: str, steps: list[CaseAgentStep]) -> None:
        self.steps = steps
        self.name = name
        self.contract = EvidenceContract(
            agent=name,
            consumes=ordered_union(step.consumes for step in steps),
            produces=ordered_union(step.produces for step in steps),
            guarantees=ordered_union(step.guarantees for step in steps),
            backend=steps[0].backend if steps else "deterministic",
        )

    def run(self, agent_input: CaseAgentInput) -> AgentOutput:
        tool_outputs: list[dict[str, Any]] = []
        statuses: list[str] = []
        for step in self.steps:
            artifact_status = summarize_artifacts(step.artifacts)
            status = step.status
            if artifact_status["missing_artifacts"] and status == "completed":
                status = "partial"
            statuses.append(status)
            detail = {
                "tool": step.agent,
                "trace_origin": "posthoc_artifact_packaging; does_not_execute_scientific_tools",
                "benchmark_name": agent_input.benchmark_name,
                "workflow": agent_input.workflow_name,
                **step.detail,
                **artifact_status,
            }
            agent_input.trace.log(self.name, step.action, status, **detail)
            tool_outputs.append(
                {
                    "tool": step.agent,
                    "action": step.action,
                    "status": status,
                    "produces": step.produces,
                    "artifacts": artifact_status["artifacts"],
                    "missing_artifacts": artifact_status["missing_artifacts"],
                    "metrics": step.metrics,
                    "detail": step.detail,
                }
            )

        status = aggregate_status(statuses)
        return AgentOutput(
            agent=self.name,
            status=status,
            produced={
                "tools": tool_outputs,
                "produces": self.contract.produces,
            },
            contract=self.contract,
        )


def build_released_case_agents(steps: list[CaseAgentStep]) -> list[ReleasedCaseAgent]:
    grouped: dict[str, list[CaseAgentStep]] = {}
    for step in steps:
        parent = step.parent_agent or step.agent
        grouped.setdefault(parent, []).append(step)
    return [ReleasedCaseAgent(name, grouped_steps) for name, grouped_steps in grouped.items()]


def ordered_union(groups: Any) -> list[str]:
    """Return unique strings while preserving contract declaration order."""

    seen: set[str] = set()
    values: list[str] = []
    for group in groups:
        for value in group:
            if value not in seen:
                seen.add(value)
                values.append(value)
    return values


def aggregate_status(statuses: list[str]) -> str:
    if not statuses:
        return "empty"
    if any(status == "blocked" for status in statuses):
        return "blocked"
    if any(status in {"partial", "missing", "error"} for status in statuses):
        return "partial"
    return "completed"


def write_case_agent_artifacts(
    benchmark_name: str,
    output_dir: str | Path,
    steps: list[CaseAgentStep],
    workflow_name: str = "released_benchmark_audit",
) -> dict[str, str]:
    """Write AgentContract, AgentOutput, and AgentTrace artifacts for one case.

    Existing case-study scripts already produce benchmark-specific outputs. This
    function makes those outputs auditable as deterministic multi-agent actions:
    each step declares consumed evidence, produced artifacts, and guarantees.
    Missing optional artifacts are recorded in the trace instead of silently
    failing, because some benchmarks expose different kinds of diagnostic files.
    """

    output = ensure_dir(output_dir)
    trace = AgentTrace()
    workflow = AgentWorkflow(
        name=workflow_name,
        agents=build_released_case_agents(steps),
        backend="deterministic",
    )
    workflow_run = workflow.run(
        CaseAgentInput(
            benchmark_name=benchmark_name,
            workflow_name=workflow_name,
            trace=trace,
        )
    )

    artifacts = {
        "agent_contracts": output / "agent_contracts.json",
        "agent_outputs": output / "agent_outputs.json",
        "agent_trace": output / "agent_trace.jsonl",
        "agent_workflow_report": output / "agent_workflow_report.json",
    }
    write_json(artifacts["agent_contracts"], workflow_run.contracts)
    write_json(artifacts["agent_outputs"], workflow_run.outputs)
    write_jsonl(artifacts["agent_trace"], trace.to_rows())
    write_json(
        artifacts["agent_workflow_report"],
        {
            "benchmark_name": benchmark_name,
            "workflow": workflow_run.name,
            "trace_origin": "posthoc_artifact_packaging",
            "backend": workflow_run.backend,
            "agent_count": len(workflow_run.outputs),
            "tool_count": len(steps),
            "status": (
                "completed"
                if all(item.status in {"completed", "partial"} for item in workflow_run.outputs)
                else "partial"
            ),
            "contracts": workflow_run.contracts,
            "artifacts": artifacts,
        },
    )
    return {key: str(value) for key, value in artifacts.items()}


def summarize_artifacts(artifacts: dict[str, str | Path]) -> dict[str, Any]:
    existing: dict[str, str] = {}
    missing: list[str] = []
    for key, value in artifacts.items():
        path = Path(value)
        if path.exists():
            existing[key] = str(path)
        else:
            missing.append(key)
    return {"artifacts": existing, "missing_artifacts": missing}


def released_case_steps(
    *,
    benchmark_name: str,
    inventory_artifacts: dict[str, str | Path] | None = None,
    schema_artifacts: dict[str, str | Path] | None = None,
    protocol_artifacts: dict[str, str | Path] | None = None,
    dependency_artifacts: dict[str, str | Path] | None = None,
    diagnostic_artifacts: dict[str, str | Path] | None = None,
    reporting_artifacts: dict[str, str | Path] | None = None,
    metrics: dict[str, Any] | None = None,
    protocol_detail: dict[str, Any] | None = None,
    dependency_detail: dict[str, Any] | None = None,
    diagnostic_detail: dict[str, Any] | None = None,
) -> list[CaseAgentStep]:
    """Build the standard released-benchmark audit workflow."""

    metrics = metrics or {}
    return [
        CaseAgentStep(
            agent="ReleasedSourceInventoryAgent",
            parent_agent="EvidenceReconstructionAgent",
            action="collect_released_sources",
            consumes=["raw benchmark files", "released metadata"],
            produces=["source_inventory", "canonical_input_paths"],
            guarantees=["Released source files and generated canonical inputs are explicitly recorded."],
            artifacts=inventory_artifacts or {},
            metrics=pick_metrics(metrics, ["records", "tasks", "source_files"]),
            detail={"benchmark_name": benchmark_name},
        ),
        CaseAgentStep(
            agent="ReleasedSchemaAgent",
            parent_agent="EvidenceReconstructionAgent",
            action="normalize_to_argus_schema",
            consumes=["source_inventory", "benchmark-specific parser output"],
            produces=["argus_standard_evidence_table", "schema_mapping_summary"],
            guarantees=["Model inputs are normalized to enzyme, substrate, reaction, context, source, and split fields when available."],
            artifacts=schema_artifacts or {},
            metrics=pick_metrics(metrics, ["records", "canonical_tables"]),
            detail={"benchmark_name": benchmark_name},
        ),
        CaseAgentStep(
            agent="ReleasedProtocolAgent",
            parent_agent="EvidenceReconstructionAgent",
            action="audit_split_protocol",
            consumes=["released split files", "paper protocol text", "source-code split logic"],
            produces=["protocol_card", "split_evidence"],
            guarantees=["Record-level split evidence, unreleased folds, and protocol limitations are reported separately."],
            artifacts=protocol_artifacts or {},
            metrics=pick_metrics(metrics, ["split_count", "fold_count", "protocol_status"]),
            detail={"benchmark_name": benchmark_name, **(protocol_detail or {})},
        ),
        CaseAgentStep(
            agent="ReleasedDependencyAgent",
            parent_agent="DependencyAnalysisAgent",
            action="measure_train_test_dependencies",
            consumes=["argus_standard_evidence_table", "protocol_card"],
            produces=["dependency_summary", "argus_findings"],
            guarantees=["Train-test dependencies are measured with deterministic entity, sequence, context, and provenance rules."],
            artifacts=dependency_artifacts or {},
            metrics=pick_metrics(metrics, ["affected_test_fraction", "dependency_rate", "argus_findings"]),
            detail={"benchmark_name": benchmark_name, **(dependency_detail or {})},
        ),
        CaseAgentStep(
            agent="ReleasedDiagnosticAgent",
            parent_agent="EvidenceCriticAgent",
            action="evaluate_repair_or_residual_risk",
            consumes=["dependency_summary", "argus_findings", "benchmark-specific diagnostics"],
            produces=["repair_diagnostics", "downstream_diagnostics", "residual_dependency_diagnostics"],
            guarantees=["Repair effects, OOD subsets, positive controls, or downstream shifts are separated from primary leakage detection."],
            artifacts=diagnostic_artifacts or {},
            metrics=pick_metrics(metrics, ["repair_reduction", "performance_shift", "residual_dependency_rate"]),
            detail={"benchmark_name": benchmark_name, **(diagnostic_detail or {})},
        ),
        CaseAgentStep(
            agent="ReleasedReportingAgent",
            parent_agent="BenchmarkRepairAgent",
            action="write_case_report",
            consumes=["source_inventory", "protocol_card", "dependency_summary", "diagnostics"],
            produces=["case_report", "paper_table", "paper_figure", "agent_trace"],
            guarantees=["The final case report points to the artifacts used by the manuscript-level cross-benchmark package."],
            artifacts=reporting_artifacts or {},
            metrics=metrics,
            detail={"benchmark_name": benchmark_name},
        ),
    ]


def pick_metrics(metrics: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    return {key: metrics[key] for key in keys if key in metrics}
