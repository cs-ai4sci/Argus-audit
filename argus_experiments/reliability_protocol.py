"""Versioned, offline preparation for RQ1/RQ2 reliability experiments.

This module describes planned runs for the existing ComparisonRunner and
deterministic tools. It executes no trials and reads no private reference labels.
Each task has public_task, provenance, and reference sections. Only public_task
may become a model input; the other sections remain evaluation metadata.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

from argus.core.comparison import ComparisonLimits
from argus.models.policy import AuditPolicy


PROTOCOL_VERSION = "argus_reliability_v1"
ARMS = ("deterministic", "single", "structured_single", "full_argus")
FORBIDDEN_PUBLIC_KEYS = {
    "gold", "gold_label", "gold_labels", "ground_truth", "expected_label",
    "expected_labels", "expected_verdict", "reference", "references", "reference_label",
    "reference_labels", "reference_verdict", "verdict", "answer", "answer_key",
}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PublicTask(StrictModel):
    task_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    dataset_path: str = Field(min_length=1)
    artifacts: dict[str, str] = Field(default_factory=dict)
    policy: AuditPolicy

    @model_validator(mode="before")
    @classmethod
    def no_reference_fields(cls, data):
        def inspect(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    normalized = str(key).casefold().replace("-", "_").replace(" ", "_")
                    if normalized in FORBIDDEN_PUBLIC_KEYS:
                        raise ValueError(f"Private reference/answer field is forbidden in public_task: {key}")
                    inspect(child)
            elif isinstance(value, list):
                for child in value:
                    inspect(child)
        inspect(data)
        return data


class TaskProvenance(StrictModel):
    source_family: str = Field(min_length=1)
    cohort_name: str = Field(min_length=1)
    exposed_to_model: StrictBool
    used_for_development: StrictBool
    not_used_for_development: StrictBool
    declared_by: str = Field(min_length=1)
    provenance_record: str = Field(min_length=1)

    @model_validator(mode="after")
    def consistent_declaration(self):
        if self.used_for_development == self.not_used_for_development:
            raise ValueError("Development-use declarations must be opposite booleans")
        return self


class ReferenceProvenance(StrictModel):
    status: Literal["author_program", "independent_human", "unavailable"]
    reference_path: str | None = None
    prepared_by: str | None = None
    documentation: str = Field(min_length=1)
    reviewer_ids: list[str] = Field(default_factory=list)
    review_record: str | None = None

    @model_validator(mode="after")
    def declaration_fields(self):
        if self.status != "unavailable" and (not self.reference_path or not self.prepared_by):
            raise ValueError("Available references require private path and declared preparer")
        if self.status == "independent_human" and (not self.reviewer_ids or not self.review_record):
            raise ValueError("Declared independent-human reference requires review documentation and reviewer IDs")
        return self


class ReliabilityTask(StrictModel):
    public_task: PublicTask
    provenance: TaskProvenance
    reference: ReferenceProvenance


class PlannedModel(StrictModel):
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)


class ReliabilitySpec(StrictModel):
    version: Literal["argus_reliability_v1"] = PROTOCOL_VERSION
    tasks: list[ReliabilityTask] = Field(min_length=1)
    development_source_families: list[str]
    previously_exposed_source_families: list[str]
    repeats: int = Field(default=3, strict=True, ge=1)
    random_seed: int = Field(default=42, strict=True)
    planned_model: PlannedModel
    limits: dict[str, StrictInt] = Field(default_factory=lambda: asdict(ComparisonLimits()))

    @model_validator(mode="after")
    def unique_tasks_and_limits(self):
        ids = [t.public_task.task_id for t in self.tasks]
        if len(ids) != len(set(ids)):
            raise ValueError("Task IDs must be unique")
        ComparisonLimits(**self.limits)
        return self


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def conditions_for_arm(arm: str) -> list[dict]:
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    if arm == "deterministic":
        return [{"condition_id": "deterministic_baseline", "verification_enabled": True,
                 "feedback_enabled": False, "feedback_applicability": "not_applicable_no_role_loop"}]
    return [{"condition_id": f"verifier_{'on' if verify else 'off'}__feedback_{'on' if feedback else 'off'}",
             "verification_enabled": verify, "feedback_enabled": feedback,
             "feedback_applicability": "controller_option"}
            for verify in (True, False) for feedback in (True, False)]


def _public_path(path_text: str, root: Path) -> Path:
    path = Path(path_text)
    path = (path if path.is_absolute() else root / path).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("Public task file escapes the project root")
    prohibited = {"private", "gold", "reference_annotations", "expected_labels"}
    if any(part.casefold() in prohibited or part.casefold().startswith("gold_") for part in path.relative_to(root).parts):
        raise ValueError("A public task cannot expose a private/reference file")
    if not path.is_file():
        raise ValueError("Public task inputs must be files")
    return path


def validate_cohort(spec: ReliabilitySpec, evaluation_mode: str, root: Path) -> dict:
    if evaluation_mode not in {"diagnostic", "unexposed"}:
        raise ValueError("Evaluation mode must be diagnostic or unexposed")
    families = {task.provenance.source_family for task in spec.tasks}
    blocked = set(spec.development_source_families) | set(spec.previously_exposed_source_families)
    overlap = sorted(families & blocked)
    for task in spec.tasks:
        p = task.provenance
        dataset = _public_path(task.public_task.dataset_path, root)
        current_v2 = p.cohort_name == "real_tasks_v2" or "real_tasks_v2" in dataset.relative_to(root).parts
        if current_v2 and (evaluation_mode != "diagnostic" or not p.exposed_to_model):
            raise ValueError("Existing real_tasks_v2 is exposed; only diagnostic mode with exposed_to_model=true is allowed")
        if evaluation_mode == "unexposed" and (p.exposed_to_model or p.used_for_development or not p.not_used_for_development):
            raise ValueError("Unexposed preparation requires explicit unused/unexposed declarations")
        if task.reference.reference_path:
            private = Path(task.reference.reference_path)
            private = (private if private.is_absolute() else root / private).resolve()
            public_files = [task.public_task.dataset_path, *task.public_task.artifacts.values()]
            if any(_public_path(path, root) == private for path in public_files):
                raise ValueError("A reference file cannot also be a public task input")
    if evaluation_mode == "unexposed" and overlap:
        raise ValueError(f"Unexposed source families overlap development/exposed families: {overlap}")
    return {"source_family_count": len(families), "source_families": sorted(families),
            "development_or_exposed_family_overlap": overlap,
            "unexposed_declaration_checked": evaluation_mode == "unexposed",
            "independent_certification": False,
            "status": "diagnostic_exposed_or_declared" if evaluation_mode == "diagnostic" else "declared_unexposed_not_independently_certified"}


def policy_examples() -> dict:
    """Illustrative contracts, never inferred task truth or added experiment tasks."""
    common = dict(generalization_target="Illustrative enzyme generalization target",
                  policy_source="example_only_replace_with_documented_task_policy",
                  source_locations=["example: no publication claim is asserted"])
    return {
        "exact_key": AuditPolicy(policy_id="example_exact_pair", criterion="exact_key_exclusivity",
                                 columns=["sequence", "substrate_smiles"], **common).model_dump(mode="json"),
        "sequence_identity_proxy": AuditPolicy(policy_id="example_sequence_identity", criterion="sequence_identity_exclusivity",
            columns=["sequence"], normalization="protein_sequence", identity_threshold=0.7,
            coverage_threshold=0.8, **common).model_dump(mode="json"),
    }


def prepare_reliability_experiments(spec_data: dict, *, project_root: Path,
                                    output_dir: Path, evaluation_mode: str) -> dict:
    """Prepare config/policies/inventories only; exclusive directory creation."""
    root = project_root.resolve(strict=True)
    if output_dir.exists():
        raise FileExistsError(f"Refusing existing output directory: {output_dir}")
    spec = ReliabilitySpec.model_validate(spec_data)
    cohort = validate_cohort(spec, evaluation_mode, root)
    public_inventory = []
    private_inventory = []
    public_tasks = []
    for task in spec.tasks:
        public = task.public_task.model_dump(mode="json")
        public_tasks.append(public)
        files = [("dataset", task.public_task.dataset_path),
                 *(("artifact:" + name, path) for name, path in task.public_task.artifacts.items())]
        rows = []
        for name, text in files:
            path = _public_path(text, root)
            rows.append({"role": name, "path": str(path.relative_to(root)),
                         "sha256": file_sha256(path), "size_bytes": path.stat().st_size})
        public_inventory.append({"task_id": task.public_task.task_id, "files": rows})
        private_inventory.append({"task_id": task.public_task.task_id,
            "provenance": task.provenance.model_dump(mode="json"),
            "reference": {**task.reference.model_dump(mode="json"),
                          "contents_read": False, "labels_copied_to_public_inputs": False,
                          "status_is_documented_declaration_not_audit_certification": True}})
    matrix = {arm: conditions_for_arm(arm) for arm in ARMS}
    task_count = len(spec.tasks)
    counts = {arm: task_count * len(conditions) * spec.repeats for arm, conditions in matrix.items()}
    manifest = {
        "protocol_version": PROTOCOL_VERSION, "execution_status": "prepared_not_executed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_mode": evaluation_mode, "research_questions": ["RQ1", "RQ2"],
        "no_api_calls": 0, "api_calls_executed": 0, "scientific_trials_executed": 0,
        "planned_model": {**spec.planned_model.model_dump(), "status": "planned_not_executed"},
        "planned_runtime": {"llm_arms": "Existing ArgusPipeline.run_comparison / ComparisonRunner",
            "deterministic": "Existing deterministic scientific tools under caller-supplied AuditPolicy",
            "new_agent_framework": False,
            "options": ["verification_enabled", "feedback_enabled"],
            "note": "Preparation validates the design; it does not establish that every execution adapter is implemented"},
        "limits_per_llm_attempt": asdict(ComparisonLimits(**spec.limits)),
        "random_seed": spec.random_seed, "cohort": cohort,
        "planned_counts": {"tasks": task_count, "repeats": spec.repeats,
            "arms": len(ARMS), "conditions_per_task_repeat": sum(map(len, matrix.values())),
            "attempts_by_arm": counts, "attempts_total": sum(counts.values()),
            "declared_source_family_groups": cohort["source_family_count"],
            "independent_source_families": None,
            "note": "Repeats, task variants and attempts do not increase family groups; statistical family independence is not certified by preparation"},
        "condition_matrix": matrix,
        "comparison_design": {"architecture_comparison": "Compare LLM arms with verifier_on/feedback_on; deterministic is a separate model-free baseline",
            "mechanism_comparison": "Within each same LLM arm: 2x2 verification/feedback controller options; not a change in scientific detection rules",
            "deterministic_feedback": "Not applicable; one baseline only, no redundant feedback conditions"},
        "scoring_policy": {"completion_is_scientific_success": False,
            "noncompletion_is_abstention": False, "all_planned_attempts_in_denominator": True,
            "semantic_support_requires_independent_evaluation": True,
            "author_program_reference_is_human_gold": False,
            "outcomes": ["scoped_verdict_reference_agreement", "independent_evidence_support_if_available",
                "supported_abstention", "execution_completion", "coverage_and_tool_failures", "actual_resource_use"],
            "statistics": "Report task/family strata and paired repeat outcomes; no attempt-count independence assumption"},
        "authorization": {"paid_api_execution_authorized_by_preparation": False,
            "cost_estimate": "not_estimated; no pricing lookup or paid request",
            "independent_human_review_completed_by_preparation": False},
        "input_inventory": public_inventory,
        "reference_inventory_file": "reference_inventory.json",
        "public_model_inputs_file": "public_tasks.json",
        "limitations": ["Public fields and file isolation are mechanically checked; artifact semantic label contamination is not certified absent",
            "Source-family and exposure declarations are not independently certified",
            "This package contains no model outputs, scientific findings, or completed trials"],
    }
    output_dir.mkdir(parents=False, exist_ok=False)
    payloads = {"manifest.json": manifest,
                "public_tasks.json": {"tasks": public_tasks},
                "reference_inventory.json": {"model_input": False, "tasks": private_inventory},
                "policies.json": {task.public_task.task_id: task.public_task.policy.model_dump(mode="json") for task in spec.tasks},
                "config_snapshot.json": spec.model_dump(mode="json")}
    for name, content in payloads.items():
        with (output_dir / name).open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(content, ensure_ascii=False, indent=2) + "\n")
    return manifest
