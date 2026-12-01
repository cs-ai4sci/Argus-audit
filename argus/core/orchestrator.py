"""
Pipeline Orchestrator — coordinates the 6-phase Argus audit pipeline.

Analogy: The AI Scientist's main pipeline (Idea Generation → Experimentation
→ Write-up → Review), but for benchmark auditing instead of ML research.

6-Phase Pipeline:
  Phase 1: Schema Induction    → TaskSchema
  Phase 2: Entity Canonical.   → EntityRegistry
  Phase 3: Leakage Detection   → LeakageFinding[]
  Phase 4: Evidence Graph      → ScientificLeakageGraph
  Phase 5: Risk Quantification → RiskReport
  Phase 6: Split Repair        → RepairResult
"""

from __future__ import annotations

import asyncio
import logging
import time
from copy import deepcopy
import yaml
from pathlib import Path
from typing import Any, Optional

from .agent import AgentContext
from ..llm.client import LLMClient, AnthropicClient, OpenAIClient, DeepSeekClient, MockClient
from ..agents.schema_agent import SchemaAgent
from ..agents.entity_agent import EntityAgent
from ..agents.leakage_agent import ParallelLeakageScanner
from ..agents.evidence_agent import ParallelEvidenceVerifier
from ..agents.risk_agent import RiskAgent
from ..agents.repair_agent import RepairAgent
from ..agents.verification_agent import VerificationAgent
from ..agents.top_level import (
    BenchmarkRepairAgent as TopLevelBenchmarkRepairAgent,
    DependencyAnalysisAgent as TopLevelDependencyAnalysisAgent,
    EvidenceCriticAgent as TopLevelEvidenceCriticAgent,
    EvidenceReconstructionAgent as TopLevelEvidenceReconstructionAgent,
)
from ..models.schema import TaskSchema, EntityRegistry
from ..models.graph import ScientificLeakageGraph
from ..models.report import AuditReport, RiskReport, LeakageFinding, RepairResult

logger = logging.getLogger(__name__)


class ArgusPipeline:
    """
    Main orchestrator for the Argus benchmark auditing framework.

    Usage:
        pipeline = ArgusPipeline(config_path="config/default.yaml")
        report = await pipeline.run("path/to/dataset.csv")
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        config: Optional[dict] = None,
        llm_client: Optional[LLMClient] = None,
        *,
        enable_llm: bool = True,
    ) -> None:
        # Load config
        if config is not None:
            self.config = deepcopy(config)
        elif config_path:
            with open(config_path) as f:
                self.config = yaml.safe_load(f) or {}
        else:
            self.config = {}

        if not isinstance(self.config, dict):
            raise ValueError("Argus configuration must be a mapping")
        if type(enable_llm) is not bool:
            raise ValueError("enable_llm must be a boolean")
        if self.config.get("audit_policy"):
            from ..models.policy import AuditPolicy
            self.config["audit_policy"] = AuditPolicy.model_validate(self.config["audit_policy"]).model_dump(mode="json")
        # LLM client
        self.enable_llm = enable_llm
        self.llm = (llm_client if llm_client is not None else self._build_llm_client()) if enable_llm else None

        # Build agents
        self.schema_agent = SchemaAgent(llm_client=self.llm, config=self.config)
        self.entity_agent = EntityAgent(llm_client=self.llm, config=self.config)
        self.leakage_scanner = ParallelLeakageScanner(
            llm_client=self.llm, config=self.config,
        )
        self.evidence_verifier = ParallelEvidenceVerifier(
            llm_client=self.llm,
            n_verifiers=self.config.get("audit", {}).get("verification_ensemble_size", 3),
            config=self.config,
        )
        self.risk_agent = RiskAgent(llm_client=self.llm, config=self.config)
        self.repair_agent = RepairAgent(llm_client=self.llm, config=self.config)
        self.verification_agent = VerificationAgent(
            llm_client=self.llm,
            n_ensemble=self.config.get("audit", {}).get("verification_ensemble_size", 5),
            config=self.config,
        )

        # Four paper-facing agents. The components above remain reusable tools.
        self.evidence_reconstruction_agent = TopLevelEvidenceReconstructionAgent(
            self.schema_agent,
            self.entity_agent,
        )
        self.dependency_analysis_agent = TopLevelDependencyAnalysisAgent(
            self.leakage_scanner,
        )
        self.evidence_critic_agent = TopLevelEvidenceCriticAgent(
            self.evidence_verifier,
            self.risk_agent,
            self.verification_agent,
        )
        self.benchmark_repair_agent = TopLevelBenchmarkRepairAgent(
            self.repair_agent,
        )

    async def run(
        self,
        dataset_path: str,
        benchmark_name: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> AuditReport:
        """
        Execute the full four-agent audit workflow.

        Args:
            dataset_path: Path to the CSV dataset file.
            benchmark_name: Optional benchmark name for reporting.
            metadata: Optional additional metadata.

        Returns:
            AuditReport with all findings, risk scores, and repair strategies.
        """
        start_time = time.time()

        ctx = AgentContext(
            dataset_path=dataset_path,
            config=self.config,
            metadata={
                "benchmark_name": benchmark_name or Path(dataset_path).stem,
                **(metadata or {}),
            },
        )
        from datetime import datetime, timezone
        self.last_run_trace = []

        async def execute_stage(name, operation):
            self.last_run_trace.append({"stage":name,"status":"started","at_utc":datetime.now(timezone.utc).isoformat()})
            try:
                result = await operation
            except Exception as exc:
                self.last_run_trace.append({"stage":name,"status":"failed","error_type":type(exc).__name__,
                                            "at_utc":datetime.now(timezone.utc).isoformat()})
                raise
            self.last_run_trace.append({"stage":name,"status":"completed","at_utc":datetime.now(timezone.utc).isoformat()})
            return result

        logger.info("=" * 60)
        logger.info(f"Argus Audit Pipeline — {ctx.metadata['benchmark_name']}")
        logger.info("=" * 60)

        # ---- Agent 1: Evidence reconstruction ----
        logger.info("Agent 1/4: Evidence Reconstruction")
        task_schema, entity_registry = await execute_stage("evidence_reconstruction", self.evidence_reconstruction_agent.run(ctx))
        logger.info(f"  → {len(task_schema.fields)} fields, "
                     f"{len(task_schema.entity_groups)} entity types, "
                     f"train={task_schema.num_train}, test={task_schema.num_test}")
        total_entities = sum(len(e) for e in entity_registry.entities.values())
        logger.info(f"  → {total_entities} entities across {len(entity_registry.entity_types)} types")

        # ---- Agent 2: Dependency analysis ----
        logger.info("Agent 2/4: Dependency Analysis (3 parallel detectors)")
        all_findings = await execute_stage("dependency_analysis", self.dependency_analysis_agent.run(ctx))
        logger.info(f"  → {len(all_findings)} preliminary leakage candidates")

        # ---- Agent 3: Evidence criticism and risk judgment ----
        logger.info("Agent 3/4: Evidence Critic")
        audit_report, _verification_results = await execute_stage("evidence_critic", self.evidence_critic_agent.run(ctx, all_findings))
        if all_findings:
            confirmed = sum(1 for f in all_findings if f.status == "confirmed")
            logger.info(f"  → {confirmed} confirmed, "
                        f"{sum(1 for f in all_findings if f.status == 'clean')} clean, "
                        f"{sum(1 for f in all_findings if f.status == 'uncertain')} uncertain")
            risk_report = audit_report.risk_report
            logger.info(f"  → Contamination score: {risk_report.benchmark_contamination_score:.1%}")
        else:
            logger.info("  → No leakage candidates found.")

        # ---- Agent 4: Benchmark repair and finalization ----
        logger.info("Agent 4/4: Benchmark Repair")
        audit_report, repair_result = await execute_stage("benchmark_repair", self.benchmark_repair_agent.run(ctx, audit_report))
        if repair_result is not None:
            logger.info(f"  → {len(repair_result.strategies)} strategies, "
                        f"recommended: {repair_result.recommended_strategy}")
        audit_report.run_time_seconds = round(time.time() - start_time, 2)
        from .provenance import collect_run_manifest
        audit_report.rule_coverage = ctx.metadata.get("rule_coverage", [])
        audit_report.coverage_complete = ctx.metadata.get("coverage_complete", False)
        audit_report.execution_trace = list(self.last_run_trace)
        audit_report.trace_origin = "actual_pipeline_stage_execution; not per_tool_or_autonomous_agent_trace"
        audit_report.run_manifest = collect_run_manifest(
            dataset_path, self.config, self.llm,
            runtime_mode="hybrid_pipeline" if self.enable_llm else "deterministic",
            seed=self.config.get("audit", {}).get("random_seed"),
        )

        logger.info("=" * 60)
        logger.info(f"Audit complete in {audit_report.run_time_seconds:.1f}s")
        logger.info(f"Verdict: {audit_report.verification_summary[:200]}")
        logger.info("=" * 60)

        return audit_report

    # ---- LLM client factory ----

    async def repair_and_reaudit(self, dataset_path: str, output_dir: str, strategies=None,
                                 test_ratio: float = 0.2, seed: int = 42) -> dict:
        """Materialize a new split and independently recheck the declared policy."""
        from ..models.policy import AuditPolicy
        from .repair_reaudit import repair_and_reaudit
        if not self.config.get("audit_policy"):
            raise ValueError("Repair/re-audit requires an explicit caller-supplied audit_policy")
        policy = AuditPolicy.model_validate(self.config["audit_policy"])
        return await repair_and_reaudit(dataset_path, policy, output_dir, strategies=strategies,
                                       config=self.config, test_ratio=test_ratio, seed=seed)

    async def run_comparison(
        self, dataset_path: str, question: str, arm: str,
        artifacts: Optional[dict[str, str]] = None, limits=None,
    ) -> dict:
        """Run one architecture condition on the same real Argus tool surface.

        Unlike run(), reasoning/tool selection is controlled by one explicit
        model loop. Every invocation creates fresh state and local tool caches.
        No credentials or experiment gold annotations enter the tool context.
        """
        from .audit_tools import AuditToolSession
        from .comparison import ComparisonRunner, ComparisonOptions
        from .provenance import collect_run_manifest
        if self.llm is None:
            raise ValueError("Agent-loop modes require an enabled model client; use the deterministic pipeline with LLM disabled.")
        session = AuditToolSession(dataset_path, artifacts=artifacts, config=self.config)
        try:
            options = ComparisonOptions(**self.config.get("comparison_options", {}))
            result = await ComparisonRunner(self.llm, arm, limits, options).run(session, question)
            result["run_manifest"] = collect_run_manifest(
                dataset_path, self.config, self.llm, runtime_mode=arm, artifacts=artifacts,
                seed=self.config.get("audit", {}).get("random_seed"),
            )
            result["rule_coverage"] = session.ctx.metadata.get("rule_coverage", [])
            result["coverage_complete"] = session.ctx.metadata.get("coverage_complete", False)
            return result
        finally:
            session.close()

    def _build_llm_client(self) -> Optional[LLMClient]:
        """Build LLM client from config."""
        llm_cfg = self.config.get("llm", {})
        provider = llm_cfg.get("provider", "mock")

        if provider == "anthropic":
            return AnthropicClient(
                model=llm_cfg.get("models", {}).get("reasoning", "claude-sonnet-4-6"),
                temperature=llm_cfg.get("temperature", 0.1),
                max_tokens=llm_cfg.get("max_tokens", 4096),
            )
        elif provider == "deepseek":
            return DeepSeekClient(
                model=llm_cfg.get("models", {}).get("reasoning", "deepseek-chat"),
                temperature=llm_cfg.get("temperature", 0.1),
                max_tokens=llm_cfg.get("max_tokens", 4096),
                api_key=llm_cfg.get("api_key"),
                base_url=llm_cfg.get("base_url", "https://api.deepseek.com/anthropic"),
            )
        elif provider == "openai":
            return OpenAIClient(
                model=llm_cfg.get("models", {}).get("reasoning", "gpt-4o"),
                temperature=llm_cfg.get("temperature", 0.1),
                max_tokens=llm_cfg.get("max_tokens", 4096),
            )
        else:
            logger.info("Using MockClient (no LLM API configured).")
            return MockClient()

    # ---- Convenience methods ----

    async def run_phase_1(self, dataset_path: str) -> TaskSchema:
        """Run only Phase 1: Schema Induction."""
        ctx = AgentContext(dataset_path=dataset_path, config=self.config)
        return await self.schema_agent.run(ctx)

    async def run_phase_1_2(self, dataset_path: str) -> tuple[TaskSchema, EntityRegistry]:
        """Run Phases 1-2: Schema + Entity."""
        ctx = AgentContext(dataset_path=dataset_path, config=self.config)
        schema = await self.schema_agent.run(ctx)
        registry = await self.entity_agent.run(ctx)
        return schema, registry

    async def run_phases_1_5(self, dataset_path: str) -> tuple[TaskSchema, EntityRegistry, RiskReport]:
        """Run Phases 1-5: everything except repair."""
        ctx = AgentContext(dataset_path=dataset_path, config=self.config)
        schema = await self.schema_agent.run(ctx)
        registry = await self.entity_agent.run(ctx)
        findings = await self.leakage_scanner.scan(ctx)
        ctx.metadata["all_findings"] = findings
        ctx.leakage_graph = ScientificLeakageGraph()
        await self.evidence_verifier.verify(ctx, findings)
        risk_report = await self.risk_agent.run(ctx)
        return schema, registry, risk_report
