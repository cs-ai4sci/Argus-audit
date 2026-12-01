"""Experiment engineering for the Argus paper.

This package provides a deterministic, offline experimental backend for the
paper while reusing the shared Argus agent contract and trace primitives from
``argus.core``.
"""

from argus.core.contracts import AgentOutput, AgentTrace, EvidenceContract, TraceEvent
from .schemas import LEAKAGE_TYPES, AuditFinding, GoldLeakage
from .synthetic import SyntheticBenchmarkConfig, generate_synthetic_benchmark
from .adaptation import (
    AdaptationConfig,
    AgentInput,
    AuditState,
    BenchmarkBundle,
    build_default_adaptation_agents,
    run_adaptation_experiment,
)
from .benchmark_construction import (
    ConstructionConfig,
    build_default_construction_agents,
    run_condition_controlled_construction,
)
from .case_agents import (
    CaseAgentInput,
    CaseAgentStep,
    ReleasedCaseAgent,
    build_released_case_agents,
    released_case_steps,
    write_case_agent_artifacts,
)

__all__ = [
    "AdaptationConfig",
    "AgentInput",
    "AgentOutput",
    "AgentTrace",
    "AuditState",
    "BenchmarkBundle",
    "CaseAgentInput",
    "CaseAgentStep",
    "ConstructionConfig",
    "EvidenceContract",
    "LEAKAGE_TYPES",
    "AuditFinding",
    "GoldLeakage",
    "SyntheticBenchmarkConfig",
    "TraceEvent",
    "ReleasedCaseAgent",
    "build_default_adaptation_agents",
    "build_default_construction_agents",
    "build_released_case_agents",
    "generate_synthetic_benchmark",
    "released_case_steps",
    "run_condition_controlled_construction",
    "run_adaptation_experiment",
    "write_case_agent_artifacts",
]
