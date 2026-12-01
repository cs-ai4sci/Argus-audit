"""
Argus: Evidence-Grounded Multi-Agent Auditing Framework
for Scientific Machine Learning Benchmarks.

Argus detects, attributes, quantifies, and repairs hidden data leakage
in scientific ML benchmarks through a coordinated multi-agent system
with agentic tree search.
"""

from .core.contracts import AgentOutput, AgentTrace, EvidenceContract, TraceEvent
from .core.workflow import AgentWorkflow, WorkflowRun

__version__ = "1.0.0.dev0"

__all__ = [
    "AgentOutput",
    "AgentTrace",
    "AgentWorkflow",
    "EvidenceContract",
    "TraceEvent",
    "WorkflowRun",
    "__version__",
]
