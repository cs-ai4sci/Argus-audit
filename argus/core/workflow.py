"""Shared workflow runner for Argus contract agents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Iterable, Protocol, TypeVar

from .contracts import AgentOutput, EvidenceContract


InputT = TypeVar("InputT")


class WorkflowAgent(Protocol[InputT]):
    """Protocol implemented by deterministic and LLM-backed Argus agents."""

    name: str
    contract: EvidenceContract

    def run(self, agent_input: InputT) -> AgentOutput:
        """Execute one workflow step and return its structured output."""
        ...


@dataclass
class WorkflowRun:
    """Structured result of one AgentWorkflow execution."""

    name: str
    backend: str
    contracts: list[EvidenceContract]
    outputs: list[AgentOutput]

    @property
    def status(self) -> str:
        if not self.outputs:
            return "empty"
        if all(output.status == "completed" for output in self.outputs):
            return "completed"
        if any(output.status == "blocked" for output in self.outputs):
            return "blocked"
        return "partial"


class AgentWorkflow(Generic[InputT]):
    """Execute a sequence of agents that share the Argus contract interface."""

    def __init__(
        self,
        name: str,
        agents: Iterable[WorkflowAgent[InputT]],
        backend: str = "deterministic",
    ) -> None:
        self.name = name
        self.agents = list(agents)
        self.backend = backend

    @property
    def contracts(self) -> list[EvidenceContract]:
        return [agent.contract for agent in self.agents]

    def run(self, agent_input: InputT) -> WorkflowRun:
        outputs = [agent.run(agent_input) for agent in self.agents]
        return WorkflowRun(
            name=self.name,
            backend=self.backend,
            contracts=self.contracts,
            outputs=outputs,
        )
