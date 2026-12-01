"""Shared Argus agent-contract primitives.

These dataclasses define the stable evidence contract and trace format used by
both the general Argus prototype and the deterministic paper experiments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TraceEvent:
    step: int
    agent: str
    action: str
    status: str
    detail: dict[str, Any] = field(default_factory=dict)


class AgentTrace:
    """Append-only trace for Argus agents and deterministic experiment backends."""

    def __init__(self) -> None:
        self.events: list[TraceEvent] = []

    def log(self, agent: str, action: str, status: str, **detail: Any) -> None:
        self.events.append(
            TraceEvent(
                step=len(self.events) + 1,
                agent=agent,
                action=action,
                status=status,
                detail=detail,
            )
        )

    def to_rows(self) -> list[dict[str, Any]]:
        return [asdict(event) for event in self.events]


@dataclass
class EvidenceContract:
    """Typed contract for one Argus evidence-producing agent."""

    agent: str
    consumes: list[str]
    produces: list[str]
    guarantees: list[str]
    backend: str = "deterministic"


@dataclass
class AgentOutput:
    agent: str
    status: str
    produced: dict[str, Any]
    contract: EvidenceContract
