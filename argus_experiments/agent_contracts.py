"""Backward-compatible shim for shared Argus agent-contract primitives."""

from __future__ import annotations

from argus.core.contracts import AgentOutput, AgentTrace, EvidenceContract, TraceEvent

__all__ = ["AgentOutput", "AgentTrace", "EvidenceContract", "TraceEvent"]
