"""
Base agent class and agent utilities.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from ..llm.client import LLMClient
from .tool import Tool, ToolRegistry

logger = logging.getLogger(__name__)


@dataclass
class AgentContext:
    """Shared context passed to agents during pipeline execution."""
    dataset_path: str = ""
    task_schema: Optional[Any] = None       # TaskSchema
    entity_registry: Optional[Any] = None   # EntityRegistry
    leakage_graph: Optional[Any] = None     # ScientificLeakageGraph
    risk_report: Optional[Any] = None       # RiskReport
    config: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseAgent(ABC):
    """
    Abstract base for all Argus agents.

    Each agent has:
    - A name and description defining its role
    - A set of tools it can invoke
    - An LLM client for reasoning
    - A run() method that takes context and returns structured output
    """

    def __init__(
        self,
        name: str,
        description: str,
        tools: Optional[list[Tool]] = None,
        llm_client: Optional[LLMClient] = None,
        config: Optional[dict[str, Any]] = None,
    ) -> None:
        self.name = name
        self.description = description
        self.tools = ToolRegistry()
        if tools:
            for tool in tools:
                self.tools.register(tool)
        self.llm = llm_client
        self.config = config or {}
        self._run_log: list[dict[str, Any]] = []

    # ---- subclasses must implement ----

    @abstractmethod
    async def run(self, ctx: AgentContext) -> Any:
        """Execute the agent's task. Returns agent-specific output."""
        ...

    # ---- helpers ----

    def _system_prompt(self) -> str:
        """Build the system prompt from the agent's description and tools."""
        tool_desc = self.tools.describe_all() if self.tools.list() else "No tools available."
        return f"""You are {self.name}.
{self.description}

Available tools:
{tool_desc}

Always ground your output in evidence. When using a tool, cite the result.
If evidence is insufficient, say so rather than guessing.
"""

    async def _think(self, prompt: str, **kwargs) -> str:
        """Call the LLM for reasoning."""
        if self.llm is None:
            raise RuntimeError(f"Agent '{self.name}' has no LLM client configured.")
        messages = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": prompt},
        ]
        return await self.llm.complete(messages, **kwargs)

    async def _think_structured(self, prompt: str, output_schema: dict, **kwargs) -> dict:
        """Call the LLM and parse structured JSON output."""
        schema_hint = f"\n\nRespond ONLY with a valid JSON object matching this schema:\n{json.dumps(output_schema, indent=2)}"
        full_prompt = prompt + schema_hint
        response = await self._think(full_prompt, **kwargs)
        # extract JSON block
        return self._parse_json(response)

    async def _use_tool(self, name: str, **kwargs) -> Any:
        """Invoke a registered tool."""
        result = await self.tools.invoke(name, **kwargs)
        self._log_action("tool_call", {"tool": name, "args": kwargs, "result": str(result)[:500]})
        return result

    def _log_action(self, action: str, detail: dict[str, Any]) -> None:
        self._run_log.append({"agent": self.name, "action": action, **detail})

    @staticmethod
    def _parse_json(text: str) -> dict:
        """Extract JSON from LLM response that may contain markdown fences."""
        text = text.strip()
        if text.startswith("```"):
            # Remove ```json ... ``` fences
            lines = text.split("\n")
            text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to find JSON block
            import re
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                return json.loads(match.group())
            return {"raw_output": text, "parse_error": True}

    @property
    def run_log(self) -> list[dict[str, Any]]:
        return self._run_log
