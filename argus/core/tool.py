"""
Tool system: individual tools and a registry for agent tool use.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Optional


class Tool:
    """A callable tool that agents can invoke."""

    def __init__(
        self,
        name: str,
        description: str,
        func: Callable,
        parameters: Optional[dict[str, Any]] = None,
        is_async: bool = False,
    ) -> None:
        self.name = name
        self.description = description
        self._func = func
        self.parameters = parameters or {}
        self.is_async = is_async

    def describe(self) -> str:
        params = self.parameters if self.parameters else "auto-detected"
        return f"- **{self.name}**: {self.description}\n  Parameters: {params}"

    async def invoke(self, **kwargs) -> Any:
        """Invoke the tool. Supports both sync and async functions."""
        if self.is_async:
            return await self._func(**kwargs)
        else:
            return self._func(**kwargs)

    def __call__(self, **kwargs) -> Any:
        return self._func(**kwargs)


class ToolRegistry:
    """Registry of tools available to an agent."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def list(self) -> list[Tool]:
        return list(self._tools.values())

    def describe_all(self) -> str:
        if not self._tools:
            return "No tools registered."
        return "\n".join(t.describe() for t in self._tools.values())

    async def invoke(self, name: str, **kwargs) -> Any:
        tool = self._tools.get(name)
        if tool is None:
            available = ", ".join(self._tools.keys())
            raise ValueError(f"Tool '{name}' not found. Available: {available}")
        return await tool.invoke(**kwargs)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools
