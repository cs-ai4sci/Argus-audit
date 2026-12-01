"""
LLM client abstraction supporting multiple backends.
"""

from __future__ import annotations

import json
import asyncio
import logging
from abc import ABC, abstractmethod
from typing import Any, Optional

logger = logging.getLogger(__name__)


class LLMClient(ABC):
    """Abstract LLM client."""

    def __init__(self, model: str, temperature: float = 0.1, max_tokens: int = 4096):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, str]],
        **kwargs,
    ) -> str:
        """Send messages and return the model's text response."""
        ...

    async def complete_json(
        self,
        messages: list[dict[str, str]],
        schema: Optional[dict] = None,
        **kwargs,
    ) -> dict:
        """Complete and parse as JSON."""
        response = await self.complete(messages, **kwargs)
        text = response.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            logger.warning("Failed to parse JSON from LLM response, returning raw.")
            return {"raw_output": text, "parse_error": True}


class AnthropicClient(LLMClient):
    """Anthropic Claude API client."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        temperature: float = 0.1,
        max_tokens: int = 4096,
        api_key: Optional[str] = None,
    ):
        super().__init__(model, temperature, max_tokens)
        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=api_key)
        except ImportError:
            raise ImportError(
                "anthropic package required. Install with: pip install anthropic"
            )

    async def complete(self, messages: list[dict[str, str]], **kwargs) -> str:
        import anthropic

        # Extract system message if present
        system = ""
        user_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system = msg["content"]
            else:
                user_messages.append(msg)

        model = kwargs.get("model", self.model)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        temperature = kwargs.get("temperature", self.temperature)

        # For simple single-user-message case
        if len(user_messages) == 1 and system:
            response = self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system,
                messages=[{"role": "user", "content": user_messages[0]["content"]}],
            )
        else:
            # Concatenate for simplicity
            combined = system + "\n\n" + "\n\n".join(
                f"{m['role']}: {m['content']}" for m in user_messages
            )
            response = self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[{"role": "user", "content": combined}],
            )

        return response.content[0].text


class DeepSeekClient(LLMClient):
    """
    DeepSeek API client using Anthropic-compatible Messages endpoint.

    Endpoint: https://api.deepseek.com/anthropic
    Supports the Anthropic Messages API format with DeepSeek models.
    """

    def __init__(
        self,
        model: str = "deepseek-chat",
        temperature: float = 0.1,
        max_tokens: int = 4096,
        api_key: Optional[str] = None,
        base_url: str = "https://api.deepseek.com/anthropic",
    ):
        super().__init__(model, temperature, max_tokens)
        try:
            import anthropic
            self._client = anthropic.Anthropic(
                api_key=api_key,
                base_url=base_url,
            )
        except ImportError:
            raise ImportError(
                "anthropic package required for DeepSeek client. "
                "Install with: pip install anthropic"
            )

    async def complete(self, messages: list[dict[str, str]], **kwargs) -> str:
        import anthropic

        # Extract system message if present
        system = ""
        user_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system = msg["content"]
            else:
                user_messages.append(msg)

        model = kwargs.get("model", self.model)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        temperature = kwargs.get("temperature", self.temperature)

        # Preserve actual conversation roles; do not flatten assistant turns
        # into user text in architecture comparisons.
        request = dict(model=model,max_tokens=max_tokens,temperature=temperature,
                       system=system if system else anthropic.NOT_GIVEN,messages=user_messages)
        if "thinking" in kwargs:
            request["thinking"] = kwargs["thinking"]
        response = await asyncio.to_thread(self._client.messages.create, **request)
        usage = getattr(response,"usage",None)
        self.last_usage = usage.model_dump() if hasattr(usage,"model_dump") else {}
        self.last_model = getattr(response,"model",model)
        return "".join(block.text for block in response.content if hasattr(block,"text"))


class OpenAIClient(LLMClient):
    """OpenAI API client."""

    def __init__(
        self,
        model: str = "gpt-4o",
        temperature: float = 0.1,
        max_tokens: int = 4096,
        api_key: Optional[str] = None,
    ):
        super().__init__(model, temperature, max_tokens)
        try:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(api_key=api_key)
        except ImportError:
            raise ImportError(
                "openai package required. Install with: pip install openai"
            )

    async def complete(self, messages: list[dict[str, str]], **kwargs) -> str:
        model = kwargs.get("model", self.model)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        temperature = kwargs.get("temperature", self.temperature)

        response = await self._client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=messages,
        )
        return response.choices[0].message.content or ""


class MockClient(LLMClient):
    """Mock client for testing without API calls."""

    def __init__(self, responses: Optional[list[str]] = None):
        super().__init__("mock", 0.0, 256)
        self.responses = responses or ["Mock response."]
        self._idx = 0
        self.calls: list[list[dict[str, str]]] = []

    async def complete(self, messages: list[dict[str, str]], **kwargs) -> str:
        self.calls.append(messages)
        resp = self.responses[self._idx % len(self.responses)]
        self._idx += 1
        return resp
