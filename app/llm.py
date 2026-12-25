"""LLM provider interfaces, native tool-calling models, and OpenAI adapter."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from openai import OpenAI


@dataclass
class TokenUsage:
    """Cumulative token accounting."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, other: TokenUsage | None) -> None:
        if other is None:
            return
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class ToolCall:
    """Normalized tool call returned by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    """Normalized response for native tool-calling loops."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)


class LLMClient(Protocol):
    """Minimal contract every LLM adapter must satisfy."""

    def generate(self, message: str) -> str:
        """Generate a text response for a prompt."""
        ...


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


class OpenAIClient:
    """
    OpenAI-compatible adapter supporting:
    - Text generation via Responses API (`generate`)
    - Native multi-turn function calling via Chat Completions (`generate_with_tools`)
    - Any OpenAI-compatible endpoint via `base_url` (OpenAI, OpenRouter, Groq, Ollama, etc.)
    - Cumulative token usage tracking
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        base_url: str | None = None,
        instructions: str | None = None,
        timeout_seconds: float = 60.0,
        max_sdk_retries: int = 2,
    ) -> None:
        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": timeout_seconds,
            "max_retries": max_sdk_retries,
        }
        if base_url:
            client_kwargs["base_url"] = base_url

        self.client = OpenAI(**client_kwargs)
        self.model = model
        self.base_url = base_url
        self.instructions = instructions
        self.last_usage = TokenUsage()

    def generate(self, message: str) -> str:
        """Generate text via the Responses API (falls back to Chat Completions for custom endpoints)."""
        if self.base_url:
            resp = self.generate_with_tools([{"role": "user", "content": message}])
            return resp.content

        kwargs: dict[str, Any] = {"model": self.model, "input": message}
        if self.instructions:
            kwargs["instructions"] = self.instructions

        response = self.client.responses.create(**kwargs)
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.last_usage = TokenUsage(
                input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
                output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            )
        else:
            self.last_usage = TokenUsage()

        output_text = getattr(response, "output_text", None)
        return output_text.strip() if isinstance(output_text, str) else ""

    def generate_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        """Run a single OpenAI Chat Completions turn with optional function-calling tools."""
        payload_messages: list[dict[str, Any]] = []
        effective_system = system_prompt or self.instructions
        if effective_system:
            payload_messages.append({"role": "system", "content": effective_system})
        payload_messages.extend(messages)

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": payload_messages,
        }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": schema["name"],
                        "description": schema.get("description", ""),
                        "parameters": schema.get(
                            "parameters",
                            {"type": "object", "properties": {}},
                        ),
                    },
                }
                for schema in tools
            ]
            kwargs["tool_choice"] = "auto"

        response = self.client.chat.completions.create(**kwargs)
        choice_msg = response.choices[0].message

        usage_obj = getattr(response, "usage", None)
        usage = TokenUsage(
            input_tokens=int(getattr(usage_obj, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage_obj, "completion_tokens", 0) or 0),
        ) if usage_obj is not None else TokenUsage()
        self.last_usage = usage

        tool_calls: list[ToolCall] = []
        for raw_tc in getattr(choice_msg, "tool_calls", None) or []:
            fn = getattr(raw_tc, "function", None)
            if fn is None:
                continue
            tool_calls.append(
                ToolCall(
                    id=str(getattr(raw_tc, "id", "") or ""),
                    name=str(getattr(fn, "name", "") or ""),
                    arguments=_parse_arguments(getattr(fn, "arguments", "")),
                )
            )

        content = getattr(choice_msg, "content", None)
        return LLMResponse(
            content=content.strip() if isinstance(content, str) else "",
            tool_calls=tool_calls,
            usage=usage,
        )

    def stream_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        system_prompt: str | None = None,
        on_token: Any | None = None,
    ) -> LLMResponse:
        """Stream a Chat Completions turn, invoking ``on_token(chunk)`` for text deltas."""
        payload_messages: list[dict[str, Any]] = []
        effective_system = system_prompt or self.instructions
        if effective_system:
            payload_messages.append({"role": "system", "content": effective_system})
        payload_messages.extend(messages)

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": payload_messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": schema["name"],
                        "description": schema.get("description", ""),
                        "parameters": schema.get(
                            "parameters",
                            {"type": "object", "properties": {}},
                        ),
                    },
                }
                for schema in tools
            ]
            kwargs["tool_choice"] = "auto"

        content_parts: list[str] = []
        tc_buffers: dict[int, dict[str, str]] = {}
        usage = TokenUsage()

        stream = self.client.chat.completions.create(**kwargs)
        for chunk in stream:
            usage_obj = getattr(chunk, "usage", None)
            if usage_obj is not None:
                usage = TokenUsage(
                    input_tokens=int(getattr(usage_obj, "prompt_tokens", 0) or 0),
                    output_tokens=int(getattr(usage_obj, "completion_tokens", 0) or 0),
                )
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            if delta is None:
                continue

            text_delta = getattr(delta, "content", None)
            if isinstance(text_delta, str) and text_delta:
                content_parts.append(text_delta)
                if callable(on_token):
                    on_token(text_delta)

            for raw_tc in getattr(delta, "tool_calls", None) or []:
                idx = int(getattr(raw_tc, "index", 0) or 0)
                buf = tc_buffers.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                tc_id = getattr(raw_tc, "id", None)
                if tc_id:
                    buf["id"] = str(tc_id)
                fn = getattr(raw_tc, "function", None)
                if fn is not None:
                    if getattr(fn, "name", None):
                        buf["name"] += str(fn.name)
                    if getattr(fn, "arguments", None):
                        buf["arguments"] += str(fn.arguments)

        self.last_usage = usage
        tool_calls = [
            ToolCall(
                id=buf["id"],
                name=buf["name"],
                arguments=_parse_arguments(buf["arguments"]),
            )
            for _, buf in sorted(tc_buffers.items())
            if buf["name"]
        ]
        return LLMResponse(
            content="".join(content_parts).strip(),
            tool_calls=tool_calls,
            usage=usage,
        )
