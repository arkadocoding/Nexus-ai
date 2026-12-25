"""
planner.py

Planning layer for NEXUS.

The Planner decides WHAT needs to happen using:
- the user's request
- recent conversation context
- relevant long-term notes
- available tool schemas

It also supports bounded replanning when a previous execution fails.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

_CODE_FENCE_PATTERN = re.compile(
    r"```(?:json)?\s*(.*?)```",
    re.DOTALL | re.IGNORECASE,
)


@dataclass
class PlanStep:
    """One step in a NEXUS execution plan."""

    description: str
    tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)


def extract_json_object(raw_text: str) -> Any:
    """
    Parse a JSON object from LLM output.

    Handles raw JSON, markdown-fenced JSON blocks, and JSON surrounded
    by brief explanatory prose.
    """
    if not isinstance(raw_text, str):
        raise TypeError("LLM output must be a string.")

    text = raw_text.strip()
    if not text:
        raise ValueError("LLM output is empty.")

    # 1. Direct JSON parse.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2. Markdown code-fence extraction.
    for match in _CODE_FENCE_PATTERN.finditer(text):
        fenced = match.group(1).strip()
        try:
            return json.loads(fenced)
        except json.JSONDecodeError:
            continue

    # 3. First valid JSON object embedded in prose.
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(text, index)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    raise json.JSONDecodeError("No valid JSON object found in output.", text, 0)


def _format_tools(available_tools: list[Any]) -> str:
    """Format tools (including parameter schemas when available) for prompts."""
    if not available_tools:
        return "(no tools available)"

    lines: list[str] = []
    for tool in available_tools:
        schema = getattr(tool, "parameters", None)
        if isinstance(schema, dict) and schema.get("properties"):
            schema_json = json.dumps(schema, ensure_ascii=False)
            lines.append(
                f"- {tool.name}: {tool.description}\n  parameters: {schema_json}"
            )
        else:
            lines.append(f"- {tool.name}: {tool.description}")
    return "\n".join(lines)


def _format_notes(notes: list[dict[str, Any]] | None) -> str:
    """Format saved long-term notes for planner prompts."""
    if not notes:
        return ""
    lines = [
        f"- {note.get('key', '')}: {note.get('content', '')}"
        for note in notes
        if note.get("key")
    ]
    return "\n".join(lines)


class Planner:
    """
    Creates and revises structured execution plans.

    The planner never executes tools; it only produces validated PlanStep lists.
    """

    def __init__(self, llm_client: Any, *, max_steps: int = 10) -> None:
        self.llm_client = llm_client
        self.max_steps = max(1, max_steps)

    def create_plan(
        self,
        user_message: str,
        available_tools: list[Any],
        *,
        context: str = "",
        notes: list[dict[str, Any]] | None = None,
        max_steps: int | None = None,
    ) -> list[PlanStep]:
        """Create an initial execution plan for the user's request."""
        tool_block = _format_tools(available_tools)
        step_limit = max(1, max_steps if max_steps is not None else self.max_steps)

        extra_sections: list[str] = []
        if context.strip():
            extra_sections.append(f"Recent conversation:\n{context.strip()}")
        notes_block = _format_notes(notes)
        if notes_block:
            extra_sections.append(f"Relevant long-term notes:\n{notes_block}")
        extra_text = ("\n\n" + "\n\n".join(extra_sections)) if extra_sections else ""

        prompt = f"""
You are the planning engine for NEXUS.

Your job is to create an execution plan.

Available tools:
{tool_block}{extra_text}

User request:
{user_message}

Create the smallest useful sequence of steps needed to solve the user's request.

Each step must contain:
- description
- tool
- arguments

Use "tool": null when a step does not need a tool.

Return ONLY valid JSON in this format:
{{
    "steps": [
        {{
            "description": "Calculate 25 * 17",
            "tool": "calculator",
            "arguments": {{
                "expression": "25 * 17"
            }}
        }}
    ]
}}

Rules:
1. Do not invent tools. Use ONLY tools listed above.
2. Match each tool's parameter schema exactly.
3. Keep the plan as short as possible (at most {step_limit} steps).
4. A later step may reference an earlier step result using {{{{step_N.result}}}}.
5. Use recent conversation and notes when resolving references like "that", "it", or saved preferences.
6. Do not execute anything yourself.
"""
        return self._generate_and_parse(prompt, available_tools, step_limit)

    def replan(
        self,
        user_message: str,
        available_tools: list[Any],
        *,
        previous_history: list[dict[str, Any]],
        evaluation_feedback: str,
        attempt: int,
        context: str = "",
        notes: list[dict[str, Any]] | None = None,
        max_steps: int | None = None,
    ) -> list[PlanStep]:
        """Create a revised execution plan after a previous plan failed."""
        tool_block = _format_tools(available_tools)
        step_limit = max(1, max_steps if max_steps is not None else self.max_steps)

        history_json = json.dumps(previous_history, ensure_ascii=False, default=str)
        extra_sections: list[str] = []
        if context.strip():
            extra_sections.append(f"Recent conversation:\n{context.strip()}")
        notes_block = _format_notes(notes)
        if notes_block:
            extra_sections.append(f"Relevant long-term notes:\n{notes_block}")
        extra_text = ("\n\n" + "\n\n".join(extra_sections)) if extra_sections else ""

        prompt = f"""
You are the planning engine for NEXUS.

A previous execution plan FAILED. Create a revised plan to recover.

Recovery attempt: {attempt}

Available tools:
{tool_block}{extra_text}

User request:
{user_message}

Previous execution history:
{history_json}

Failure feedback:
{evaluation_feedback}

Fix the cause of the failure (wrong tool, invalid arguments, bad expression,
broken step reference, or missing file/note). Do NOT repeat the exact same
failing step unchanged. If no tool can solve the request, return a single
no-tool step with "tool": null so NEXUS can explain clearly.

Return ONLY valid JSON in this format:
{{
    "steps": [
        {{
            "description": "Describe the revised step",
            "tool": null,
            "arguments": {{}}
        }}
    ]
}}

Rules:
1. Do not invent tools. Use ONLY tools listed above.
2. Match each tool's parameter schema exactly.
3. Keep the plan as short as possible (at most {step_limit} steps).
4. A later step may reference an earlier step result using {{{{step_N.result}}}}.
5. Do not repeat the failed tool call with identical arguments.
"""
        return self._generate_and_parse(prompt, available_tools, step_limit)

    def _generate_and_parse(
        self,
        prompt: str,
        available_tools: list[Any],
        step_limit: int,
    ) -> list[PlanStep]:
        """Call the LLM, extract JSON, and validate plan steps."""
        try:
            raw_plan = self.llm_client.generate(prompt)
            data = extract_json_object(raw_plan)
        except Exception:
            return self._fallback_plan()

        return self._parse_plan(data, available_tools, max_steps=step_limit)

    def _parse_plan(
        self,
        data: Any,
        available_tools: list[Any],
        user_message: str = "",
        *,
        max_steps: int | None = None,
    ) -> list[PlanStep]:
        """Validate and convert raw planner output into PlanStep instances."""
        if not isinstance(data, dict):
            return self._fallback_plan(user_message)

        raw_steps = data.get("steps")
        if not isinstance(raw_steps, list):
            return self._fallback_plan(user_message)

        available_names = {tool.name for tool in available_tools}
        step_limit = max(1, max_steps if max_steps is not None else self.max_steps)

        steps: list[PlanStep] = []
        for raw_step in raw_steps:
            if len(steps) >= step_limit:
                break

            if not isinstance(raw_step, dict):
                continue

            description = raw_step.get("description", "")
            tool = raw_step.get("tool")
            arguments = raw_step.get("arguments", {})

            if not isinstance(description, str):
                continue

            if tool is not None:
                if not isinstance(tool, str):
                    continue
                if tool not in available_names:
                    continue

            if not isinstance(arguments, dict):
                continue

            steps.append(
                PlanStep(
                    description=description,
                    tool=tool,
                    arguments=arguments,
                )
            )

        if not steps:
            return self._fallback_plan(user_message)

        return steps

    def _fallback_plan(self, user_message: str = "") -> list[PlanStep]:
        """Create a safe no-tool fallback plan."""
        return [
            PlanStep(
                description="Answer the user's request directly.",
                tool=None,
                arguments={},
            )
        ]
