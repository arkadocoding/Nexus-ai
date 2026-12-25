"""
executor.py

Execution engine for NEXUS.

The Executor is responsible for:
- executing planned steps sequentially
- validating arguments against tool schemas
- passing observations between steps via {{step_N.result}}
- recording execution timing and structured error types
- enforcing step limits and stopping safely when a step fails
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from app.planner import PlanStep
from app.tools import ToolRegistry


@dataclass
class ExecutionRecord:
    """Record of one executed plan step."""

    step: int
    description: str
    tool: str | None
    arguments: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    success: bool = False
    duration_ms: float = 0.0
    error_type: str | None = None


class Executor:
    """
    Executes NEXUS plans sequentially.

    The Executor does not decide what to do.
    It only executes the plan it receives.
    """

    _REFERENCE_PATTERN = re.compile(r"\{\{step_(\d+)\.result\}\}")

    def __init__(
        self,
        tool_registry: ToolRegistry,
        *,
        max_steps: int = 10,
    ) -> None:
        self.tools = tool_registry
        self.max_steps = max(1, max_steps)

    def execute_plan(self, plan: list[PlanStep]) -> list[ExecutionRecord]:
        """
        Execute every step in a plan sequentially.

        Stops immediately when a step fails or ``max_steps`` is exceeded.
        """
        history: list[ExecutionRecord] = []

        for index, step in enumerate(plan, start=1):
            if index > self.max_steps:
                history.append(
                    ExecutionRecord(
                        step=index,
                        description=step.description,
                        tool=step.tool,
                        arguments=step.arguments,
                        result=(
                            f"Error: execution exceeded maximum step limit "
                            f"({self.max_steps})."
                        ),
                        success=False,
                        duration_ms=0.0,
                        error_type="max_steps_exceeded",
                    )
                )
                break

            record = self._execute_step(index, step, history)
            history.append(record)

            if not record.success:
                break

        return history

    def _execute_step(
        self,
        step_number: int,
        step: PlanStep,
        history: list[ExecutionRecord],
    ) -> ExecutionRecord:
        """Execute a single plan step with timing and error classification."""
        start = time.perf_counter()

        def elapsed_ms() -> float:
            return round((time.perf_counter() - start) * 1000.0, 2)

        resolved_arguments = self._resolve_arguments(step.arguments, history)
        if isinstance(resolved_arguments, str):
            return ExecutionRecord(
                step=step_number,
                description=step.description,
                tool=step.tool,
                arguments=step.arguments,
                result=resolved_arguments,
                success=False,
                duration_ms=elapsed_ms(),
                error_type="resolution_error",
            )

        if step.tool is None:
            return ExecutionRecord(
                step=step_number,
                description=step.description,
                tool=None,
                arguments=resolved_arguments,
                result="Step completed without tool execution.",
                success=True,
                duration_ms=elapsed_ms(),
                error_type=None,
            )

        tool = self.tools.get(step.tool)
        if tool is None:
            return ExecutionRecord(
                step=step_number,
                description=step.description,
                tool=step.tool,
                arguments=resolved_arguments,
                result=f"Error: unknown tool '{step.tool}'.",
                success=False,
                duration_ms=elapsed_ms(),
                error_type="unknown_tool",
            )

        validator = getattr(tool, "validate_arguments", None)
        if callable(validator):
            validation_error = validator(resolved_arguments)
            if isinstance(validation_error, str):
                return ExecutionRecord(
                    step=step_number,
                    description=step.description,
                    tool=step.tool,
                    arguments=resolved_arguments,
                    result=validation_error,
                    success=False,
                    duration_ms=elapsed_ms(),
                    error_type="invalid_arguments",
                )

        try:
            result = tool.execute(**resolved_arguments)
        except TypeError as error:
            return ExecutionRecord(
                step=step_number,
                description=step.description,
                tool=step.tool,
                arguments=resolved_arguments,
                result=f"Error: invalid tool arguments: {error}",
                success=False,
                duration_ms=elapsed_ms(),
                error_type="invalid_arguments",
            )
        except Exception as error:
            return ExecutionRecord(
                step=step_number,
                description=step.description,
                tool=step.tool,
                arguments=resolved_arguments,
                result=f"Error: tool execution failed: {error}",
                success=False,
                duration_ms=elapsed_ms(),
                error_type="execution_exception",
            )

        success = not self._is_error_result(result)
        error_type = None if success else self._classify_error_result(result)

        return ExecutionRecord(
            step=step_number,
            description=step.description,
            tool=step.tool,
            arguments=resolved_arguments,
            result=result,
            success=success,
            duration_ms=elapsed_ms(),
            error_type=error_type,
        )

    def _resolve_arguments(
        self,
        arguments: dict[str, Any],
        history: list[ExecutionRecord],
    ) -> dict[str, Any] | str:
        """Resolve ``{{step_N.result}}`` references in step arguments."""
        resolved: dict[str, Any] = {}

        for key, value in arguments.items():
            resolved_value = self._resolve_value(value, history)
            if isinstance(resolved_value, _ResolutionError):
                return resolved_value.message
            resolved[key] = resolved_value

        return resolved

    def _resolve_value(
        self,
        value: Any,
        history: list[ExecutionRecord],
    ) -> Any:
        """Resolve step references recursively inside strings, dicts, and lists."""
        if isinstance(value, str):
            matches = list(self._REFERENCE_PATTERN.finditer(value))
            if not matches:
                return value

            resolved = value
            for match in matches:
                step_number = int(match.group(1))
                if step_number < 1:
                    return _ResolutionError("Error: invalid step reference.")

                if step_number > len(history):
                    return _ResolutionError(
                        f"Error: step_{step_number} result is not available."
                    )

                record = history[step_number - 1]
                if not record.success:
                    return _ResolutionError(
                        f"Error: step_{step_number} failed, so its result cannot be used."
                    )

                replacement = (
                    record.result
                    if isinstance(record.result, str)
                    else json.dumps(record.result, ensure_ascii=False, default=str)
                )
                resolved = resolved.replace(match.group(0), replacement)

            return resolved

        if isinstance(value, dict):
            nested: dict[str, Any] = {}
            for key, nested_value in value.items():
                resolved_value = self._resolve_value(nested_value, history)
                if isinstance(resolved_value, _ResolutionError):
                    return resolved_value
                nested[key] = resolved_value
            return nested

        if isinstance(value, list):
            nested_list: list[Any] = []
            for item in value:
                resolved_value = self._resolve_value(item, history)
                if isinstance(resolved_value, _ResolutionError):
                    return resolved_value
                nested_list.append(resolved_value)
            return nested_list

        return value

    @staticmethod
    def _is_error_result(result: Any) -> bool:
        """Determine whether a tool result represents failure."""
        if not isinstance(result, str):
            return False
        return result.startswith("Error:")

    @staticmethod
    def _classify_error_result(result: Any) -> str:
        """Classify a string error result into a coarse error category."""
        if isinstance(result, str):
            lowered = result.lower()
            if lowered.startswith("error: access denied"):
                return "access_denied"
            if lowered.startswith("error: invalid tool arguments"):
                return "invalid_arguments"
            if lowered.startswith("error: unknown tool"):
                return "unknown_tool"
        return "tool_error"


@dataclass
class _ResolutionError:
    """Internal representation of argument resolution failure."""

    message: str
