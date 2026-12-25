"""
evaluation.py

Evaluation system for NEXUS.

The Evaluator analyzes execution results and determines:
- whether execution succeeded
- why it succeeded or failed
- what category of error occurred
- whether recovery/replanning is allowed and safe
- actionable feedback for the replanner
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_NON_RECOVERABLE_ERROR_TYPES = frozenset(
    {
        "access_denied",
        "max_steps_exceeded",
    }
)


@dataclass
class Evaluation:
    """Structured evaluation of an execution."""

    success: bool
    reason: str
    recoverable: bool = False
    step: int | None = None
    result: Any = None
    error_type: str | None = None
    feedback: str = ""


class Evaluator:
    """Evaluates execution history produced by NEXUS Executor."""

    def evaluate(self, history: list[Any]) -> Evaluation:
        """Evaluate the result of plan execution."""
        if not history:
            return Evaluation(
                success=False,
                reason="No execution occurred.",
                recoverable=False,
                error_type="empty_history",
                feedback="No steps were executed.",
            )

        failed_steps = [record for record in history if not record.success]
        if failed_steps:
            failed = failed_steps[-1]
            error_type = getattr(failed, "error_type", None)
            result = getattr(failed, "result", None)

            if error_type is None and isinstance(result, str):
                lowered = result.lower()
                if lowered.startswith("error: access denied"):
                    error_type = "access_denied"
                elif lowered.startswith("error: invalid tool arguments"):
                    error_type = "invalid_arguments"
                elif lowered.startswith("error: unknown tool"):
                    error_type = "unknown_tool"
                else:
                    error_type = "tool_error"

            recoverable = error_type not in _NON_RECOVERABLE_ERROR_TYPES
            tool_name = getattr(failed, "tool", None)
            feedback = (
                f"Step {failed.step} (tool={tool_name!r}, error_type={error_type}) "
                f"failed with: {result}"
            )

            return Evaluation(
                success=False,
                reason=f"Step {failed.step} failed.",
                recoverable=recoverable,
                step=failed.step,
                result=result,
                error_type=error_type,
                feedback=feedback,
            )

        latest = history[-1]
        return Evaluation(
            success=True,
            reason="all executed steps completed.",
            recoverable=False,
            step=latest.step,
            result=latest.result,
            error_type=None,
            feedback="All planned steps succeeded.",
        )
