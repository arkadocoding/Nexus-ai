"""
recovery.py

Recovery policy for NEXUS.

The RecoveryPolicy decides whether NEXUS is allowed to attempt another
plan after an execution failure, enforcing:
- bounded retries (max_retries)
- recoverability checks
- duplicate-failure (no-progress) loop prevention
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


def build_failure_signature(history: list[Any]) -> str:
    """
    Build a deterministic signature representing the failing execution.

    Used to detect when a recovery attempt repeats the exact same failing call.
    """
    if not history:
        return "empty"

    failed = next(
        (record for record in reversed(history) if not getattr(record, "success", True)),
        history[-1],
    )
    payload = {
        "tool": getattr(failed, "tool", None),
        "arguments": getattr(failed, "arguments", {}),
        "result": str(getattr(failed, "result", "")),
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)


@dataclass
class RecoveryPolicy:
    """
    Controls bounded recovery attempts.

    NEXUS must never retry forever or repeat identical failing actions.
    """

    max_retries: int = 2

    def can_retry(
        self,
        retry_count: int,
        recoverable: bool,
    ) -> bool:
        """Determine whether another recovery attempt is allowed."""
        if not recoverable:
            return False

        if retry_count >= self.max_retries:
            return False

        return True

    def should_retry(
        self,
        *,
        retry_count: int,
        recoverable: bool,
        previous_signatures: set[str] | None = None,
        current_signature: str | None = None,
    ) -> tuple[bool, str]:
        """
        Evaluate whether recovery should proceed, returning ``(allowed, reason)``.

        Blocks retries on non-recoverable errors, exhausted retry budget,
        or repeated identical failures (no-progress loops).
        """
        if not recoverable:
            return False, "Failure is not recoverable."

        if retry_count >= self.max_retries:
            return False, f"Retry limit reached ({self.max_retries})."

        if (
            previous_signatures is not None
            and current_signature is not None
            and current_signature in previous_signatures
        ):
            return False, "Repeated identical failure detected (no progress)."

        return True, f"Retry {retry_count + 1} of {self.max_retries} allowed."
