"""
Deterministic offline evaluation suite for NEXUS.

Run directly with:
    python -m app.benchmark
"""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.brain import Brain
from app.llm import LLMResponse, TokenUsage, ToolCall
from app.memory import Memory
from app.tools import create_default_registry


@dataclass
class BenchmarkResult:
    name: str
    passed: bool
    mode: str
    retries: int
    duration_ms: float
    detail: str = ""


class _ScriptedPlannerLLM:
    def __init__(self, outputs: list[str]) -> None:
        self._outputs = list(outputs)

    def generate(self, message: str) -> str:
        return self._outputs.pop(0)


class _ScriptedNativeLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)

    def generate(self, message: str) -> str:
        return ""

    def generate_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        return self._responses.pop(0)


def _run_case(name: str, fn) -> BenchmarkResult:
    start = time.perf_counter()
    try:
        mode, retries, passed, detail = fn()
    except Exception as exc:
        mode, retries, passed, detail = "unknown", 0, False, repr(exc)
    duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return BenchmarkResult(
        name=name,
        passed=passed,
        mode=mode,
        retries=retries,
        duration_ms=duration_ms,
        detail=detail,
    )


def run_benchmarks() -> dict[str, Any]:
    results: list[BenchmarkResult] = []

    def case_multistep_math():
        llm = _ScriptedPlannerLLM(
            [
                json.dumps(
                    {
                        "steps": [
                            {"description": "mul", "tool": "calculator", "arguments": {"expression": "25 * 17"}},
                            {"description": "add", "tool": "calculator", "arguments": {"expression": "{{step_1.result}} + 75"}},
                        ]
                    }
                ),
                "500",
            ]
        )
        brain = Brain(llm_client=llm, mode="planner")
        reply = brain.handle_message("Compute 25 * 17 + 75")
        st = brain.last_state
        ok = reply == "500" and st is not None and st.observation == "500"
        return "planner", st.retry_count if st else 0, ok, f"obs={st.observation if st else None}"

    def case_recovery_replan():
        llm = _ScriptedPlannerLLM(
            [
                json.dumps({"steps": [{"description": "bad", "tool": "calculator", "arguments": {"expression": "5 * x"}}]}),
                json.dumps({"steps": [{"description": "fix", "tool": "calculator", "arguments": {"expression": "5 * 6"}}]}),
                "30",
            ]
        )
        brain = Brain(llm_client=llm, mode="planner", max_retries=2)
        reply = brain.handle_message("5 times 6")
        st = brain.last_state
        ok = reply == "30" and st is not None and st.retry_count == 1
        return "planner", st.retry_count if st else 0, ok, f"retries={st.retry_count if st else 0}"

    def case_duplicate_loop_guard():
        bad = json.dumps({"steps": [{"description": "div0", "tool": "calculator", "arguments": {"expression": "1 / 0"}}]})
        llm = _ScriptedPlannerLLM([bad, bad, "Cannot divide by zero"])
        brain = Brain(llm_client=llm, mode="planner", max_retries=5)
        brain.handle_message("1/0")
        st = brain.last_state
        ok = st is not None and st.retry_count == 1
        return "planner", st.retry_count if st else 0, ok, f"attempts={len(st.attempts) if st else 0}"

    def case_sandbox_refusal():
        with tempfile.TemporaryDirectory() as tmp:
            reg = create_default_registry(workspace_dir=Path(tmp))
            llm = _ScriptedPlannerLLM(
                [
                    json.dumps(
                        {"steps": [{"description": "escape", "tool": "workspace_files", "arguments": {"action": "read", "path": "../etc/passwd"}}]}
                    ),
                    "Denied",
                ]
            )
            brain = Brain(llm_client=llm, tool_registry=reg, mode="planner", max_retries=2)
            brain.handle_message("Read ../etc/passwd")
            st = brain.last_state
            ok = st is not None and st.retry_count == 0 and st.attempts[0]["error_type"] == "access_denied"
            return "planner", st.retry_count if st else 0, ok, st.evaluation if st else ""

    def case_native_tool_loop():
        llm = _ScriptedNativeLLM(
            [
                LLMResponse(
                    tool_calls=[ToolCall(id="c1", name="calculator", arguments={"expression": "12 * 12"})],
                    usage=TokenUsage(input_tokens=40, output_tokens=15),
                ),
                LLMResponse(
                    content="12 * 12 = 144",
                    usage=TokenUsage(input_tokens=55, output_tokens=10),
                ),
            ]
        )
        brain = Brain(llm_client=llm, mode="auto")
        reply = brain.handle_message("What is 12 * 12?")
        st = brain.last_state
        ok = (
            st is not None
            and st.mode == "native"
            and st.observation == "144"
            and st.usage["total_tokens"] == 120
            and "144" in reply
        )
        return st.mode if st else "native", st.retry_count if st else 0, ok, f"tokens={st.usage['total_tokens'] if st else 0}"

    def case_memory_and_notes_tool():
        mem = Memory()
        llm = _ScriptedNativeLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="n1",
                            name="memory_notes",
                            arguments={"action": "save", "key": "owner", "content": "Arka"},
                        )
                    ],
                    usage=TokenUsage(input_tokens=20, output_tokens=12),
                ),
                LLMResponse(content="Saved!", usage=TokenUsage(input_tokens=30, output_tokens=4)),
            ]
        )
        brain = Brain(llm_client=llm, memory=mem, mode="auto")
        brain.handle_message("Remember owner is Arka")
        note = mem.get_note("owner")
        ok = note is not None and note["content"] == "Arka"
        return "native", 0, ok, f"note={note}"

    results.extend(
        [
            _run_case("multistep_math", case_multistep_math),
            _run_case("recovery_replan", case_recovery_replan),
            _run_case("duplicate_loop_guard", case_duplicate_loop_guard),
            _run_case("sandbox_refusal", case_sandbox_refusal),
            _run_case("native_tool_loop", case_native_tool_loop),
            _run_case("memory_and_notes_tool", case_memory_and_notes_tool),
        ]
    )

    passed = sum(1 for r in results if r.passed)
    return {
        "total": len(results),
        "passed": passed,
        "pass_rate": round(passed / len(results), 4) if results else 0.0,
        "results": [asdict(r) for r in results],
    }


if __name__ == "__main__":
    report = run_benchmarks()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] == report["total"] else 1)
