"""Tests for the NEXUS Planner and JSON extraction."""

from app.planner import Planner, extract_json_object
from app.tools import CalculatorTool


class DummyLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.prompts: list[str] = []

    def generate(self, message: str) -> str:
        self.prompts.append(message)
        return self.response


def test_extract_json_object_handles_code_fence() -> None:
    raw = 'Here is the plan:\n```json\n{"steps": [{"description": "ok", "tool": null, "arguments": {}}]}\n```'
    parsed = extract_json_object(raw)
    assert isinstance(parsed, dict)
    assert len(parsed["steps"]) == 1


def test_extract_json_object_handles_embedded_prose() -> None:
    raw = 'Sure! {"steps": [{"description": "done", "tool": null, "arguments": {}}]} Hope that helps.'
    parsed = extract_json_object(raw)
    assert parsed["steps"][0]["description"] == "done"


def test_planner_includes_tool_schemas_context_and_notes() -> None:
    llm = DummyLLM(
        '{"steps": [{"description": "Calc", "tool": "calculator", "arguments": {"expression": "2 + 2"}}]}'
    )
    planner = Planner(llm)

    steps = planner.create_plan(
        "Double it",
        [CalculatorTool()],
        context="User: Compute 2\nNEXUS: 2",
        notes=[{"key": "factor", "content": "Always multiply by 2"}],
    )

    assert len(steps) == 1
    assert steps[0].tool == "calculator"
    prompt = llm.prompts[0]
    assert '"expression"' in prompt
    assert "User: Compute 2" in prompt
    assert "Always multiply by 2" in prompt


def test_planner_rejects_unknown_tools_and_falls_back() -> None:
    llm = DummyLLM(
        '{"steps": [{"description": "Use ghost tool", "tool": "nonexistent", "arguments": {}}]}'
    )
    planner = Planner(llm)
    steps = planner.create_plan("Do something", [CalculatorTool()])

    assert len(steps) == 1
    assert steps[0].tool is None


def test_planner_caps_steps_to_max_steps() -> None:
    raw_steps = ", ".join(
        '{"description": "Step", "tool": null, "arguments": {}}' for _ in range(5)
    )
    llm = DummyLLM(f'{{"steps": [{raw_steps}]}}')
    planner = Planner(llm, max_steps=3)

    steps = planner.create_plan("Many steps", [])
    assert len(steps) == 3


def test_planner_falls_back_on_llm_exception() -> None:
    class BrokenLLM:
        def generate(self, message: str) -> str:
            raise RuntimeError("LLM offline")

    planner = Planner(BrokenLLM())
    steps = planner.create_plan("Hello", [CalculatorTool()])
    assert len(steps) == 1
    assert steps[0].tool is None


def test_planner_replan_includes_failure_history_and_feedback() -> None:
    llm = DummyLLM(
        '```json\n{"steps": [{"description": "Retry", "tool": "calculator", "arguments": {"expression": "10 / 2"}}]}\n```'
    )
    planner = Planner(llm)
    steps = planner.replan(
        "Compute ratio",
        [CalculatorTool()],
        previous_history=[
            {
                "step": 1,
                "tool": "calculator",
                "arguments": {"expression": "10 / 0"},
                "result": "Error: division by zero.",
                "success": False,
            }
        ],
        evaluation_feedback="Step 1 failed with division by zero.",
        attempt=1,
    )

    assert len(steps) == 1
    assert steps[0].arguments == {"expression": "10 / 2"}
    prompt = llm.prompts[0]
    assert "Recovery attempt: 1" in prompt
    assert "division by zero" in prompt
