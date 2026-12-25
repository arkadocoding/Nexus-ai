"""
Tests for the NEXUS Brain, Memory, Tools,
Planner, Executor, Evaluator, RecoveryPolicy,
AgentState, and Evaluation system.
"""

from app.brain import AgentState, Brain
from app.memory import Memory
from app.tools import CalculatorTool, ToolRegistry


class FakeLLMClient:
    """Fake LLM client used to test NEXUS deterministically."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def generate(self, message: str) -> str:
        """Return predictable responses for different NEXUS stages."""

        self.calls.append(message)

        # -------------------------------------------------
        # PLANNER
        # -------------------------------------------------
        if "You are the planning engine for NEXUS." in message:
            if "User request:\nWhat is 25 * 17?" in message:
                return (
                    '{"steps": ['
                    '{'
                    '"description": "Calculate 25 * 17", '
                    '"tool": "calculator", '
                    '"arguments": {"expression": "25 * 17"}'
                    '}'
                    ']}'
                )

            return (
                '{"steps": ['
                '{'
                '"description": "Answer the user\'s request directly.", '
                '"tool": null, '
                '"arguments": {}'
                '}'
                ']}'
            )

        # -------------------------------------------------
        # LEGACY DECISION ENGINE
        # -------------------------------------------------
        if "You are the decision engine for NEXUS." in message:
            if "User message:\nWhat is 25 * 17?" in message:
                return (
                    '{"tool": "calculator", '
                    '"arguments": {"expression": "25 * 17"}}'
                )

            return (
                '{"tool": null, '
                '"arguments": {}}'
            )

        # -------------------------------------------------
        # EXECUTOR RESPONSE
        # -------------------------------------------------
        if "A plan was executed." in message:
            return "The answer is 425."

        # -------------------------------------------------
        # LEGACY TOOL RESPONSE
        # -------------------------------------------------
        if "A tool was used." in message:
            return "The answer is 425."

        # -------------------------------------------------
        # NORMAL RESPONSE
        # -------------------------------------------------
        return "Normal NEXUS response."


# =========================================================
# BASIC BRAIN TESTS
# =========================================================


def test_brain_returns_normal_response() -> None:
    """Brain should return a normal LLM response."""

    fake_client = FakeLLMClient()

    brain = Brain(
        llm_client=fake_client
    )

    response = brain.handle_message(
        "Hello NEXUS"
    )

    assert response == "Normal NEXUS response."


def test_brain_stores_conversation() -> None:
    """Brain should store user and assistant messages."""

    fake_client = FakeLLMClient()
    memory = Memory()

    brain = Brain(
        llm_client=fake_client,
        memory=memory,
    )

    brain.handle_message(
        "Hello NEXUS"
    )

    messages = memory.get_messages()

    assert len(messages) == 2

    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "Hello NEXUS"

    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"] == (
        "Normal NEXUS response."
    )


def test_brain_uses_previous_conversation() -> None:
    """Brain should include previous conversation."""

    fake_client = FakeLLMClient()

    brain = Brain(
        llm_client=fake_client
    )

    brain.handle_message(
        "My favorite language is Python."
    )

    brain.handle_message(
        "What is my favorite language?"
    )

    last_call = fake_client.calls[-1]

    assert (
        "My favorite language is Python."
        in last_call
    )

    assert (
        "What is my favorite language?"
        in last_call
    )


# =========================================================
# CALCULATOR TESTS
# =========================================================


def test_calculator_tool() -> None:
    """Calculator should correctly calculate expressions."""

    calculator = CalculatorTool()

    result = calculator.execute(
        expression="25 * 17"
    )

    assert result == "425"


def test_calculator_rejects_unsupported_characters() -> None:
    """Calculator should reject unsupported input."""

    calculator = CalculatorTool()

    result = calculator.execute(
        expression="25 * abc"
    )

    assert (
        result
        == "Error: expression contains "
        "unsupported characters."
    )


def test_calculator_handles_missing_expression() -> None:
    """Calculator should handle missing expressions."""

    calculator = CalculatorTool()

    result = calculator.execute()

    assert result == (
        "Error: expression is required."
    )


def test_calculator_handles_division_by_zero() -> None:
    """Calculator should safely handle division by zero."""

    calculator = CalculatorTool()

    result = calculator.execute(
        expression="10 / 0"
    )

    assert result == (
        "Error: division by zero."
    )


# =========================================================
# TOOL REGISTRY TESTS
# =========================================================


def test_tool_registry() -> None:
    """ToolRegistry should register and retrieve tools."""

    registry = ToolRegistry()
    calculator = CalculatorTool()

    registry.register(
        calculator
    )

    assert (
        registry.get("calculator")
        is calculator
    )

    assert len(
        registry.list_tools()
    ) == 1


# =========================================================
# BRAIN + CALCULATOR
# =========================================================


def test_brain_uses_calculator() -> None:
    """
    Brain should plan and execute the calculator
    when a calculation is required.
    """

    fake_client = FakeLLMClient()

    brain = Brain(
        llm_client=fake_client
    )

    response = brain.handle_message(
        "What is 25 * 17?"
    )

    assert response == (
        "The answer is 425."
    )

    assert any(
        "You are the planning engine for NEXUS."
        in call
        for call in fake_client.calls
    )

    assert any(
        "425" in call
        for call in fake_client.calls
    )


# =========================================================
# LEGACY DECISION COMPATIBILITY
# =========================================================


def test_unknown_tool_is_handled() -> None:
    """Brain should safely handle an unknown tool."""

    fake_client = FakeLLMClient()

    registry = ToolRegistry()

    brain = Brain(
        llm_client=fake_client,
        tool_registry=registry,
    )

    result = brain._execute_tool(
        "does_not_exist",
        {},
    )

    assert "does_not_exist" in result


def test_invalid_tool_decision_is_rejected() -> None:
    """Invalid tool decisions should become no-tool decisions."""

    fake_client = FakeLLMClient()

    brain = Brain(
        llm_client=fake_client
    )

    decision = brain._validate_decision(
        {
            "tool": "does_not_exist",
            "arguments": {},
        }
    )

    assert decision == {
        "tool": None,
        "arguments": {},
    }


def test_invalid_arguments_are_rejected() -> None:
    """Tool arguments must be a dictionary."""

    fake_client = FakeLLMClient()

    brain = Brain(
        llm_client=fake_client
    )

    decision = brain._validate_decision(
        {
            "tool": "calculator",
            "arguments": "25 * 17",
        }
    )

    assert decision == {
        "tool": None,
        "arguments": {},
    }


def test_invalid_decision_format_is_rejected() -> None:
    """Non-dictionary decisions should be rejected."""

    fake_client = FakeLLMClient()

    brain = Brain(
        llm_client=fake_client
    )

    decision = brain._validate_decision(
        "calculator"
    )

    assert decision == {
        "tool": None,
        "arguments": {},
    }


# =========================================================
# AGENT STATE TESTS
# =========================================================


def test_agent_state_defaults() -> None:
    """AgentState should initialize with safe defaults."""

    state = AgentState(
        user_message="Hello NEXUS"
    )

    assert state.user_message == (
        "Hello NEXUS"
    )

    assert state.decision == {}

    assert state.tool_name is None

    assert state.arguments == {}

    assert state.plan == []

    assert state.observation is None

    assert state.observations == []

    assert state.execution_history == []

    assert state.evaluation == ""

    assert state.final_response == ""


def test_agent_state_tracks_normal_response() -> None:
    """AgentState should track a normal response."""

    fake_client = FakeLLMClient()

    brain = Brain(llm_client=fake_client)

    response = brain.handle_message("Hello NEXUS")

    assert brain.last_state is not None
    assert brain.last_state.user_message == "Hello NEXUS"
    assert brain.last_state.decision == {"tool": None, "arguments": {}}
    assert brain.last_state.evaluation == "No tool required."
    assert brain.last_state.final_response == response
    assert brain.last_state.retry_count == 0
    assert any(event["stage"] == "plan" for event in brain.last_state.trace)
    assert any(event["stage"] == "respond" for event in brain.last_state.trace)


# =========================================================
# BOUNDED RECOVERY & REPLANNING TESTS
# =========================================================


class ScriptedLLMClient:
    """Returns scripted responses for sequential planning/replanning/response calls."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[str] = []

    def generate(self, message: str) -> str:
        self.calls.append(message)
        if not self._responses:
            raise AssertionError("Unexpected extra LLM call.")
        return self._responses.pop(0)


def test_brain_recovers_after_failed_plan() -> None:
    """Brain should replan and succeed after a recoverable tool failure."""
    client = ScriptedLLMClient(
        [
            # Initial plan: bad expression (unsupported characters)
            '{"steps": [{"description": "Bad calc", "tool": "calculator", "arguments": {"expression": "10 * abc"}}]}',
            # Replan: fixed valid expression
            '{"steps": [{"description": "Fixed calc", "tool": "calculator", "arguments": {"expression": "10 * 5"}}]}',
            # Final response
            "The result is 50.",
        ]
    )

    brain = Brain(llm_client=client, max_retries=2)
    response = brain.handle_message("Multiply 10 by 5")

    assert response == "The result is 50."
    assert brain.last_state is not None
    assert brain.last_state.retry_count == 1
    assert len(brain.last_state.attempts) == 2
    assert brain.last_state.attempts[0]["success"] is False
    assert brain.last_state.attempts[1]["success"] is True
    assert brain.last_state.observation == "50"
    assert any(event["stage"] == "replan" for event in brain.last_state.trace)


def test_brain_stops_on_duplicate_failure_loop() -> None:
    """Brain must stop retrying when a replan repeats the exact same failing call."""
    bad_plan = (
        '{"steps": [{"description": "Same bad calc", '
        '"tool": "calculator", "arguments": {"expression": "10 / 0"}}]}'
    )
    client = ScriptedLLMClient(
        [
            bad_plan,  # initial plan
            bad_plan,  # identical failing replan
            "Division by zero is not allowed.",
        ]
    )

    brain = Brain(llm_client=client, max_retries=3)
    response = brain.handle_message("Divide 10 by 0")

    assert "Division by zero" in response
    assert brain.last_state is not None
    assert brain.last_state.retry_count == 1
    assert len(brain.last_state.attempts) == 2
    assert any(
        event["stage"] == "recovery_check"
        and event["allowed"] is False
        and "no progress" in event["reason"].lower()
        for event in brain.last_state.trace
    )


def test_brain_respects_max_retries_limit() -> None:
    """Brain must never exceed configured max_retries."""
    client = ScriptedLLMClient(
        [
            '{"steps": [{"description": "Try 1", "tool": "calculator", "arguments": {"expression": "1 / 0"}}]}',
            '{"steps": [{"description": "Try 2", "tool": "calculator", "arguments": {"expression": "2 / 0"}}]}',
            '{"steps": [{"description": "Try 3", "tool": "calculator", "arguments": {"expression": "3 / 0"}}]}',
            "Could not complete the calculation.",
        ]
    )

    brain = Brain(llm_client=client, max_retries=2)
    response = brain.handle_message("Divide by zero")

    assert "Could not complete" in response
    assert brain.last_state is not None
    assert brain.last_state.retry_count == 2
    assert len(brain.last_state.attempts) == 3


def test_brain_does_not_retry_non_recoverable_access_denied(tmp_path) -> None:
    """Security boundary errors (access_denied) must never trigger retries."""
    from app.tools import create_default_registry

    registry = create_default_registry(workspace_dir=tmp_path)
    client = ScriptedLLMClient(
        [
            '{"steps": [{"description": "Escape workspace", "tool": "workspace_files", "arguments": {"action": "read", "path": "../secret.txt"}}]}',
            "Access to that file path was denied.",
        ]
    )

    brain = Brain(llm_client=client, tool_registry=registry, max_retries=2)
    response = brain.handle_message("Read ../secret.txt")

    assert "denied" in response.lower()
    assert brain.last_state is not None
    assert brain.last_state.retry_count == 0
    assert len(brain.last_state.attempts) == 1
    assert brain.last_state.attempts[0]["error_type"] == "access_denied"


def test_brain_stops_when_replanner_falls_back_to_no_tool() -> None:
    """If replan returns a no-tool fallback, Brain explains failure instead of faking success."""
    client = ScriptedLLMClient(
        [
            '{"steps": [{"description": "Bad expr", "tool": "calculator", "arguments": {"expression": "10 / 0"}}]}',
            '{"steps": [{"description": "Explain inability", "tool": null, "arguments": {}}]}',
            "I cannot divide by zero.",
        ]
    )

    brain = Brain(llm_client=client, max_retries=2)
    response = brain.handle_message("Calculate 10 / 0")

    assert "cannot divide by zero" in response.lower()
    assert brain.last_state is not None
    assert brain.last_state.retry_count == 1
    assert len(brain.last_state.attempts) == 1
    assert brain.last_state.attempts[0]["success"] is False


def test_brain_passes_notes_and_prior_context_to_planner() -> None:
    """Planner should receive prior conversation turns and relevant saved notes."""
    memory = Memory()
    memory.save_note("tax_rate", "Sales tax rate is 18%", tags=["finance"])

    client = ScriptedLLMClient(
        [
            '{"steps": [{"description": "Reply directly", "tool": null, "arguments": {}}]}',
            "Noted! I will remember that.",
            '{"steps": [{"description": "Multiply by tax", "tool": "calculator", "arguments": {"expression": "100 * 1.18"}}]}',
            "With 18% tax, the total is 118.",
        ]
    )

    brain = Brain(llm_client=client, memory=memory)
    brain.handle_message("My subtotal is 100.")
    response = brain.handle_message("What is my total with tax_rate?")

    assert "118" in response
    second_planner_prompt = client.calls[2]
    assert "My subtotal is 100." in second_planner_prompt
    assert "Sales tax rate is 18%" in second_planner_prompt
