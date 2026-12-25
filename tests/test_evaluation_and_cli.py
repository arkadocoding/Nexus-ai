"""Tests for Evaluator classification, Config loading, and CLI helpers."""

from app.config import load_config
from app.evaluation import Evaluator
from app.executor import ExecutionRecord
from app.main import build_brain, format_trace, handle_slash_command


class FakeLLM:
    def generate(self, message: str) -> str:
        if "You are the planning engine for NEXUS." in message:
            return '{"steps": [{"description": "Reply", "tool": null, "arguments": {}}]}'
        return "Hello from NEXUS."


def test_evaluator_marks_access_denied_non_recoverable() -> None:
    evaluator = Evaluator()
    record = ExecutionRecord(
        step=1,
        description="Read outside workspace",
        tool="workspace_files",
        arguments={"action": "read", "path": "../secret"},
        result="Error: access denied: path escapes workspace directory.",
        success=False,
        error_type="access_denied",
    )
    evaluation = evaluator.evaluate([record])
    assert evaluation.success is False
    assert evaluation.recoverable is False
    assert evaluation.error_type == "access_denied"
    assert "access_denied" in evaluation.feedback


def test_evaluator_marks_tool_error_recoverable() -> None:
    evaluator = Evaluator()
    record = ExecutionRecord(
        step=1,
        description="Divide",
        tool="calculator",
        arguments={"expression": "1 / 0"},
        result="Error: division by zero.",
        success=False,
        error_type="tool_error",
    )
    evaluation = evaluator.evaluate([record])
    assert evaluation.success is False
    assert evaluation.recoverable is True
    assert "division by zero" in evaluation.feedback


def test_load_config_reads_env_overrides(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("NEXUS_MODEL", "custom-model")
    monkeypatch.setenv("NEXUS_MAX_RETRIES", "4")
    monkeypatch.setenv("NEXUS_MAX_STEPS", "7")

    config = load_config(load_env_file=False)
    assert config.api_key == "sk-test"
    assert config.model == "custom-model"
    assert config.max_retries == 4
    assert config.max_steps == 7


def test_cli_slash_commands_and_trace(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("NEXUS_DB_PATH", str(tmp_path / "cli.db"))
    monkeypatch.setenv("NEXUS_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    config = load_config(load_env_file=False)
    brain = build_brain(config, llm_client=FakeLLM(), session_id="cli-test")
    try:
        handled, out = handle_slash_command("/tools", brain, config)
        assert handled is True and out is not None
        assert "calculator" in out and "workspace_files" in out

        reply = brain.handle_message("Hi!")
        assert reply == "Hello from NEXUS."

        handled, trace_out = handle_slash_command("/trace", brain, config)
        assert handled is True and trace_out is not None
        assert "plan" in trace_out
        assert format_trace(brain.last_state) == trace_out

        handled, cfg_out = handle_slash_command("/config", brain, config)
        assert handled is True and cfg_out is not None
        assert "sk-test" not in cfg_out
        assert "configured" in cfg_out

        handled, new_out = handle_slash_command("/new second", brain, config)
        assert handled is True and new_out is not None
        assert brain.memory.session_id == "second"

        handled, sessions_out = handle_slash_command("/sessions", brain, config)
        assert handled is True and sessions_out is not None
        assert "cli-test" in sessions_out and "second" in sessions_out
    finally:
        brain.memory.close()
