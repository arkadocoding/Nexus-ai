"""Tests for NEXUS built-in tools and ToolRegistry schemas."""

import json

from app.memory import Memory
from app.tools import (
    CalculatorTool,
    DateTimeTool,
    NotesTool,
    ToolRegistry,
    WorkspaceFileTool,
    create_default_registry,
)


def test_calculator_supports_safe_extended_arithmetic() -> None:
    calc = CalculatorTool()
    assert calc.execute(expression="2 ** 8") == "256"
    assert calc.execute(expression="17 % 5") == "2"
    assert calc.execute(expression="17 // 5") == "3"
    assert calc.execute(expression="-(3 + 4) * 2") == "-14"


def test_calculator_blocks_huge_exponent_dos() -> None:
    calc = CalculatorTool()
    result = calc.execute(expression="9 ** 99999")
    assert result.startswith("Error:")


def test_calculator_blocks_code_injection() -> None:
    calc = CalculatorTool()
    result = calc.execute(expression="__import__('os').system('echo hi')")
    assert result == "Error: expression contains unsupported characters."


def test_calculator_validates_required_and_unexpected_arguments() -> None:
    calc = CalculatorTool()
    assert calc.validate_arguments({}) is not None
    assert calc.validate_arguments({"expression": "1+1", "extra": 123}) is not None
    assert calc.validate_arguments({"expression": "1+1"}) is None


def test_datetime_tool_utc_and_invalid_timezone() -> None:
    tool = DateTimeTool()
    data = json.loads(tool.execute())
    assert data["timezone"] == "UTC"
    assert "iso" in data and "date" in data and "time" in data

    error = tool.execute(timezone_name="Not/A_Zone")
    assert error.startswith("Error:")


def test_notes_tool_crud_and_search() -> None:
    memory = Memory()
    tool = NotesTool(memory)

    saved = json.loads(
        tool.execute(
            action="save",
            key="language",
            content="User prefers Python",
            tags=["pref"],
        )
    )
    assert saved["status"] == "saved"

    fetched = json.loads(tool.execute(action="get", key="language"))
    assert fetched["content"] == "User prefers Python"

    searched = json.loads(tool.execute(action="search", query="python"))
    assert searched["count"] == 1

    listed = json.loads(tool.execute(action="list"))
    assert listed["count"] == 1

    deleted = json.loads(tool.execute(action="delete", key="language"))
    assert deleted["status"] == "deleted"

    missing = tool.execute(action="get", key="language")
    assert missing.startswith("Error:")


def test_workspace_file_tool_read_write_list_and_sandbox(tmp_path) -> None:
    tool = WorkspaceFileTool(tmp_path)

    written = json.loads(
        tool.execute(action="write", path="notes/hello.txt", content="hello nexus")
    )
    assert written["status"] == "written"
    assert written["path"] == "notes/hello.txt"

    content = tool.execute(action="read", path="notes/hello.txt")
    assert content == "hello nexus"

    listing = json.loads(tool.execute(action="list", path="notes"))
    assert listing["entries"][0]["name"] == "hello.txt"

    blocked_read = tool.execute(action="read", path="../outside.txt")
    assert blocked_read.startswith("Error: access denied:")

    blocked_write = tool.execute(
        action="write", path="../../evil.txt", content="nope"
    )
    assert blocked_write.startswith("Error: access denied:")


def test_registry_schemas_and_prompt_formatting() -> None:
    memory = Memory()
    registry = create_default_registry(memory=memory)
    names = {tool.name for tool in registry.list_tools()}
    assert {"calculator", "current_datetime", "memory_notes"} <= names

    schemas = registry.to_schemas()
    assert any(schema["name"] == "calculator" for schema in schemas)
    prompt_text = registry.format_for_prompt()
    assert "calculator" in prompt_text
    assert "parameters:" in prompt_text

    assert registry.unregister("calculator") is True
    assert registry.get("calculator") is None

    empty_registry = ToolRegistry()
    assert empty_registry.format_for_prompt() == "(no tools registered)"
