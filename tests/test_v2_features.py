"""Tests for NEXUS native tool-calling, expanded tools, memory search/budgets, HTTP server, and benchmarks."""

from __future__ import annotations

import json
import threading
import urllib.request
from typing import Any

from app.benchmark import run_benchmarks
from app.brain import Brain
from app.config import load_config
from app.llm import LLMResponse, TokenUsage, ToolCall
from app.memory import Memory
from app.server import create_server
from app.tools import ShellTool, WebFetchTool, WorkspaceFileTool, create_default_registry


class FakeNativeLLM:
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


def test_native_tool_loop_executes_tracks_usage_and_emits_events() -> None:
    events: list[dict[str, Any]] = []
    llm = FakeNativeLLM(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="t1", name="calculator", arguments={"expression": "6 * 7"})],
                usage=TokenUsage(input_tokens=30, output_tokens=10),
            ),
            LLMResponse(content="The answer is 42.", usage=TokenUsage(input_tokens=45, output_tokens=8)),
        ]
    )
    brain = Brain(llm_client=llm, mode="auto", on_event=events.append)
    reply = brain.handle_message("What is 6 * 7?")

    assert reply == "The answer is 42."
    assert brain.last_state is not None
    assert brain.last_state.mode == "native"
    assert brain.last_state.observation == "42"
    assert brain.last_state.usage == {"input_tokens": 75, "output_tokens": 18, "total_tokens": 93}
    assert any(e["stage"] == "tool" and e["tool"] == "calculator" for e in events)


def test_native_mode_stops_on_non_recoverable_access_denied(tmp_path) -> None:
    reg = create_default_registry(workspace_dir=tmp_path)
    llm = FakeNativeLLM(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="workspace_files",
                        arguments={"action": "read", "path": "../secret.txt"},
                    )
                ]
            )
        ]
    )
    brain = Brain(llm_client=llm, tool_registry=reg, mode="native", max_retries=3)
    reply = brain.handle_message("Read ../secret.txt")
    assert "access denied" in reply.lower()
    assert brain.last_state is not None
    assert brain.last_state.retry_count == 0


def test_workspace_replace_search_and_delete(tmp_path) -> None:
    tool = WorkspaceFileTool(tmp_path)
    tool.execute(action="write", path="app.txt", content="hello world\nfoo bar\n")

    replaced = json.loads(
        tool.execute(action="replace", path="app.txt", old_text="world", new_text="nexus")
    )
    assert replaced["status"] == "replaced"
    assert "hello nexus" in tool.execute(action="read", path="app.txt")

    search = json.loads(tool.execute(action="search", query="nexus"))
    assert search["count"] == 1
    assert search["matches"][0]["path"] == "app.txt"

    deleted = json.loads(tool.execute(action="delete", path="app.txt"))
    assert deleted["status"] == "deleted"
    assert tool.execute(action="read", path="app.txt").startswith("Error:")


def test_web_fetch_blocks_ssrf_targets() -> None:
    tool = WebFetchTool()
    assert tool.execute(url="file:///etc/passwd").startswith("Error: access denied:")
    assert tool.execute(url="http://localhost:8080/admin").startswith("Error: access denied:")
    assert tool.execute(url="http://127.0.0.1/secret").startswith("Error: access denied:")
    assert tool.execute(url="http://169.254.169.254/latest/meta-data/").startswith("Error: access denied:")


def test_shell_tool_scoped_to_workspace(tmp_path) -> None:
    tool = ShellTool(tmp_path)
    out = json.loads(tool.execute(command="echo nexus_ok"))
    assert out["exit_code"] == 0
    assert "nexus_ok" in out["stdout"]

    fail = tool.execute(command="exit 3")
    assert fail.startswith("Error: command exited with code 3")


def test_memory_token_budget_search_export_and_delete() -> None:
    mem = Memory(db_path=":memory:", session_id="s1", max_context_tokens=20)
    mem.add("user", "very old message " * 10)
    mem.add("assistant", "old reply " * 10)
    mem.add("user", "recent nexus ping")
    mem.add("assistant", "pong")

    recent = mem.get_recent_messages()
    assert recent[-1]["content"] == "pong"
    assert len(recent) < 4

    hits = mem.search_messages("nexus ping", all_sessions=True)
    assert len(hits) == 1 and hits[0]["session_id"] == "s1"

    exported = mem.export_session("s1")
    assert exported["message_count"] == 4

    mem.switch_session("s2")
    assert mem.delete_session("s1") is True
    assert "s1" not in mem.list_sessions()
    mem.close()


def test_http_server_endpoints(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("NEXUS_DB_PATH", str(tmp_path / "srv.db"))
    monkeypatch.setenv("NEXUS_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    config = load_config(load_env_file=False)

    llm = FakeNativeLLM([LLMResponse(content="Server reply!", usage=TokenUsage(10, 5))])
    mem = Memory(db_path=config.db_path)
    reg = create_default_registry(memory=mem, workspace_dir=config.workspace_dir)
    brain = Brain(llm_client=llm, memory=mem, tool_registry=reg, mode="auto")

    server = create_server(brain, config, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert "NEXUS" in html

        health = json.loads(urllib.request.urlopen(f"{base}/health").read())
        assert health["status"] == "ok" and health["mode"] == "native"

        req = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps({"message": "hi", "session_id": "web1"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        chat = json.loads(urllib.request.urlopen(req).read())
        assert chat["response"] == "Server reply!"
        assert chat["session_id"] == "web1"
        assert chat["usage"]["total_tokens"] == 15

        note_req = urllib.request.Request(
            f"{base}/api/notes",
            data=json.dumps({"key": "k1", "content": "v1"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        assert json.loads(urllib.request.urlopen(note_req).read())["status"] == "saved"
        notes = json.loads(urllib.request.urlopen(f"{base}/api/notes").read())
        assert len(notes["notes"]) == 1
    finally:
        server.shutdown()
        server.server_close()
        mem.close()


def test_offline_benchmark_suite_passes() -> None:
    report = run_benchmarks()
    assert report["passed"] == report["total"]
    assert report["pass_rate"] == 1.0


def test_presets_and_streaming_sse(monkeypatch, tmp_path) -> None:
    from app.main import build_brain, handle_slash_command
    from app.presets import get_preset

    assert "research" in get_preset("research").name

    class StreamFakeLLM(FakeNativeLLM):
        def stream_with_tools(self, messages, tools=None, *, system_prompt=None, on_token=None):
            for tok in ["Hello ", "NEXUS!"]:
                if on_token:
                    on_token(tok)
            return LLMResponse(content="Hello NEXUS!", usage=TokenUsage(12, 4))

    monkeypatch.setenv("NEXUS_DB_PATH", str(tmp_path / "s.db"))
    monkeypatch.setenv("NEXUS_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    config = load_config(load_env_file=False)

    brain = build_brain(config, llm_client=StreamFakeLLM([]), preset="coder")
    assert brain.tools.get("shell") is not None

    handled, out = handle_slash_command("/preset tutor", brain, config)
    assert handled is True and "tutor" in (out or "")

    tokens: list[str] = []
    reply = brain.handle_message("hi", on_token=tokens.append)
    assert reply == "Hello NEXUS!"
    assert tokens == ["Hello ", "NEXUS!"]

    server = create_server(brain, config, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/chat/stream",
            data=json.dumps({"message": "stream"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        body = urllib.request.urlopen(req).read().decode("utf-8")
        assert "event: token" in body
        assert "event: done" in body
        assert "Hello NEXUS!" in body
    finally:
        server.shutdown()
        server.server_close()
        brain.memory.close()


def test_jarvis_preset_system_status_and_briefing(monkeypatch, tmp_path) -> None:
    from app.main import build_brain
    from app.voice import build_briefing

    monkeypatch.setenv("NEXUS_DB_PATH", str(tmp_path / "j.db"))
    monkeypatch.setenv("NEXUS_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    config = load_config(load_env_file=False)

    brain = build_brain(config, llm_client=FakeNativeLLM([]), preset="jarvis")
    assert brain.tools.get("system_status") is not None
    assert brain.tools.get("shell") is not None
    assert brain.tools.get("web_fetch") is not None

    status = json.loads(brain.tools.get("system_status").execute())
    assert "os" in status and "disk_gb" in status

    briefing = build_briefing(brain)
    assert "sir" in briefing["greeting"].lower()
    assert briefing["tools_count"] >= 6

    server = create_server(brain, config, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        data = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/briefing").read())
        assert "greeting" in data and "system" in data
    finally:
        server.shutdown()
        server.server_close()
        brain.memory.close()


