"""
Entry point, interactive CLI, and HTTP server launcher for NEXUS.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from app.brain import AgentState, Brain
from app.config import NexusConfig, load_config
from app.llm import OpenAIClient
from app.memory import Memory
from app.presets import get_preset, list_presets
from app.tools import create_default_registry

__all__ = [
    "OpenAIClient",
    "build_brain",
    "format_trace",
    "handle_slash_command",
    "main",
]

_HELP_TEXT = """Available commands:
  /help             Show this help message
  /tools            List registered tools and their parameters
  /preset [name]    Show or switch workflow preset (default, research, coder, tutor, notes)
  /trace            Show the execution trace + token usage for the last turn
  /memory           Show active session message count and recent turns
  /search <query>   Search conversation history across all sessions
  /notes            List saved long-term notes
  /export           Export active session as JSON
  /clear            Clear messages in the current session
  /new <session>    Switch to a new or existing session
  /sessions         List all saved sessions
  /config           Show active runtime configuration
  exit | quit       Quit NEXUS"""


def build_brain(
    config: NexusConfig,
    *,
    llm_client: Any,
    session_id: str = "default",
    persist: bool = True,
    preset: str = "default",
    on_event: Any | None = None,
) -> Brain:
    chosen = get_preset(preset)
    db_path = config.db_path if persist else None
    memory = Memory(
        db_path=db_path,
        session_id=session_id,
        max_messages=config.max_context_messages,
        max_context_tokens=config.max_context_tokens,
    )
    registry = create_default_registry(
        memory=memory,
        workspace_dir=config.workspace_dir,
        allow_web_fetch=config.allow_web_fetch and chosen.enable_web_fetch,
        allow_shell=config.allow_shell or chosen.enable_shell,
    )
    system_prompt = (
        chosen.system_prompt if preset != "default" else config.system_prompt
    )
    return Brain(
        llm_client=llm_client,
        memory=memory,
        tool_registry=registry,
        mode=config.agent_mode,
        max_retries=config.max_retries,
        max_steps=config.max_steps,
        max_context_messages=config.max_context_messages,
        max_context_tokens=config.max_context_tokens,
        system_prompt=system_prompt,
        on_event=on_event,
    )


def format_trace(state: AgentState | None) -> str:
    if state is None:
        return "No execution trace recorded yet."
    lines = [
        f"Mode: {state.mode}",
        f"Request: {state.user_message}",
        f"Retries: {state.retry_count}",
        f"Tokens: {state.usage.get('total_tokens', 0)} (in={state.usage.get('input_tokens', 0)}, out={state.usage.get('output_tokens', 0)})",
        f"Evaluation: {state.evaluation or '(none)'}",
    ]
    if state.trace:
        lines.append("Trace:")
        for event in state.trace:
            stage = event.get("stage", "event")
            attempt = event.get("attempt")
            prefix = f"  [{stage}#{attempt}]" if attempt is not None else f"  [{stage}]"
            details = {k: v for k, v in event.items() if k not in {"stage", "attempt"}}
            lines.append(f"{prefix} {json.dumps(details, ensure_ascii=False, default=str)}")
    return "\n".join(lines)


def _format_config(config: NexusConfig) -> str:
    return "\n".join(
        [
            f"model: {config.model}",
            f"base_url: {config.base_url or '(default openai)'}",
            f"agent_mode: {config.agent_mode}",
            f"api_key: {'configured' if config.api_key else 'missing'}",
            f"db_path: {config.db_path}",
            f"workspace_dir: {config.workspace_dir}",
            f"allow_web_fetch: {config.allow_web_fetch}",
            f"allow_shell: {config.allow_shell}",
            f"max_retries: {config.max_retries}",
            f"max_steps: {config.max_steps}",
            f"max_context_messages: {config.max_context_messages}",
            f"max_context_tokens: {config.max_context_tokens}",
            f"timeout_seconds: {config.timeout_seconds}",
        ]
    )


def handle_slash_command(
    raw_input: str,
    brain: Brain,
    config: NexusConfig,
) -> tuple[bool, str | None]:
    stripped = raw_input.strip()
    if not stripped.startswith("/"):
        return False, None

    parts = stripped.split(maxsplit=1)
    command = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if command == "/help":
        return True, _HELP_TEXT
    if command == "/tools":
        return True, brain.tools.format_for_prompt()
    if command == "/preset":
        if not arg:
            return True, "\n".join(
                f"- {p.name}: {p.description}" for p in list_presets()
            )
        try:
            chosen = get_preset(arg)
        except ValueError as err:
            return True, str(err)
        brain.system_prompt = chosen.system_prompt
        return True, f"Switched preset to '{chosen.name}': {chosen.description}"
    if command == "/trace":
        return True, format_trace(brain.last_state)
    if command == "/memory":
        messages = brain.memory.get_messages()
        notes_count = len(brain.memory.list_notes())
        lines = [
            f"Session: {brain.memory.session_id}",
            f"Messages: {len(messages)}",
            f"Saved notes: {notes_count}",
        ]
        if messages:
            lines.append("Recent:")
            for msg in messages[-6:]:
                lines.append(f"  {msg['role']}: {msg['content'].replace(chr(10), ' ')[:120]}")
        return True, "\n".join(lines)
    if command == "/search":
        if not arg:
            return True, "Usage: /search <query>"
        hits = brain.memory.search_messages(arg, all_sessions=True)
        if not hits:
            return True, "No matching messages."
        return True, "\n".join(f"[{h['session_id']}] {h['role']}: {h['content'][:120]}" for h in hits)
    if command == "/notes":
        notes = brain.memory.list_notes()
        if not notes:
            return True, "No saved notes yet."
        return True, "\n".join(
            f"- {n['key']}: {n['content']}" + (f" [{', '.join(n['tags'])}]" if n["tags"] else "")
            for n in notes
        )
    if command == "/export":
        return True, json.dumps(brain.memory.export_session(), indent=2, ensure_ascii=False)
    if command == "/clear":
        brain.memory.clear()
        return True, f"Cleared messages in session '{brain.memory.session_id}'."
    if command == "/new":
        target = arg or f"session-{len(brain.memory.list_sessions()) + 1}"
        brain.memory.switch_session(target)
        return True, f"Switched to session '{brain.memory.session_id}'."
    if command == "/sessions":
        sessions = brain.memory.list_sessions()
        lines = [f"* {s}" if s == brain.memory.session_id else f"  {s}" for s in sessions]
        return True, "\n".join(lines) if lines else "(no sessions)"
    if command == "/config":
        return True, _format_config(config)
    return True, f"Unknown command '{command}'. Type /help for available commands."


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NEXUS AI Agent CLI & Server")
    parser.add_argument("--once", metavar="PROMPT", help="Run a single prompt and exit.")
    parser.add_argument("--session", default="default", help="Session ID (default: 'default').")
    parser.add_argument("--preset", default="default", help="Workflow preset (default, research, coder, tutor, notes, jarvis).")
    parser.add_argument("--voice", action="store_true", help="Speak responses using local TTS if available.")
    parser.add_argument("--briefing", action="store_true", help="Print a JARVIS system briefing on startup.")
    parser.add_argument("--no-stream", action="store_true", help="Disable live token streaming in CLI.")
    parser.add_argument("--no-persist", action="store_true", help="Disable SQLite persistence.")
    parser.add_argument("--trace", action="store_true", help="Print execution trace after responses.")
    parser.add_argument("--serve", action="store_true", help="Start HTTP API + Web UI server.")
    parser.add_argument("--host", help="Server bind host (default from NEXUS_HOST).")
    parser.add_argument("--port", type=int, help="Server bind port (default from NEXUS_PORT).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_config()

    if not config.api_key:
        print(
            "Error: OPENAI_API_KEY environment variable is not set.\n"
            "Copy .env.example to .env and add your API key before running NEXUS.",
            file=sys.stderr,
        )
        return 1

    try:
        chosen_preset = get_preset(args.preset)
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    llm_client = OpenAIClient(
        api_key=config.api_key,
        model=config.model,
        base_url=config.base_url,
        instructions=chosen_preset.system_prompt if args.preset != "default" else config.system_prompt,
        timeout_seconds=config.timeout_seconds,
    )
    brain = build_brain(
        config,
        llm_client=llm_client,
        session_id=args.session,
        persist=not args.no_persist,
        preset=args.preset,
    )

    try:
        if args.serve:
            from app.server import create_server

            server = create_server(brain, config, host=args.host, port=args.port)
            host, port = server.server_address[:2]
            print(f"NEXUS server running at http://{host}:{port} (model={config.model}, preset={chosen_preset.name})")
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("\nShutting down...")
            finally:
                server.server_close()
            return 0

        if args.once is not None:
            response = brain.handle_message(args.once)
            print(response)
            if args.voice:
                from app.voice import speak

                speak(response)
            if args.trace:
                print("\n--- TRACE ---")
                print(format_trace(brain.last_state))
            return 0

        print(
            f"NEXUS ready (model={config.model}, preset={chosen_preset.name}, session={brain.memory.session_id}). "
            "Type '/help' or 'exit'.\n"
        )
        if args.briefing or args.preset == "jarvis":
            from app.voice import build_briefing, speak

            greeting = build_briefing(brain)["greeting"]
            print(f"NEXUS: {greeting}\n")
            if args.voice:
                speak(greeting)

        while True:
            try:
                user_message = input("You: ")
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break
            stripped = user_message.strip()
            if not stripped:
                continue
            if stripped.lower() in {"exit", "quit"}:
                print("Goodbye!")
                break
            handled, output = handle_slash_command(stripped, brain, config)
            if handled:
                if output:
                    print(f"{output}\n")
                continue

            if not args.no_stream and brain._use_native_mode():
                print("NEXUS: ", end="", flush=True)
                streamed_any = False

                def _print_tok(chunk: str) -> None:
                    nonlocal streamed_any
                    streamed_any = True
                    print(chunk, end="", flush=True)

                response = brain.handle_message(stripped, on_token=_print_tok)
                if not streamed_any:
                    print(response, end="")
                print("\n")
            else:
                response = brain.handle_message(stripped)
                print(f"NEXUS: {response}\n")

            if args.voice:
                from app.voice import speak

                speak(response)

            if args.trace:
                print(f"{format_trace(brain.last_state)}\n")
    finally:
        brain.memory.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
