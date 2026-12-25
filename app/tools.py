"""
Tool system for NEXUS.

Built-in tools:
- calculator: Safe AST-based arithmetic evaluation (no eval())
- current_datetime: UTC/IANA timezone-aware date and time
- memory_notes: Long-term note storage backed by Memory
- workspace_files: Sandboxed file list, read, write, replace, search, delete
- web_fetch: SSRF-guarded HTTP(S) GET with HTML-to-text extraction
- shell: Opt-in workspace-scoped subprocess runner (disabled by default)
"""

from __future__ import annotations

import ast
import ipaddress
import json
import operator
import re
import socket
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.memory import Memory

_MAX_EXPRESSION_LENGTH = 200
_MAX_EXPONENT = 1000
_MAX_POWER_BASE = 10_000_000
_MAX_FILE_BYTES = 100_000
_MAX_WEB_BYTES = 200_000
_MAX_WEB_CHARS = 8_000
_MAX_SHELL_OUTPUT = 12_000

_BINARY_OPERATORS: dict[type[ast.operator], Callable[[int | float, int | float], int | float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[int | float], int | float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class Tool:
    """Base class for every NEXUS tool."""

    name: str = ""
    description: str = ""
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": True,
    }

    def execute(self, **kwargs: Any) -> Any:
        raise NotImplementedError("Tool must implement execute().")

    def to_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    def validate_arguments(self, arguments: dict[str, Any]) -> str | None:
        if not isinstance(arguments, dict):
            return "Error: invalid tool arguments: arguments must be a dictionary."
        schema = self.parameters or {}
        required = schema.get("required", [])
        if isinstance(required, list):
            missing = [f for f in required if f not in arguments]
            if missing:
                return f"Error: invalid tool arguments: missing required field(s): {', '.join(missing)}."
        properties = schema.get("properties", {})
        if not schema.get("additionalProperties", True) and isinstance(properties, dict):
            unexpected = [k for k in arguments if k not in properties]
            if unexpected:
                return f"Error: invalid tool arguments: unexpected field(s): {', '.join(unexpected)}."
        return None


def _eval_ast_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric literals are supported.")
        return node.value
    if isinstance(node, ast.UnaryOp):
        fn = _UNARY_OPERATORS.get(type(node.op))
        if fn is None:
            raise ValueError("Unsupported unary operator.")
        return fn(_eval_ast_node(node.operand))
    if isinstance(node, ast.BinOp):
        fn = _BINARY_OPERATORS.get(type(node.op))
        if fn is None:
            raise ValueError("Unsupported binary operator.")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > _MAX_EXPONENT or abs(left) > _MAX_POWER_BASE):
            raise OverflowError("Exponentiation exceeds safe limits.")
        return fn(left, right)
    raise ValueError("Unsupported expression syntax.")


class CalculatorTool(Tool):
    """Safe AST-based arithmetic calculator tool."""

    name = "calculator"
    description = (
        "Performs mathematical calculations (+, -, *, /, //, %, **, parentheses)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Arithmetic expression, e.g. '(25 * 17) + 100'.",
            }
        },
        "required": ["expression"],
        "additionalProperties": False,
    }

    def execute(self, expression: str = "") -> str:
        if not expression or not expression.strip():
            return "Error: expression is required."
        if len(expression) > _MAX_EXPRESSION_LENGTH:
            return "Error: expression is too long."
        if not set(expression) <= set("0123456789+-*/%(). "):
            return "Error: expression contains unsupported characters."
        try:
            tree = ast.parse(expression, mode="eval")
            return str(_eval_ast_node(tree))
        except ZeroDivisionError:
            return "Error: division by zero."
        except OverflowError:
            return "Error: expression exceeds safe calculation limits."
        except (SyntaxError, ValueError, TypeError):
            return "Error: could not calculate the expression."


class DateTimeTool(Tool):
    """Returns current date and time in UTC or any IANA timezone."""

    name = "current_datetime"
    description = (
        "Returns current date, time, weekday, and ISO-8601 timestamp. "
        "Optional IANA timezone_name (default 'UTC')."
    )
    parameters = {
        "type": "object",
        "properties": {
            "timezone_name": {
                "type": "string",
                "description": "Optional IANA timezone name (e.g. 'UTC', 'Asia/Kolkata').",
            }
        },
        "required": [],
        "additionalProperties": False,
    }

    def execute(self, timezone_name: str = "UTC") -> str:
        tz_label = (timezone_name or "UTC").strip()
        if tz_label.upper() == "UTC":
            tz: timezone | ZoneInfo = timezone.utc
            tz_label = "UTC"
        else:
            try:
                tz = ZoneInfo(tz_label)
            except ZoneInfoNotFoundError:
                return f"Error: unknown timezone '{tz_label}'."
        now = datetime.now(tz)
        return json.dumps(
            {
                "timezone": tz_label,
                "iso": now.isoformat(),
                "date": now.strftime("%Y-%m-%d"),
                "time": now.strftime("%H:%M:%S"),
                "weekday": now.strftime("%A"),
            }
        )


class NotesTool(Tool):
    """Persistent long-term notes tool backed by NEXUS Memory."""

    name = "memory_notes"
    description = "Manage long-term notes/facts. Actions: save, get, search, list, delete."
    parameters = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["save", "get", "search", "list", "delete"]},
            "key": {"type": "string", "description": "Unique note key."},
            "content": {"type": "string", "description": "Note content (for save)."},
            "tags": {"type": "array", "items": {"type": "string"}},
            "query": {"type": "string", "description": "Search query (for search)."},
        },
        "required": ["action"],
        "additionalProperties": False,
    }

    def __init__(self, memory: Memory) -> None:
        self.memory = memory

    def execute(
        self,
        action: str = "",
        key: str = "",
        content: str = "",
        tags: list[str] | None = None,
        query: str = "",
    ) -> str:
        act = action.strip().lower()
        if act == "save":
            if not key.strip():
                return "Error: 'key' is required to save a note."
            if not content:
                return "Error: 'content' is required to save a note."
            return json.dumps({"status": "saved", "note": self.memory.save_note(key, content, tags)})
        if act == "get":
            if not key.strip():
                return "Error: 'key' is required to get a note."
            note = self.memory.get_note(key)
            return f"Error: note '{key}' not found." if note is None else json.dumps(note)
        if act == "search":
            matches = self.memory.search_notes(query)
            return json.dumps({"count": len(matches), "notes": matches})
        if act == "list":
            notes = self.memory.list_notes()
            return json.dumps({"count": len(notes), "notes": notes})
        if act == "delete":
            if not key.strip():
                return "Error: 'key' is required to delete a note."
            if not self.memory.delete_note(key):
                return f"Error: note '{key}' not found."
            return json.dumps({"status": "deleted", "key": key.strip()})
        return "Error: unsupported action. Use one of: save, get, search, list, delete."


class WorkspaceFileTool(Tool):
    """Sandboxed file tool restricted to a workspace directory."""

    name = "workspace_files"
    description = (
        "Manage UTF-8 text files inside the sandboxed workspace. "
        "Actions: list, read, write, replace, search, delete."
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "read", "write", "replace", "search", "delete"],
            },
            "path": {"type": "string", "description": "Relative path inside workspace (default '.')."},
            "content": {"type": "string", "description": "Content for write."},
            "old_text": {"type": "string", "description": "Target text for replace."},
            "new_text": {"type": "string", "description": "Replacement text for replace."},
            "query": {"type": "string", "description": "Substring or regex query for search."},
        },
        "required": ["action"],
        "additionalProperties": False,
    }

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir).resolve()

    def _resolve_safe_path(self, relative_path: str) -> Path | str:
        raw = (relative_path or ".").strip()
        candidate = (self.root_dir / raw).resolve()
        if not candidate.is_relative_to(self.root_dir):
            return "Error: access denied: path escapes workspace directory."
        return candidate

    def execute(
        self,
        action: str = "",
        path: str = ".",
        content: str = "",
        old_text: str = "",
        new_text: str = "",
        query: str = "",
    ) -> str:
        act = action.strip().lower()
        target = self._resolve_safe_path(path)
        if isinstance(target, str):
            return target

        if act == "list":
            self.root_dir.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                return f"Error: path '{path}' does not exist."
            if not target.is_dir():
                return f"Error: path '{path}' is not a directory."
            entries = sorted(
                (
                    {
                        "name": e.name,
                        "path": e.relative_to(self.root_dir).as_posix(),
                        "type": "dir" if e.is_dir() else "file",
                        "size": e.stat().st_size if e.is_file() else None,
                    }
                    for e in target.iterdir()
                ),
                key=lambda item: (item["type"] != "dir", item["name"]),
            )
            return json.dumps({"directory": path, "entries": entries})

        if act == "read":
            if not target.exists():
                return f"Error: file '{path}' not found."
            if not target.is_file():
                return f"Error: path '{path}' is not a file."
            if target.stat().st_size > _MAX_FILE_BYTES:
                return f"Error: file '{path}' exceeds {_MAX_FILE_BYTES} bytes limit."
            try:
                return target.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                return f"Error: file '{path}' is not valid UTF-8 text."

        if act == "write":
            if target == self.root_dir:
                return "Error: 'path' must refer to a file inside the workspace."
            encoded = content.encode("utf-8")
            if len(encoded) > _MAX_FILE_BYTES:
                return f"Error: content exceeds {_MAX_FILE_BYTES} bytes limit."
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return json.dumps(
                {"status": "written", "path": target.relative_to(self.root_dir).as_posix(), "bytes": len(encoded)}
            )

        if act == "replace":
            if not target.is_file():
                return f"Error: file '{path}' not found."
            if not old_text:
                return "Error: 'old_text' is required for replace."
            try:
                text = target.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                return f"Error: file '{path}' is not valid UTF-8 text."
            if old_text not in text:
                return f"Error: 'old_text' not found in '{path}'."
            updated = text.replace(old_text, new_text, 1)
            target.write_text(updated, encoding="utf-8")
            return json.dumps(
                {"status": "replaced", "path": target.relative_to(self.root_dir).as_posix()}
            )

        if act == "search":
            if not query:
                return "Error: 'query' is required for search."
            if not target.exists():
                return f"Error: path '{path}' does not exist."
            try:
                pattern = re.compile(query, re.IGNORECASE)
            except re.error as err:
                return f"Error: invalid regex query: {err}"
            files = [target] if target.is_file() else [p for p in target.rglob("*") if p.is_file()]
            hits: list[dict[str, Any]] = []
            for file_path in sorted(files):
                if file_path.stat().st_size > _MAX_FILE_BYTES:
                    continue
                try:
                    for lineno, line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), 1):
                        if pattern.search(line):
                            hits.append(
                                {
                                    "path": file_path.relative_to(self.root_dir).as_posix(),
                                    "line": lineno,
                                    "text": line[:200],
                                }
                            )
                            if len(hits) >= 50:
                                return json.dumps({"count": len(hits), "matches": hits, "truncated": True})
                except UnicodeDecodeError:
                    continue
            return json.dumps({"count": len(hits), "matches": hits, "truncated": False})

        if act == "delete":
            if target == self.root_dir:
                return "Error: access denied: cannot delete workspace root."
            if not target.exists():
                return f"Error: file '{path}' not found."
            if not target.is_file():
                return f"Error: path '{path}' is not a file."
            rel = target.relative_to(self.root_dir).as_posix()
            target.unlink()
            return json.dumps({"status": "deleted", "path": rel})

        return "Error: unsupported action. Use one of: list, read, write, replace, search, delete."


class _HTMLTextExtractor(HTMLParser):
    """Minimal HTML-to-readable-text extractor using stdlib."""

    _SKIP = frozenset({"script", "style", "noscript", "svg"})

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in self._SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._SKIP and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag.lower() in {"p", "br", "div", "li", "h1", "h2", "h3", "tr"}:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        lines = [re.sub(r"\s+", " ", line).strip() for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def _is_public_url(url: str) -> tuple[bool, str]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False, "Error: access denied: only http:// and https:// URLs are allowed."
    host = parsed.hostname
    if not host:
        return False, "Error: invalid URL: missing hostname."
    if host.lower() in {"localhost"}:
        return False, "Error: access denied: localhost URLs are blocked."
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as err:
        return False, f"Error: could not resolve host '{host}': {err}"
    for info in infos:
        ip_str = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            return False, f"Error: access denied: private/internal host '{host}' is blocked."
    return True, ""


class WebFetchTool(Tool):
    """SSRF-guarded HTTP(S) GET tool that extracts readable text from web pages."""

    name = "web_fetch"
    description = "Fetch a public http(s) URL and return readable text content (max 8,000 chars)."
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "Public http:// or https:// URL to fetch."},
        },
        "required": ["url"],
        "additionalProperties": False,
    }

    def __init__(self, *, timeout_seconds: float = 10.0) -> None:
        self.timeout_seconds = timeout_seconds

    def execute(self, url: str = "") -> str:
        target = (url or "").strip()
        if not target:
            return "Error: 'url' is required."
        allowed, reason = _is_public_url(target)
        if not allowed:
            return reason

        req = urllib.request.Request(
            target,
            headers={"User-Agent": "NEXUS-Agent/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                content_type = resp.headers.get("Content-Type", "")
                body_bytes = resp.read(_MAX_WEB_BYTES)
                charset = resp.headers.get_content_charset() or "utf-8"
        except urllib.error.HTTPError as err:
            return f"Error: HTTP {err.code} fetching '{target}'."
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            return f"Error: failed to fetch '{target}': {err}"

        raw_text = body_bytes.decode(charset, errors="replace")
        if "html" in content_type.lower():
            parser = _HTMLTextExtractor()
            parser.feed(raw_text)
            text = parser.get_text()
        else:
            text = raw_text

        truncated = len(text) > _MAX_WEB_CHARS
        return json.dumps(
            {
                "url": target,
                "content_type": content_type,
                "truncated": truncated,
                "content": text[:_MAX_WEB_CHARS],
            },
            ensure_ascii=False,
        )


class ShellTool(Tool):
    """Opt-in subprocess runner scoped to the workspace directory."""

    name = "shell"
    description = (
        "Run a shell command inside the workspace directory (opt-in, timeout-guarded)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command to execute."},
            "timeout_seconds": {"type": "integer", "description": "Optional timeout (max 60s)."},
        },
        "required": ["command"],
        "additionalProperties": False,
    }

    def __init__(self, root_dir: str | Path, *, default_timeout: int = 20) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.default_timeout = default_timeout

    def execute(self, command: str = "", timeout_seconds: int | None = None) -> str:
        cmd = (command or "").strip()
        if not cmd:
            return "Error: 'command' is required."
        timeout = min(60, max(1, int(timeout_seconds or self.default_timeout)))
        self.root_dir.mkdir(parents=True, exist_ok=True)
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=self.root_dir,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return f"Error: command timed out after {timeout}s."
        except OSError as err:
            return f"Error: failed to run command: {err}"

        stdout = proc.stdout[:_MAX_SHELL_OUTPUT]
        stderr = proc.stderr[:_MAX_SHELL_OUTPUT]
        payload = {
            "exit_code": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
        }
        if proc.returncode != 0:
            return f"Error: command exited with code {proc.returncode}: {json.dumps(payload)}"
        return json.dumps(payload)


class SystemStatusTool(Tool):
    """Returns live host OS, CPU, memory, and disk diagnostics using Python stdlib."""

    name = "system_status"
    description = "Returns live system diagnostics: OS, CPU cores, memory usage, disk usage, and uptime."
    parameters = {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    }

    def execute(self) -> str:
        import os
        import platform
        import shutil

        disk = shutil.disk_usage(".")
        mem_info: dict[str, int] = {}
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2 and parts[0].rstrip(":") in {"MemTotal", "MemAvailable"}:
                        mem_info[parts[0].rstrip(":")] = int(parts[1]) // 1024  # MB
        except OSError:
            pass

        load_avg = None
        if hasattr(os, "getloadavg"):
            try:
                load_avg = [round(x, 2) for x in os.getloadavg()]
            except OSError:
                load_avg = None

        return json.dumps(
            {
                "os": platform.system(),
                "release": platform.release(),
                "machine": platform.machine(),
                "python": platform.python_version(),
                "cpu_cores": os.cpu_count(),
                "load_avg": load_avg,
                "memory_mb": mem_info or None,
                "disk_gb": {
                    "total": round(disk.total / (1024**3), 2),
                    "used": round(disk.used / (1024**3), 2),
                    "free": round(disk.free / (1024**3), 2),
                },
            }
        )


class ToolRegistry:
    """Registry containing NEXUS tools."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not tool.name:
            raise ValueError("Tool must have a name.")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> bool:
        return self._tools.pop(name, None) is not None

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def to_schemas(self) -> list[dict[str, Any]]:
        return [tool.to_schema() for tool in self._tools.values()]

    def format_for_prompt(self) -> str:
        if not self._tools:
            return "(no tools registered)"
        return "\n".join(
            f"- {t.name}: {t.description}\n  parameters: {json.dumps(t.parameters, ensure_ascii=False)}"
            for t in self._tools.values()
        )


def create_default_registry(
    *,
    memory: Memory | None = None,
    workspace_dir: str | Path | None = None,
    allow_web_fetch: bool = False,
    allow_shell: bool = False,
) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(DateTimeTool())
    registry.register(SystemStatusTool())
    if memory is not None:
        registry.register(NotesTool(memory))
    if workspace_dir is not None:
        registry.register(WorkspaceFileTool(workspace_dir))
    if allow_web_fetch:
        registry.register(WebFetchTool())
    if allow_shell and workspace_dir is not None:
        registry.register(ShellTool(workspace_dir))
    return registry
