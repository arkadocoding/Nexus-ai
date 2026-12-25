"""Configuration loading for NEXUS."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_MODEL = "gpt-5.6-luna"
DEFAULT_DB_PATH = ".nexus/memory.db"
DEFAULT_WORKSPACE_DIR = "workspace"
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_STEPS = 10
DEFAULT_MAX_CONTEXT_MESSAGES = 20
DEFAULT_MAX_CONTEXT_TOKENS = 4000
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_AGENT_MODE = "auto"  # auto | native | planner
DEFAULT_SERVER_HOST = "127.0.0.1"
DEFAULT_SERVER_PORT = 8000
DEFAULT_SYSTEM_PROMPT = (
    "You are NEXUS, a reliable, concise, and helpful AI agent. "
    "Use available tools when needed, verify results from tool outputs, "
    "and be honest when an action fails or information is unavailable."
)


def _get_int_env(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _get_float_env(name: str, default: float, minimum: float = 1.0) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        return default


def _get_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class NexusConfig:
    """Runtime configuration for a NEXUS agent instance."""

    api_key: str | None = None
    model: str = DEFAULT_MODEL
    base_url: str | None = None
    agent_mode: str = DEFAULT_AGENT_MODE
    db_path: Path | None = None
    workspace_dir: Path | None = None
    allow_shell: bool = False
    allow_web_fetch: bool = True
    max_retries: int = DEFAULT_MAX_RETRIES
    max_steps: int = DEFAULT_MAX_STEPS
    max_context_messages: int = DEFAULT_MAX_CONTEXT_MESSAGES
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    server_host: str = DEFAULT_SERVER_HOST
    server_port: int = DEFAULT_SERVER_PORT
    system_prompt: str = DEFAULT_SYSTEM_PROMPT


def load_config(*, load_env_file: bool = True) -> NexusConfig:
    """Load configuration from environment variables (and optionally .env)."""
    if load_env_file:
        load_dotenv()

    raw_db_path = os.getenv("NEXUS_DB_PATH", DEFAULT_DB_PATH).strip()
    raw_workspace = os.getenv("NEXUS_WORKSPACE", DEFAULT_WORKSPACE_DIR).strip()
    raw_base_url = os.getenv("OPENAI_BASE_URL", "").strip() or os.getenv("NEXUS_BASE_URL", "").strip()
    raw_mode = os.getenv("NEXUS_AGENT_MODE", DEFAULT_AGENT_MODE).strip().lower()
    agent_mode = raw_mode if raw_mode in {"auto", "native", "planner"} else DEFAULT_AGENT_MODE

    return NexusConfig(
        api_key=os.getenv("OPENAI_API_KEY") or None,
        model=os.getenv("NEXUS_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
        base_url=raw_base_url or None,
        agent_mode=agent_mode,
        db_path=Path(raw_db_path) if raw_db_path else None,
        workspace_dir=Path(raw_workspace) if raw_workspace else None,
        allow_shell=_get_bool_env("NEXUS_ALLOW_SHELL", False),
        allow_web_fetch=_get_bool_env("NEXUS_ALLOW_WEB_FETCH", True),
        max_retries=_get_int_env("NEXUS_MAX_RETRIES", DEFAULT_MAX_RETRIES, minimum=0),
        max_steps=_get_int_env("NEXUS_MAX_STEPS", DEFAULT_MAX_STEPS, minimum=1),
        max_context_messages=_get_int_env(
            "NEXUS_MAX_CONTEXT_MESSAGES", DEFAULT_MAX_CONTEXT_MESSAGES, minimum=1
        ),
        max_context_tokens=_get_int_env(
            "NEXUS_MAX_CONTEXT_TOKENS", DEFAULT_MAX_CONTEXT_TOKENS, minimum=128
        ),
        timeout_seconds=_get_float_env(
            "NEXUS_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS, minimum=1.0
        ),
        server_host=os.getenv("NEXUS_HOST", DEFAULT_SERVER_HOST).strip() or DEFAULT_SERVER_HOST,
        server_port=_get_int_env("NEXUS_PORT", DEFAULT_SERVER_PORT, minimum=1),
        system_prompt=os.getenv("NEXUS_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT).strip()
        or DEFAULT_SYSTEM_PROMPT,
    )


_default_config = load_config()
API_KEY = _default_config.api_key
MODEL = _default_config.model
