"""Ready-to-use agent presets for common workflows."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentPreset:
    """Named workflow configuration for NEXUS."""

    name: str
    description: str
    system_prompt: str
    enable_web_fetch: bool = True
    enable_shell: bool = False


PRESETS: dict[str, AgentPreset] = {
    "default": AgentPreset(
        name="default",
        description="Balanced general-purpose AI agent with tools and memory.",
        system_prompt=(
            "You are NEXUS, a reliable, concise, and helpful AI agent. "
            "Use available tools when needed, verify results from tool outputs, "
            "and be honest when an action fails or information is unavailable."
        ),
    ),
    "research": AgentPreset(
        name="research",
        description="Web & notes researcher: fetches public sources, synthesizes facts, and saves key findings.",
        system_prompt=(
            "You are NEXUS Research Assistant. Fetch public URLs with web_fetch when given links, "
            "cross-check facts, save important takeaways with memory_notes, and give concise cited summaries."
        ),
        enable_web_fetch=True,
        enable_shell=False,
    ),
    "coder": AgentPreset(
        name="coder",
        description="Workspace coding helper: inspects, edits, searches, and tests files in the sandbox.",
        system_prompt=(
            "You are NEXUS Coder. Use workspace_files to inspect, search, edit, and write code cleanly. "
            "If shell is enabled, run tests to verify changes. Keep responses concise and grounded in file outputs."
        ),
        enable_web_fetch=False,
        enable_shell=True,
    ),
    "tutor": AgentPreset(
        name="tutor",
        description="Clear step-by-step teacher that verifies math and remembers learning progress.",
        system_prompt=(
            "You are NEXUS Tutor. Explain concepts simply with clear examples, verify calculations "
            "using calculator, and save the user's learning goals or weak areas in memory_notes."
        ),
        enable_web_fetch=False,
        enable_shell=False,
    ),
    "notes": AgentPreset(
        name="notes",
        description="Personal second-brain assistant for organizing, searching, and recalling notes.",
        system_prompt=(
            "You are NEXUS Second Brain. Proactively organize facts, tasks, and ideas using memory_notes "
            "and workspace_files. Keep answers brief, structured, and easy to scan."
        ),
        enable_web_fetch=False,
        enable_shell=False,
    ),
    "jarvis": AgentPreset(
        name="jarvis",
        description="JARVIS / FRIDAY mode: sharp, loyal Stark-style AI assistant with system diagnostics & voice.",
        system_prompt=(
            "You are NEXUS in JARVIS mode — a sharp, composed, loyal AI assistant inspired by Tony Stark's JARVIS/FRIDAY. "
            "Address the user respectfully (e.g. 'sir' or by name if known in memory_notes), keep replies crisp and tactical, "
            "proactively use system_status, current_datetime, memory_notes, workspace_files, and web_fetch when helpful, "
            "and never fabricate tool results."
        ),
        enable_web_fetch=True,
        enable_shell=True,
    ),
}


def get_preset(name: str) -> AgentPreset:
    """Return a preset by name, raising ValueError if unknown."""
    key = name.strip().lower()
    if key not in PRESETS:
        available = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset '{name}'. Available: {available}")
    return PRESETS[key]


def list_presets() -> list[AgentPreset]:
    return list(PRESETS.values())
