"""Optional zero-dependency voice & proactive briefing helpers for JARVIS mode."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime
from typing import Any

from app.brain import Brain


def speak(text: str) -> bool:
    """Speak ``text`` using available local TTS (pyttsx3, macOS say, or espeak). Returns True if spoken."""
    clean = (text or "").strip()
    if not clean:
        return False

    try:
        import pyttsx3  # type: ignore[import-not-found]

        engine = pyttsx3.init()
        engine.say(clean)
        engine.runAndWait()
        return True
    except Exception:
        pass

    for cmd in ("say", "espeak"):
        if shutil.which(cmd):
            try:
                subprocess.run([cmd, clean], check=False, timeout=20)
                return True
            except Exception:
                pass
    return False


def build_briefing(brain: Brain) -> dict[str, Any]:
    """Generate a zero-LLM-token JARVIS startup briefing from local time, system_status, and notes."""
    hour = datetime.now().hour
    salutation = (
        "Good morning" if hour < 12 else ("Good afternoon" if hour < 18 else "Good evening")
    )

    sys_tool = brain.tools.get("system_status")
    status: dict[str, Any] = {}
    if sys_tool is not None:
        try:
            status = json.loads(sys_tool.execute())
        except Exception:
            status = {}

    notes = brain.memory.list_notes()
    disk = status.get("disk_gb") or {}
    summary = f"{salutation}, sir. Systems online"
    if status.get("os"):
        summary += f" ({status['os']}, {status.get('cpu_cores', '?')} cores"
        if disk.get("free") is not None:
            summary += f", {disk['free']} GB free"
        summary += ")"
    summary += f". {len(notes)} saved note(s) in memory."

    return {
        "greeting": summary,
        "system": status,
        "notes_count": len(notes),
        "tools_count": len(brain.tools.list_tools()),
    }
