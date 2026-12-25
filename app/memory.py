"""
Memory module for NEXUS.

Supports:
- Fast in-memory conversation storage (default, zero disk I/O)
- Persistent SQLite storage for multi-session conversations and long-term notes
- Token-budget-aware context windowing
- Keyword search over both long-term notes and past messages
- Session export and deletion
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimate (~4 chars/token) with zero tokenizer dependency."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class Memory:
    """
    Stores short-term conversation context and long-term notes for NEXUS.

    When ``db_path`` is omitted, data lives only in Python memory.
    When ``db_path`` is provided (a filesystem path or ``":memory:"``),
    conversations, sessions, and notes persist in SQLite.
    """

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        session_id: str = "default",
        max_messages: int | None = None,
        max_context_tokens: int | None = None,
    ) -> None:
        self.db_path: str | None = str(db_path) if db_path is not None else None
        self.session_id = session_id.strip() or "default"
        self.max_messages = max_messages
        self.max_context_tokens = max_context_tokens

        self.messages: list[dict[str, str]] = []
        self._sessions: dict[str, list[dict[str, str]]] = {
            self.session_id: self.messages
        }
        self._notes: dict[str, dict[str, Any]] = {}

        self._conn: sqlite3.Connection | None = None
        if self.db_path is not None:
            self._init_sqlite(self.db_path)

    def _init_sqlite(self, db_path: str) -> None:
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_session_id
                ON messages(session_id, id)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS notes (
                    key TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    tags TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._ensure_session(self.session_id)

    def _ensure_session(self, session_id: str) -> None:
        if self._conn is None:
            return
        self._conn.execute(
            "INSERT OR IGNORE INTO sessions (session_id, created_at) VALUES (?, ?)",
            (session_id, _utc_now_iso()),
        )

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> Memory:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    # =====================================================
    # CONVERSATION MESSAGES
    # =====================================================

    def add(self, role: str, content: str) -> None:
        if self._conn is not None:
            with self._conn:
                self._ensure_session(self.session_id)
                self._conn.execute(
                    "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                    (self.session_id, role, content, _utc_now_iso()),
                )
            return
        self.messages.append({"role": role, "content": content})

    def get_messages(self, limit: int | None = None) -> list[dict[str, str]]:
        if self._conn is not None:
            if limit is not None:
                if limit <= 0:
                    return []
                rows = self._conn.execute(
                    """
                    SELECT role, content FROM (
                        SELECT id, role, content FROM messages
                        WHERE session_id = ? ORDER BY id DESC LIMIT ?
                    ) ORDER BY id ASC
                    """,
                    (self.session_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id ASC",
                    (self.session_id,),
                ).fetchall()
            return [{"role": str(r["role"]), "content": str(r["content"])} for r in rows]

        if limit is not None:
            return [] if limit <= 0 else [dict(m) for m in self.messages[-limit:]]
        return [dict(m) for m in self.messages]

    def get_recent_messages(
        self,
        limit: int | None = None,
        *,
        max_tokens: int | None = None,
    ) -> list[dict[str, str]]:
        """Return recent messages bounded by count and optional token budget."""
        effective_limit = limit if limit is not None else self.max_messages
        messages = self.get_messages(limit=effective_limit)
        budget = max_tokens if max_tokens is not None else self.max_context_tokens
        if budget is None or budget <= 0:
            return messages

        kept: list[dict[str, str]] = []
        used = 0
        for msg in reversed(messages):
            cost = estimate_tokens(msg["content"]) + 4
            if kept and used + cost > budget:
                break
            kept.append(msg)
            used += cost
        kept.reverse()
        return kept

    def format_context(
        self,
        limit: int | None = None,
        *,
        max_tokens: int | None = None,
        include_assistant_prompt: bool = True,
    ) -> str:
        messages = self.get_recent_messages(limit=limit, max_tokens=max_tokens)
        if not messages:
            return ""

        lines: list[str] = []
        for message in messages:
            role, content = message["role"], message["content"]
            if role == "user":
                lines.append(f"User: {content}")
            elif role == "assistant":
                lines.append(f"NEXUS: {content}")
            else:
                lines.append(f"{role.capitalize()}: {content}")
        if include_assistant_prompt:
            lines.append("NEXUS:")
        return "\n".join(lines)

    def search_messages(
        self,
        query: str,
        *,
        limit: int = 10,
        all_sessions: bool = False,
    ) -> list[dict[str, str]]:
        """Case-insensitive keyword search across conversation history."""
        terms = [t for t in query.lower().split() if t]
        if not terms:
            return []

        if self._conn is not None:
            if all_sessions:
                rows = self._conn.execute(
                    "SELECT session_id, role, content, created_at FROM messages ORDER BY id DESC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT session_id, role, content, created_at FROM messages WHERE session_id = ? ORDER BY id DESC",
                    (self.session_id,),
                ).fetchall()
            pool = [
                {
                    "session_id": str(r["session_id"]),
                    "role": str(r["role"]),
                    "content": str(r["content"]),
                }
                for r in rows
            ]
        else:
            items = self._sessions.items() if all_sessions else [(self.session_id, self.messages)]
            pool = [
                {"session_id": sid, "role": m["role"], "content": m["content"]}
                for sid, msgs in items
                for m in reversed(msgs)
            ]

        matches: list[dict[str, str]] = []
        for entry in pool:
            lowered = entry["content"].lower()
            if all(term in lowered for term in terms):
                matches.append(entry)
                if len(matches) >= limit:
                    break
        return matches

    def clear(self) -> None:
        if self._conn is not None:
            with self._conn:
                self._conn.execute("DELETE FROM messages WHERE session_id = ?", (self.session_id,))
            return
        self.messages.clear()

    # =====================================================
    # SESSIONS
    # =====================================================

    def list_sessions(self) -> list[str]:
        if self._conn is not None:
            rows = self._conn.execute(
                "SELECT session_id FROM sessions ORDER BY created_at ASC, session_id ASC"
            ).fetchall()
            return [str(r["session_id"]) for r in rows]
        return list(self._sessions.keys())

    def switch_session(self, session_id: str) -> None:
        target = session_id.strip()
        if not target:
            raise ValueError("Session ID must not be empty.")
        self.session_id = target
        if self._conn is not None:
            with self._conn:
                self._ensure_session(target)
            return
        if target not in self._sessions:
            self._sessions[target] = []
        self.messages = self._sessions[target]

    def delete_session(self, session_id: str) -> bool:
        target = session_id.strip()
        if not target:
            return False
        if self._conn is not None:
            with self._conn:
                self._conn.execute("DELETE FROM messages WHERE session_id = ?", (target,))
                cur = self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (target,))
                existed = cur.rowcount > 0
            if target == self.session_id:
                self.switch_session("default")
            return existed
        existed = self._sessions.pop(target, None) is not None
        if target == self.session_id:
            self.switch_session("default")
        return existed

    def export_session(self, session_id: str | None = None) -> dict[str, Any]:
        target = (session_id or self.session_id).strip()
        previous = self.session_id
        if target != previous:
            self.switch_session(target)
        try:
            messages = self.get_messages()
        finally:
            if target != previous:
                self.switch_session(previous)
        return {
            "session_id": target,
            "message_count": len(messages),
            "messages": messages,
            "exported_at": _utc_now_iso(),
        }

    # =====================================================
    # LONG-TERM NOTES / FACTS
    # =====================================================

    def save_note(
        self,
        key: str,
        content: str,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        normalized_key = key.strip()
        if not normalized_key:
            raise ValueError("Note key must not be empty.")
        normalized_tags = [t.strip() for t in (tags or []) if isinstance(t, str) and t.strip()]
        updated_at = _utc_now_iso()
        note = {
            "key": normalized_key,
            "content": content,
            "tags": normalized_tags,
            "updated_at": updated_at,
        }
        if self._conn is not None:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO notes (key, content, tags, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        content = excluded.content,
                        tags = excluded.tags,
                        updated_at = excluded.updated_at
                    """,
                    (normalized_key, content, json.dumps(normalized_tags), updated_at),
                )
            return note
        self._notes[normalized_key] = note
        return dict(note)

    def get_note(self, key: str) -> dict[str, Any] | None:
        normalized_key = key.strip()
        if self._conn is not None:
            row = self._conn.execute(
                "SELECT key, content, tags, updated_at FROM notes WHERE key = ?",
                (normalized_key,),
            ).fetchone()
            return None if row is None else self._row_to_note(row)
        note = self._notes.get(normalized_key)
        return dict(note) if note is not None else None

    def list_notes(self) -> list[dict[str, Any]]:
        if self._conn is not None:
            rows = self._conn.execute(
                "SELECT key, content, tags, updated_at FROM notes ORDER BY updated_at DESC, key ASC"
            ).fetchall()
            return [self._row_to_note(r) for r in rows]
        return [
            dict(n)
            for n in sorted(
                self._notes.values(),
                key=lambda item: (item["updated_at"], item["key"]),
                reverse=True,
            )
        ]

    def search_notes(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        terms = [t for t in query.lower().split() if t]
        if not terms:
            return self.list_notes()[:limit]
        scored: list[tuple[int, dict[str, Any]]] = []
        for note in self.list_notes():
            hk, hc, ht = (
                note["key"].lower(),
                note["content"].lower(),
                " ".join(note["tags"]).lower(),
            )
            score = sum(
                (3 if t in hk else 0) + (2 if t in ht else 0) + (1 if t in hc else 0)
                for t in terms
            )
            if score > 0:
                scored.append((score, note))
        scored.sort(key=lambda p: (p[0], p[1]["updated_at"]), reverse=True)
        return [n for _, n in scored[:limit]]

    def delete_note(self, key: str) -> bool:
        normalized_key = key.strip()
        if self._conn is not None:
            with self._conn:
                cur = self._conn.execute("DELETE FROM notes WHERE key = ?", (normalized_key,))
                return cur.rowcount > 0
        return self._notes.pop(normalized_key, None) is not None

    def clear_notes(self) -> None:
        if self._conn is not None:
            with self._conn:
                self._conn.execute("DELETE FROM notes")
            return
        self._notes.clear()

    @staticmethod
    def _row_to_note(row: sqlite3.Row) -> dict[str, Any]:
        try:
            tags = json.loads(row["tags"])
            if not isinstance(tags, list):
                tags = []
        except (json.JSONDecodeError, TypeError):
            tags = []
        return {
            "key": str(row["key"]),
            "content": str(row["content"]),
            "tags": [str(t) for t in tags],
            "updated_at": str(row["updated_at"]),
        }
