"""Tests for Memory persistence, sessions, context windowing, and long-term notes."""

from app.memory import Memory


def test_memory_sqlite_persists_messages_and_notes_across_instances(tmp_path) -> None:
    db_file = tmp_path / "nexus.db"

    with Memory(db_path=db_file, session_id="alpha") as mem1:
        mem1.add("user", "Remember my project is NEXUS.")
        mem1.add("assistant", "Got it!")
        mem1.save_note("project", "NEXUS AI Agent", tags=["work", "ai"])

    with Memory(db_path=db_file, session_id="alpha") as mem2:
        messages = mem2.get_messages()
        assert len(messages) == 2
        assert messages[0]["content"] == "Remember my project is NEXUS."

        note = mem2.get_note("project")
        assert note is not None
        assert note["content"] == "NEXUS AI Agent"
        assert note["tags"] == ["work", "ai"]


def test_memory_sessions_are_isolated() -> None:
    memory = Memory(db_path=":memory:", session_id="one")
    memory.add("user", "Message in one")

    memory.switch_session("two")
    memory.add("user", "Message in two")

    assert memory.list_sessions() == ["one", "two"]
    assert len(memory.get_messages()) == 1
    assert memory.get_messages()[0]["content"] == "Message in two"

    memory.switch_session("one")
    assert memory.get_messages()[0]["content"] == "Message in one"
    memory.close()


def test_memory_context_window_trims_recent_messages() -> None:
    memory = Memory(max_messages=2)
    memory.add("user", "first")
    memory.add("assistant", "second")
    memory.add("user", "third")

    assert len(memory.get_messages()) == 3
    recent = memory.get_recent_messages()
    assert [m["content"] for m in recent] == ["second", "third"]

    formatted = memory.format_context()
    assert "first" not in formatted
    assert "second" in formatted
    assert "third" in formatted


def test_memory_note_search_and_delete() -> None:
    memory = Memory()
    memory.save_note("city", "Lives in Bengaluru", tags=["profile"])
    memory.save_note("editor", "Uses VS Code", tags=["tools"])

    matches = memory.search_notes("bengaluru")
    assert len(matches) == 1
    assert matches[0]["key"] == "city"

    assert memory.delete_note("editor") is True
    assert memory.delete_note("editor") is False
    assert len(memory.list_notes()) == 1
