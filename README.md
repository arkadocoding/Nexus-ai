# NEXUS

Production-grade modular Python AI agent with **zero extra runtime bloat** (`openai`, `python-dotenv`, `pytest`).

## Architecture

- **Dual-Mode Orchestrator ([`app/brain.py`](app/brain.py))**
  - **`native` mode**: Low-token OpenAI function-calling loop (`generate_with_tools`) with token usage accounting, retries, and duplicate-failure loop guard.
  - **`planner` mode**: Structured `PLAN → EXECUTE → OBSERVE → EVALUATE → RECOVER/REPLAN → RESPOND` loop for any `generate(prompt) -> str` LLM backend.
  - **`auto` mode** (default): Picks `native` when supported, else `planner`.
- **Multi-Provider LLM Adapter ([`app/llm.py`](app/llm.py))**: Supports OpenAI and any OpenAI-compatible endpoint via `OPENAI_BASE_URL` (OpenRouter, Groq, Ollama, LM Studio, etc.) with token accounting.
- **Tools ([`app/tools.py`](app/tools.py))**:
  - `calculator` — Safe AST math (`+`, `-`, `*`, `/`, `//`, `%`, `**`), no `eval()`.
  - `current_datetime` — UTC / IANA timezone-aware clock.
  - `memory_notes` — Persistent long-term notes CRUD + search.
  - `workspace_files` — Sandboxed `list`, `read`, `write`, `replace`, `search`, `delete` (blocks path traversal).
  - `web_fetch` — SSRF-guarded HTTP(S) GET with HTML→text extraction.
  - `shell` — Opt-in (`NEXUS_ALLOW_SHELL=true`) workspace-scoped subprocess runner.
- **Persistent Memory ([`app/memory.py`](app/memory.py))**: SQLite multi-session history, long-term notes, keyword search, export/delete, and token-budget context windowing.
- **HTTP API + Web UI ([`app/server.py`](app/server.py))**: Zero-dep `ThreadingHTTPServer` serving `/`, `/health`, `/api/chat`, `/api/tools`, `/api/sessions`, and `/api/notes`.
- **Offline Benchmarks ([`app/benchmark.py`](app/benchmark.py))**: Deterministic agent eval suite (`python -m app.benchmark`).

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env  # set OPENAI_API_KEY
```

- **Interactive CLI**: `python -m app.main` (`/help`, `/tools`, `/trace`, `/memory`, `/search`, `/notes`, `/export`, `/new`, `/sessions`, `/clear`, `/config`)
- **Single-shot**: `python -m app.main --once "What is 25 * 17?" --trace`
- **Web UI + API**: `python -m app.main --serve --port 8000`
- **Benchmarks**: `PYTHONPATH=. python -m app.benchmark`
- **Tests**: `PYTHONPATH=. python -m pytest -v`
