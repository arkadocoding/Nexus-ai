# NEXUS

Lightweight, free, open-source Python AI agent with **native tool calling**, **bounded recovery**, **streaming**, **persistent SQLite memory**, **presets**, **CLI**, and **Web UI**.

## 30-Second Quick Start

```bash
git clone https://github.com/arkadocoding/Nexus-ai.git
cd Nexus-ai
pip install -e .
cp .env.example .env   # set OPENAI_API_KEY (or use free Ollama below)
nexus
```

### Run 100% Free with Local Ollama (no API cost)
```bash
export OPENAI_API_KEY=ollama
export OPENAI_BASE_URL=http://localhost:11434/v1
export NEXUS_MODEL=llama3.1
nexus
```
Also works with **Groq**, **OpenRouter**, **LM Studio**, or any OpenAI-compatible endpoint via `OPENAI_BASE_URL`.

### One-Line Docker
```bash
docker build -t nexus-ai . && docker run -p 8000:8000 -e OPENAI_API_KEY=your_key nexus-ai
```

## Presets & Usage

| Command | Purpose |
| --- | --- |
| `nexus` | Interactive streaming CLI (`/help`, `/preset`, `/tools`, `/trace`, `/memory`, `/search`, `/notes`, `/export`) |
| `nexus --preset research` | Web & notes researcher (`web_fetch` + `memory_notes`) |
| `nexus --preset coder` | Workspace coding helper (`workspace_files` + `shell`) |
| `nexus --preset tutor` | Step-by-step teacher (`calculator` + `memory_notes`) |
| `nexus --preset notes` | Personal second-brain organizer |
| `nexus --once "25 * 17" --trace` | Single-shot execution with trace |
| `nexus --serve --port 8000` | Start streaming Web UI + REST API (`/`, `/api/chat`, `/api/chat/stream`, `/health`) |
| `python -m app.benchmark` | Run offline agent evaluation suite |
| `PYTHONPATH=. python -m pytest -v` | Run test suite |

## Architecture

- **Dual-Mode Brain ([`app/brain.py`](app/brain.py))**: `auto` mode uses native function calling + token streaming (`generate_with_tools` / `stream_with_tools`) and falls back to `PLAN → EXECUTE → EVALUATE → RECOVER/REPLAN → RESPOND` for any `generate(prompt) -> str` LLM.
- **Built-in Tools ([`app/tools.py`](app/tools.py))**: Safe AST `calculator` (no `eval()`), `current_datetime`, `memory_notes`, sandboxed `workspace_files` (`list`, `read`, `write`, `replace`, `search`, `delete`), SSRF-guarded `web_fetch`, and opt-in `shell`.
- **Persistent Memory ([`app/memory.py`](app/memory.py))**: Multi-session SQLite history, long-term notes, keyword search, export/delete, and token-budget windowing.

## License

MIT — Created by **Dinesh Mishr aka Arka** ([@arkadocoding](https://github.com/arkadocoding)).
