"""
Lightweight zero-dependency HTTP API server + Web UI for NEXUS.

Endpoints:
- GET  /                    Embedded dark-mode chat UI
- GET  /health              Health check + active model/mode
- GET  /api/tools           Registered tools and schemas
- GET  /api/sessions        List sessions
- GET  /api/sessions/<id>   Export messages for a session
- DELETE /api/sessions/<id> Delete a session
- GET  /api/notes           List saved long-term notes
- POST /api/notes           Save/update a note {key, content, tags?}
- DELETE /api/notes/<key>   Delete a note
- POST /api/chat            Run a message {message, session_id?}
"""

from __future__ import annotations

import json
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from app.brain import Brain
from app.config import NexusConfig

_WEB_UI_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NEXUS Agent</title>
<style>
  :root {
    --bg: #0b0e14; --panel: #121722; --border: #232c3d;
    --text: #e6edf3; --muted: #8b949e; --accent: #58a6ff;
    --ok: #3fb950; --err: #f85149; --user: #1c283d; --bot: #141b27;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: var(--bg); color: var(--text); height: 100vh; display: grid; grid-template-columns: 260px 1fr; }
  aside { background: var(--panel); border-right: 1px solid var(--border); padding: 16px; display: flex; flex-direction: column; gap: 14px; overflow-y: auto; }
  h1 { margin: 0; font-size: 16px; letter-spacing: .08em; color: var(--accent); }
  .meta { font-size: 12px; color: var(--muted); }
  .section-title { font-size: 11px; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); margin: 6px 0 4px; }
  .pill { background: #192233; border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; font-size: 12px; margin-bottom: 5px; cursor: pointer; }
  .pill.active { border-color: var(--accent); color: var(--accent); }
  button { background: var(--accent); color: #08101c; border: 0; border-radius: 6px; padding: 8px 12px; font-weight: 600; cursor: pointer; }
  button.ghost { background: transparent; color: var(--text); border: 1px solid var(--border); padding: 4px 8px; font-size: 12px; }
  main { display: grid; grid-template-rows: 1fr auto; height: 100vh; overflow: hidden; }
  #chat { overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 12px; }
  .msg { max-width: 760px; padding: 10px 14px; border-radius: 10px; border: 1px solid var(--border); white-space: pre-wrap; }
  .msg.user { align-self: flex-end; background: var(--user); }
  .msg.assistant { align-self: flex-start; background: var(--bot); }
  .trace { font-size: 11px; color: var(--muted); margin-top: 6px; border-top: 1px solid var(--border); padding-top: 6px; }
  .trace summary { cursor: pointer; color: var(--accent); }
  form { display: flex; gap: 8px; padding: 12px 16px; border-top: 1px solid var(--border); background: var(--panel); }
  input { flex: 1; background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 10px 12px; outline: none; }
  input:focus { border-color: var(--accent); }
</style>
</head>
<body>
<aside>
  <div>
    <h1>NEXUS</h1>
    <div class="meta" id="health">Connecting...</div>
  </div>
  <div>
    <div class="section-title">Sessions <button class="ghost" id="newSession" style="float:right">+ New</button></div>
    <div id="sessions"></div>
  </div>
  <div>
    <div class="section-title">Tools</div>
    <div id="tools"></div>
  </div>
  <div>
    <div class="section-title">Notes</div>
    <div id="notes"></div>
  </div>
</aside>
<main>
  <div id="chat"></div>
  <form id="form">
    <button type="button" class="ghost" id="mic" title="Voice input">&#127908;</button>
    <button type="button" class="ghost" id="tts" title="Toggle voice replies">&#128264; Off</button>
    <input id="prompt" placeholder="Ask NEXUS / JARVIS anything..." autocomplete="off" />
    <button type="submit" id="send">Send</button>
  </form>
</main>
<script>
let currentSession = "default";
let voiceOut = false;
const chatEl = document.getElementById("chat");

document.getElementById("tts").onclick = () => {
  voiceOut = !voiceOut;
  document.getElementById("tts").textContent = voiceOut ? "Voice: On" : "Voice: Off";
};

const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
if (SpeechRec) {
  const rec = new SpeechRec();
  rec.lang = "en-US";
  rec.onresult = (e) => {
    document.getElementById("prompt").value = e.results[0][0].transcript;
    document.getElementById("form").requestSubmit();
  };
  document.getElementById("mic").onclick = () => rec.start();
} else {
  document.getElementById("mic").style.display = "none";
}

function speakText(text) {
  if (!voiceOut || !window.speechSynthesis || !text) return;
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
}

async function j(url, opts) {
  const r = await fetch(url, opts);
  return r.json();
}

function addMsg(role, text, meta) {
  const div = document.createElement("div");
  div.className = "msg " + role;
  div.textContent = text;
  if (meta && meta.trace && meta.trace.length) {
    const det = document.createElement("details");
    det.className = "trace";
    const sum = document.createElement("summary");
    sum.textContent = `${meta.mode} | retries=${meta.retry_count} | tokens=${meta.usage?.total_tokens ?? 0} | ${meta.evaluation || ""}`;
    const pre = document.createElement("pre");
    pre.style.margin = "6px 0 0";
    pre.style.overflowX = "auto";
    pre.textContent = JSON.stringify(meta.trace, null, 2);
    det.append(sum, pre);
    div.appendChild(det);
  }
  chatEl.appendChild(div);
  chatEl.scrollTop = chatEl.scrollHeight;
}

async function loadSidebar() {
  const [health, tools, sessions, notes] = await Promise.all([
    j("/health"), j("/api/tools"), j("/api/sessions"), j("/api/notes")
  ]);
  document.getElementById("health").textContent = `${health.model} (${health.mode})`;
  document.getElementById("tools").innerHTML = tools.tools.map(t => `<div class="pill" title="${t.description}">${t.name}</div>`).join("");
  document.getElementById("sessions").innerHTML = sessions.sessions.map(s =>
    `<div class="pill ${s === currentSession ? 'active' : ''}" onclick="switchSession('${s}')">${s}</div>`
  ).join("");
  document.getElementById("notes").innerHTML = notes.notes.length
    ? notes.notes.map(n => `<div class="pill"><b>${n.key}</b>: ${n.content}</div>`).join("")
    : `<div class="meta">No saved notes</div>`;
}

async function switchSession(id) {
  currentSession = id;
  chatEl.innerHTML = "";
  const data = await j("/api/sessions/" + encodeURIComponent(id));
  (data.messages || []).forEach(m => addMsg(m.role, m.content));
  loadSidebar();
}

document.getElementById("newSession").onclick = () => {
  const id = prompt("Session name:");
  if (id && id.trim()) switchSession(id.trim());
};

document.getElementById("form").onsubmit = async (e) => {
  e.preventDefault();
  const input = document.getElementById("prompt");
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  addMsg("user", text);
  const botDiv = document.createElement("div");
  botDiv.className = "msg assistant";
  botDiv.textContent = "";
  chatEl.appendChild(botDiv);
  document.getElementById("send").disabled = true;
  try {
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({message: text, session_id: currentSession})
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      const frames = buf.split("\n\n");
      buf = frames.pop() || "";
      for (const frame of frames) {
        const lines = frame.split("\n");
        const ev = (lines.find(l => l.startsWith("event:")) || "").slice(6).trim();
        const dataLine = (lines.find(l => l.startsWith("data:")) || "").slice(5).trim();
        if (!dataLine) continue;
        const payload = JSON.parse(dataLine);
        if (ev === "token") {
          botDiv.textContent += payload.token || "";
          chatEl.scrollTop = chatEl.scrollHeight;
        } else if (ev === "done") {
          botDiv.remove();
          addMsg("assistant", payload.response || "(empty)", payload);
          speakText(payload.response || "");
        }
      }
    }
    loadSidebar();
  } catch (err) {
    botDiv.textContent = "Error: " + err;
  } finally {
    document.getElementById("send").disabled = false;
    input.focus();
  }
};

switchSession("default");
</script>
</body>
</html>
"""


def create_server(
    brain: Brain,
    config: NexusConfig,
    *,
    host: str | None = None,
    port: int | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer exposing NEXUS over HTTP."""
    lock = threading.Lock()

    class NexusHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any] | None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None
            if length <= 0 or length > 1_000_000:
                return None
            try:
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                return data if isinstance(data, dict) else None
            except (json.JSONDecodeError, UnicodeDecodeError):
                return None

        def do_GET(self) -> None:  # noqa: N802
            path = urllib.parse.urlparse(self.path).path

            if path == "/" or path == "/index.html":
                body = _WEB_UI_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/health":
                self._send_json(
                    {
                        "status": "ok",
                        "model": config.model,
                        "mode": "native" if brain._use_native_mode() else "planner",
                        "tools": len(brain.tools.list_tools()),
                    }
                )
                return

            if path == "/api/tools":
                self._send_json({"tools": brain.tools.to_schemas()})
                return

            if path == "/api/sessions":
                with lock:
                    sessions = brain.memory.list_sessions()
                self._send_json({"sessions": sessions, "active": brain.memory.session_id})
                return

            if path.startswith("/api/sessions/"):
                session_id = urllib.parse.unquote(path.removeprefix("/api/sessions/"))
                with lock:
                    exported = brain.memory.export_session(session_id)
                self._send_json(exported)
                return

            if path == "/api/notes":
                with lock:
                    notes = brain.memory.list_notes()
                self._send_json({"notes": notes})
                return

            if path == "/api/briefing":
                from app.voice import build_briefing

                with lock:
                    briefing = build_briefing(brain)
                self._send_json(briefing)
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            path = urllib.parse.urlparse(self.path).path
            payload = self._read_json()
            if payload is None:
                self._send_json({"error": "Invalid JSON body"}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/chat/stream":
                message = payload.get("message")
                if not isinstance(message, str) or not message.strip():
                    self._send_json(
                        {"error": "'message' must be a non-empty string"},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
                session_id = payload.get("session_id")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                def _send_sse(event: str, data: Any) -> None:
                    frame = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"
                    self.wfile.write(frame.encode("utf-8"))
                    self.wfile.flush()

                with lock:
                    if isinstance(session_id, str) and session_id.strip():
                        brain.memory.switch_session(session_id.strip())
                    reply = brain.handle_message(
                        message.strip(),
                        on_token=lambda tok: _send_sse("token", {"token": tok}),
                    )
                    state = brain.last_state
                    _send_sse(
                        "done",
                        {
                            "response": reply,
                            "session_id": brain.memory.session_id,
                            "mode": state.mode if state else "planner",
                            "evaluation": state.evaluation if state else "",
                            "retry_count": state.retry_count if state else 0,
                            "usage": state.usage if state else {},
                            "trace": state.trace if state else [],
                        },
                    )
                return

            if path == "/api/chat":
                message = payload.get("message")
                if not isinstance(message, str) or not message.strip():
                    self._send_json(
                        {"error": "'message' must be a non-empty string"},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
                session_id = payload.get("session_id")
                with lock:
                    if isinstance(session_id, str) and session_id.strip():
                        brain.memory.switch_session(session_id.strip())
                    reply = brain.handle_message(message.strip())
                    state = brain.last_state
                    response = {
                        "response": reply,
                        "session_id": brain.memory.session_id,
                        "mode": state.mode if state else "planner",
                        "evaluation": state.evaluation if state else "",
                        "retry_count": state.retry_count if state else 0,
                        "usage": state.usage if state else {},
                        "trace": state.trace if state else [],
                    }
                self._send_json(response)
                return

            if path == "/api/notes":
                key = payload.get("key", "")
                content = payload.get("content", "")
                tags = payload.get("tags", [])
                if not isinstance(key, str) or not key.strip() or not isinstance(content, str) or not content:
                    self._send_json(
                        {"error": "'key' and 'content' are required"},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
                with lock:
                    note = brain.memory.save_note(
                        key, content, tags if isinstance(tags, list) else []
                    )
                self._send_json({"status": "saved", "note": note}, status=HTTPStatus.CREATED)
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_DELETE(self) -> None:  # noqa: N802
            path = urllib.parse.urlparse(self.path).path

            if path.startswith("/api/notes/"):
                key = urllib.parse.unquote(path.removeprefix("/api/notes/"))
                with lock:
                    deleted = brain.memory.delete_note(key)
                if not deleted:
                    self._send_json({"error": f"Note '{key}' not found"}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"status": "deleted", "key": key})
                return

            if path.startswith("/api/sessions/"):
                session_id = urllib.parse.unquote(path.removeprefix("/api/sessions/"))
                with lock:
                    deleted = brain.memory.delete_session(session_id)
                if not deleted:
                    self._send_json(
                        {"error": f"Session '{session_id}' not found"},
                        status=HTTPStatus.NOT_FOUND,
                    )
                    return
                self._send_json({"status": "deleted", "session_id": session_id})
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    bind_host = host or config.server_host
    bind_port = port if port is not None else config.server_port
    return ThreadingHTTPServer((bind_host, bind_port), NexusHandler)
