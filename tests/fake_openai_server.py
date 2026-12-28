"""A tiny fake OpenAI-compatible server for testing self-hosted Letta offline.

Serves ``POST /v1/chat/completions`` (canned tool calls, then a plain reply),
``POST /v1/embeddings`` (deterministic hash vectors) and ``GET /v1/models``.
Every request body is appended to ``requests`` so a test can inspect what
Letta sent (system prompt size, tools, number of LLM calls per user message).

Behaviour of chat completions, per request:

* If the last message is a user message (a new turn) and the request offers
  ``archival_memory_insert``, call it with the user text.
* Otherwise, if ``send_message`` is offered, call it (memgpt-style agents);
  else reply with plain assistant text (letta_v1 agents end on text).

Run standalone: ``python tests/fake_openai_server.py 8765``.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def hash_vector(text: str, dim: int) -> list[float]:
    out = []
    i = 0
    while len(out) < dim:
        digest = hashlib.sha256(f"{i}:{text}".encode()).digest()
        out.extend((b - 127.5) / 127.5 for b in digest)
        i += 1
    out = out[:dim]
    norm = math.sqrt(sum(x * x for x in out)) or 1.0
    return [x / norm for x in out]


class FakeOpenAI:
    def __init__(self, host: str = "127.0.0.1", port: int = 0, embed_dim: int = 1024):
        self.requests: list[dict] = []
        self.embed_dim = embed_dim
        self._lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # quiet
                pass

            def _json(self, code: int, obj) -> None:
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                if self.path.rstrip("/").endswith("/models"):
                    self._json(200, {"object": "list", "data": [{"id": "fake/model", "object": "model", "context_length": 32000}]})
                else:
                    self._json(404, {"error": "not found"})

            def do_POST(self):  # noqa: N802
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                path = self.path.rstrip("/")
                with fake._lock:
                    fake.requests.append({"path": path, "body": body, "auth": self.headers.get("Authorization")})
                if path.endswith("/embeddings"):
                    inputs = body.get("input")
                    if isinstance(inputs, str):
                        inputs = [inputs]
                    dim = int(body.get("dimensions") or fake.embed_dim)
                    data = [{"object": "embedding", "index": i, "embedding": hash_vector(t, dim)} for i, t in enumerate(inputs)]
                    self._json(200, {"object": "list", "data": data, "model": body.get("model"), "usage": {"prompt_tokens": 1, "total_tokens": 1}})
                elif path.endswith("/chat/completions"):
                    if body.get("stream"):
                        self._json(400, {"error": {"message": "fake server does not stream"}})
                        return
                    self._json(200, fake.chat_reply(body))
                else:
                    self._json(404, {"error": "not found"})

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://{host}:{self.port}/v1"
        self._thread: threading.Thread | None = None

    # -- canned chat logic ----------------------------------------------
    def chat_reply(self, body: dict) -> dict:
        msgs = body.get("messages") or []
        tools = [t.get("function", {}).get("name") for t in body.get("tools") or []]
        last = msgs[-1] if msgs else {}
        user_text = ""
        if last.get("role") == "user":
            c = last.get("content")
            user_text = c if isinstance(c, str) else " ".join(p.get("text", "") for p in c or [] if isinstance(p, dict))
        n = len(self.requests)
        if user_text and "archival_memory_insert" in tools:
            return self._tool_call(body, "archival_memory_insert", {"content": f"User said: {user_text[:300]}"}, n)
        if "send_message" in tools:
            return self._tool_call(body, "send_message", {"message": "Noted."}, n)
        return {
            "id": f"chatcmpl-{n}",
            "object": "chat.completion",
            "created": 0,
            "model": body.get("model"),
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Noted."}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }

    @staticmethod
    def _tool_call(body: dict, name: str, args: dict, n: int) -> dict:
        return {
            "id": f"chatcmpl-{n}",
            "object": "chat.completion",
            "created": 0,
            "model": body.get("model"),
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": f"call_{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    # -- lifecycle --------------------------------------------------------
    def start(self) -> "FakeOpenAI":
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    log = sys.argv[2] if len(sys.argv) > 2 else None
    srv = FakeOpenAI(port=port)
    print(f"fake OpenAI server on {srv.base_url}", flush=True)
    try:
        if log:
            orig = srv.chat_reply

            def logged(body):
                with open(log, "a") as f:
                    f.write(json.dumps(body) + "\n")
                return orig(body)

            srv.chat_reply = logged
        srv.httpd.serve_forever()
    except KeyboardInterrupt:
        pass
