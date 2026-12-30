"""A tiny OpenAI-compatible embeddings server backed by local fastembed.

Products that can only call an embedding *endpoint* (self-hosted Letta, for
example) get the same local model every other system uses,
``perplexity-ai/pplx-embed-v1-0.6b`` (1024 dims), without a key or Ollama.

Serves ``POST /v1/embeddings`` in OpenAI's format (``input`` a string or a list
of strings; ``encoding_format`` ``"float"`` or ``"base64"``), ``GET /v1/models``
and ``GET /health``. The ``Authorization`` header is ignored. It binds to
127.0.0.1 by default, so it is reachable only from the same machine.

In-process (what the Letta adapter does)::

    srv = EmbedServer(embed_fn).start()   # free port
    srv.base_url                          # "http://127.0.0.1:<port>/v1"
    srv.stop()

Standalone::

    python -m butterflybench.embed_server --port 8284 [--model perplexity-ai/pplx-embed-v1-0.6b]

Only the standard library is needed to import this module; fastembed is loaded
on the first request (through ``butterflybench.adapters.selfhosted.LocalEmbedder``).
"""

from __future__ import annotations

import argparse
import base64
import json
import struct
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

EmbedFn = Callable[[list[str]], list[list[float]]]

MAX_BODY_BYTES = 32 * 1024 * 1024


def _encode(vector: list[float], encoding_format: str):
    if encoding_format == "base64":
        return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")
    return vector


class EmbedServer:
    """OpenAI ``/v1/embeddings`` over any ``embed_fn(texts) -> vectors``."""

    def __init__(self, embed_fn: EmbedFn, *, host: str = "127.0.0.1", port: int = 0, model_name: str = "local"):
        self.embed_fn = embed_fn
        self.model_name = model_name
        self.requests = 0
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # keep the benchmark log quiet
                pass

            def _send(self, code: int, obj) -> None:
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _error(self, code: int, message: str) -> None:
                self._send(code, {"error": {"message": message, "type": "invalid_request_error"}})

            def do_GET(self):  # noqa: N802
                path = self.path.split("?", 1)[0].rstrip("/")
                if path in ("/health", "/v1/health"):
                    self._send(200, {"status": "ok"})
                elif path in ("/models", "/v1/models"):
                    self._send(200, {"object": "list", "data": [{"id": server.model_name, "object": "model"}]})
                else:
                    self._error(404, f"no route {self.path}")

            def do_POST(self):  # noqa: N802
                path = self.path.split("?", 1)[0].rstrip("/")
                if path not in ("/embeddings", "/v1/embeddings"):
                    self._error(404, f"no route {self.path}")
                    return
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    if n > MAX_BODY_BYTES:
                        self._error(413, "request too large")
                        return
                    body = json.loads(self.rfile.read(n) or b"{}")
                except (ValueError, json.JSONDecodeError):
                    self._error(400, "body must be JSON")
                    return
                texts = body.get("input")
                if isinstance(texts, str):
                    texts = [texts]
                if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
                    self._error(400, "input must be a string or a list of strings")
                    return
                fmt = body.get("encoding_format") or "float"
                if fmt not in ("float", "base64"):
                    self._error(400, f"unsupported encoding_format {fmt!r}")
                    return
                try:
                    vectors = server.embed_fn(texts)
                except Exception as exc:  # noqa: BLE001 - report it to the client
                    self._error(500, f"embedding failed: {exc}")
                    return
                server.requests += 1
                n_chars = sum(len(t) for t in texts)
                self._send(
                    200,
                    {
                        "object": "list",
                        "model": body.get("model") or server.model_name,
                        "data": [
                            {"object": "embedding", "index": i, "embedding": _encode(list(v), fmt)}
                            for i, v in enumerate(vectors)
                        ],
                        # rough, for clients that read it; nothing is billed
                        "usage": {"prompt_tokens": n_chars // 4, "total_tokens": n_chars // 4},
                    },
                )

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        self.host = host
        self.port = self.httpd.server_address[1]
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def start(self) -> EmbedServer:
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="embed-server", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


def fastembed_fn(model: str | None = None) -> tuple[EmbedFn, int, str]:
    """``(embed_fn, dims, model)`` for a local fastembed model.

    Texts are embedded one at a time: pplx-embed pads every batch to a fixed
    length, and a batch of uneven texts can fail inside fastembed (Cognee pads
    each batch to its longest text for the same reason).
    """
    from butterflybench.adapters.selfhosted import PPLX_EMBED_MODEL, LocalEmbedder  # noqa: PLC0415

    embedder = LocalEmbedder(model or PPLX_EMBED_MODEL)

    def embed(texts: list[str]) -> list[list[float]]:
        return [embedder.embed([t])[0] for t in texts]

    return embed, embedder.dims, embedder.model


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8284)
    p.add_argument("--model", default=None, help="fastembed model (default perplexity-ai/pplx-embed-v1-0.6b)")
    args = p.parse_args(argv)
    fn, dims, model = fastembed_fn(args.model)
    srv = EmbedServer(fn, host=args.host, port=args.port, model_name=model)
    print(f"embeddings for {model} ({dims} dims) at {srv.base_url}/embeddings", flush=True)
    try:
        srv.httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
