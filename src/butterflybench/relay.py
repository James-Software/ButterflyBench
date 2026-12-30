"""A local stop between the memory systems and OpenRouter.

Every LLM call of a run, the product's own and the reader's, goes through one
``Relay`` on 127.0.0.1. It does what each product would otherwise do in its own
way, or not at all:

* **One host.** OpenRouter serves a model from many hosts, at different
  precisions. The relay pins the benchmark's model to one of them.
* **One count.** Tokens, cost and the hosts that answered are read from
  OpenRouter's responses, also for products that don't report them.
* **No silent gaps.** A product may carry on when a call fails and store
  nothing. The relay retries calls that failed for a passing reason and counts
  those that never came through, so the runner can run that story again.
* **A clean stop.** When the credits or the spending limit run out, every later
  call is refused at once. The runner drops the story it was on and stops, and
  the run can be carried on later.

Products find it through ``OPENROUTER_BASE_URL``, the reader through
``BUTTERFLYBENCH_READER_BASE_URL``. Its addresses contain "openrouter.ai", because
some clients look for that name to decide how to talk to a server.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OPENROUTER_URL = "https://openrouter.ai/api/v1"
# What the ranking runs on: a dated model, on one host, at 8-bit precision.
MEMORY_MODEL = "deepseek/deepseek-v4.1-flash-1214"
MEMORY_HOST = "ornn/fp8"
# Splits that run on another host, at the same precision. Ornn left OpenRouter during the tiebreaker.
SPLIT_HOSTS = {"tiebreak": "pareto-inference/fp8"}

PARTS = ("memory", "reader")
RETRY = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}
TRIES = 6
RETRY_FOR_S = 180  # start no new try this long after a call began
TIMEOUT_S = 600


def host_for(split: str) -> str:
    """The host that every ranked run on a split uses."""
    return SPLIT_HOSTS.get(split, MEMORY_HOST)


def openrouter_url(environ=os.environ) -> str:
    """Where products send their OpenRouter calls: the relay, or OpenRouter itself."""
    return environ.get("OPENROUTER_BASE_URL") or OPENROUTER_URL


def empty_usage() -> dict:
    return {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "calls": 0, "cost_usd": 0.0}


class Relay:
    """Serves ``/<part>/openrouter.ai/api/v1/...`` and passes it on to OpenRouter."""

    def __init__(self, host: str | None = None, max_cost_usd: float | None = None, *,
                 upstream: str = OPENROUTER_URL, sleep=time.sleep):
        #: Host that answers for MEMORY_MODEL; None leaves the choice to OpenRouter.
        self.host = host
        self.max_cost_usd = max_cost_usd
        self.upstream = upstream.rstrip("/")
        self.usage = {part: empty_usage() for part in PARTS}
        self.served: dict[str, dict[str, int]] = {part: {} for part in PARTS}
        #: Why no more calls are made, once that happened.
        self.stopped: str | None = None
        self.refused = 0  # calls turned away because of that
        self.lost = 0  # calls that failed for a passing reason and never came through
        self._sleep = sleep
        self._lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None

    # ---- server --------------------------------------------------------
    def start(self) -> Relay:
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self._httpd.daemon_threads = True
        threading.Thread(target=self._httpd.serve_forever, args=(0.05,), name="relay", daemon=True).start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def url(self, part: str) -> str:
        return f"http://127.0.0.1:{self._httpd.server_address[1]}/{part}/openrouter.ai/api/v1"

    def __enter__(self) -> Relay:
        self.start()
        self._before = {k: os.environ.get(k) for k in ("OPENROUTER_BASE_URL", "BUTTERFLYBENCH_READER_BASE_URL")}
        os.environ["OPENROUTER_BASE_URL"] = self.url("memory")
        os.environ["BUTTERFLYBENCH_READER_BASE_URL"] = self.url("reader")
        return self

    def __exit__(self, *exc) -> None:
        for k, v in self._before.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        self.stop()

    # ---- spending ------------------------------------------------------
    def spent(self) -> float:
        return sum(u["cost_usd"] for u in self.usage.values())

    def _halt(self, why: str) -> None:
        with self._lock:
            self.stopped = self.stopped or why

    def _record(self, part: str, reply: dict) -> None:
        u = reply.get("usage") or {}
        with self._lock:
            total = self.usage[part]
            total["calls"] += 1
            total["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
            total["completion_tokens"] += int(u.get("completion_tokens") or 0)
            total["reasoning_tokens"] += int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            total["cost_usd"] = round(total["cost_usd"] + float(u.get("cost") or 0), 6)
            if reply.get("model"):
                name = f"{reply['model']} ({reply['provider']})" if reply.get("provider") else reply["model"]
                self.served[part][name] = self.served[part].get(name, 0) + 1
        if self.max_cost_usd is not None and self.spent() >= self.max_cost_usd:
            self._halt(f"the spending limit of ${self.max_cost_usd:.2f} is reached")

    # ---- calls ---------------------------------------------------------
    def pin(self, body: dict) -> dict:
        """Send the benchmark's model to its host, unless the caller chose one."""
        if not self.host or body.get("model") != MEMORY_MODEL:
            return body
        chosen = body.get("provider") or {}
        if chosen.get("only") or chosen.get("order"):
            return body
        return {**body, "provider": {**chosen, "only": [self.host], "allow_fallbacks": False}}

    def complete(self, part: str, path: str, body: dict, headers: dict) -> tuple[int, str, bytes]:
        """One chat completion: ``(status, content type, body)`` for the client."""
        body = self.pin(body)
        began = time.monotonic()
        for attempt in range(1, TRIES + 1):
            if self.stopped:
                with self._lock:
                    self.refused += 1
                return _error(402, self.stopped)
            status, kind, raw, wait = self._send("POST", path, body, headers)
            reply = _parse(kind, raw) if status == 200 else {}
            code, message = _failure(status, raw, reply)
            if code is None:
                self._record(part, reply)
                return status, kind, raw
            if code == 402 or (code == 403 and "limit" in message.lower()):
                self._halt("OpenRouter has no credits left" if code == 402 else f"the OpenRouter key is at its limit ({message})")
                continue
            gone = code == 404 and "allowed providers" in message.lower()  # the host no longer serves the model
            if gone and (attempt == TRIES or time.monotonic() - began > RETRY_FOR_S):
                self._halt(f"{self.host} no longer serves the model")
                with self._lock:
                    self.refused += 1
                return _error(402, self.stopped)
            if code not in RETRY and not gone:
                return status if status != 200 else code, kind, raw
            if attempt == TRIES or time.monotonic() - began > RETRY_FOR_S:
                break
            self._sleep(min(wait or 2.0**attempt, 60))
        with self._lock:
            self.lost += 1
        return _error(code, message)

    def _send(self, method: str, path: str, body: dict | None, headers: dict) -> tuple[int, str, bytes, float | None]:
        req = urllib.request.Request(
            f"{self.upstream}{path}", method=method, headers=headers,
            data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                return r.status, r.headers.get("Content-Type") or "application/json", r.read(), None
        except urllib.error.HTTPError as exc:
            wait = exc.headers.get("Retry-After") or ""
            return (exc.code, exc.headers.get("Content-Type") or "application/json", exc.read(),
                    float(wait) if wait.replace(".", "", 1).isdigit() else None)
        except (OSError, ValueError) as exc:  # no connection, a timeout or a cut-off body
            return (*_error(504, f"{type(exc).__name__}: {exc}"), None)
        except Exception as exc:  # noqa: BLE001 - http.client's own errors, such as IncompleteRead
            return (*_error(502, f"{type(exc).__name__}: {exc}"), None)


def _error(code: int, message: str) -> tuple[int, str, bytes]:
    return code, "application/json", json.dumps({"error": {"code": code, "message": message}}).encode()


def _parse(kind: str, raw: bytes) -> dict:
    """The reply as one object. A streamed reply is its first chunk plus the
    usage of its last."""
    text = raw.decode("utf-8", "replace")
    if "event-stream" not in kind:
        try:
            out = json.loads(text)
        except ValueError:
            return {"error": {"code": 502, "message": "the reply was not JSON"}}
        return out if isinstance(out, dict) else {}
    out: dict = {}
    for line in text.splitlines():
        if line.startswith("data: {"):
            try:
                chunk = json.loads(line[6:])
            except ValueError:
                continue
            out = {**chunk, **out, **{k: chunk[k] for k in ("usage", "error") if chunk.get(k)}}
    return out


def _failure(status: int, raw: bytes, reply: dict) -> tuple[int | None, str]:
    """``(code, message)`` of a failed call, or ``(None, "")``. OpenRouter can
    answer 200 and put an error in the body or in the first choice."""
    if status != 200:
        try:
            reply = json.loads(raw)
        except ValueError:
            reply = {}
        err = reply.get("error") if isinstance(reply, dict) else None
        return status, str(err.get("message") if isinstance(err, dict) else err or raw[:300].decode("utf-8", "replace"))
    choice = (reply.get("choices") or [{}])[0] or {}
    err = reply.get("error") or choice.get("error")
    if err:
        err = err if isinstance(err, dict) else {"message": str(err)}
        code = err.get("code")
        return code if isinstance(code, int) else 502, str(err.get("message"))
    return None, ""


def _handler(relay: Relay):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # keep the benchmark log quiet
            pass

        def _route(self) -> tuple[str, str]:
            """``(part, path)`` of ``/<part>/openrouter.ai/api/v1<path>``."""
            part, _, path = self.path.lstrip("/").partition("/openrouter.ai/api/v1")
            return (part, path) if part in PARTS else ("", "")

        def _headers(self) -> dict:
            keep = {k: self.headers[k] for k in ("Authorization", "Accept") if self.headers.get(k)}
            return {**keep, "Content-Type": "application/json"}

        def _reply(self, status: int, kind: str, body: bytes) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):  # the client gave up waiting
                self.close_connection = True

        def do_GET(self):  # noqa: N802
            part, path = self._route()
            self._reply(*(relay._send("GET", path, None, self._headers())[:3] if part else _error(404, "no such path")))

        def do_POST(self):  # noqa: N802
            part, path = self._route()
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if not part or not path.startswith("/chat/completions"):
                return self._reply(*_error(404, f"only chat completions go through the relay, not {self.path}"))
            try:
                body = json.loads(raw)
            except ValueError:
                return self._reply(*_error(400, "the body must be JSON"))
            self._reply(*relay.complete(part, path, body, self._headers()))

    return Handler
