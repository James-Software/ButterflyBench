"""The relay: one host, one count, no silent gaps, and a clean stop."""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from butterflybench import provenance
from butterflybench.adapters.base import MemoryAdapter, RetrievalResult
from butterflybench.readers import FunctionReader, get_reader
from butterflybench.relay import MEMORY_HOST, MEMORY_MODEL, TRIES, Relay, host_for, openrouter_url
from butterflybench.runner import RunConfig, merge_runs, run_benchmark
from butterflybench.schema import DEFAULT_DATA, load_split

SCNS = load_split(DEFAULT_DATA, "mini")[:3]


def ok(cost=0.1, **over):
    return 200, {"model": MEMORY_MODEL, "provider": "Ornn", "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": cost,
                           "completion_tokens_details": {"reasoning_tokens": 3}}, **over}


def error(code, message="no"):
    return code, {"error": {"code": code, "message": message}}


@pytest.fixture
def upstream():
    """A stand-in for OpenRouter that answers from ``replies``, then with ``ok()``."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): ...

        def do_GET(self):  # noqa: N802
            self.answer(200, {"path": self.path})

        def do_POST(self):  # noqa: N802
            srv.seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            srv.keys.append(self.headers.get("Authorization"))
            self.answer(*(srv.replies.pop(0) if srv.replies else ok()))

        def answer(self, status, body):
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/event-stream" if isinstance(body, bytes) else "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.seen, srv.keys, srv.replies = [], [], []
    threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


@pytest.fixture
def relay(upstream):
    with Relay(MEMORY_HOST, upstream=f"http://127.0.0.1:{upstream.server_address[1]}", sleep=lambda s: None) as r:
        yield r


def ask(url=None, **body):
    """One call the way a product makes it: ``(status, reply)``."""
    req = urllib.request.Request(f"{url or openrouter_url()}/chat/completions", headers={"Authorization": "Bearer k"},
                                 data=json.dumps({"model": MEMORY_MODEL, "messages": [], **body}).encode())
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_the_model_is_pinned_to_one_host_and_other_settings_stay(relay, upstream):
    ask(provider={"require_parameters": True}, temperature=0.2)
    ask(model="maker/other")
    ask(provider={"order": ["elsewhere"]})
    assert upstream.seen[0]["provider"] == {"require_parameters": True, "only": [MEMORY_HOST], "allow_fallbacks": False}
    assert upstream.seen[0]["temperature"] == 0.2
    assert "provider" not in upstream.seen[1] and upstream.seen[2]["provider"] == {"order": ["elsewhere"]}
    assert set(upstream.keys) == {"Bearer k"}
    assert "openrouter.ai" in openrouter_url()


def test_products_and_reader_are_counted_apart(relay, upstream, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    ask()
    reader = get_reader(f"openrouter:{MEMORY_MODEL}")
    assert reader.answer("q", "c", "Ana", "2026-01-01") == "hi"
    assert relay.usage["memory"] == {"prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 3, "calls": 1, "cost_usd": 0.1}
    assert relay.usage["reader"]["calls"] == 1 and relay.spent() == pytest.approx(0.2)
    assert relay.served["memory"] == {f"{MEMORY_MODEL} (Ornn)": 1}


def test_a_streamed_reply_is_counted(relay, upstream):
    chunks = [{"model": MEMORY_MODEL, "provider": "Ornn", "choices": [{"delta": {"content": "h"}}]},
              {"model": MEMORY_MODEL, "provider": "Ornn", "choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2, "cost": 0.3}}]
    raw = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks) + b"data: [DONE]\n\n"
    upstream.replies = [(200, raw)]
    assert ask(stream=True) == (200, raw)
    assert (relay.usage["memory"]["prompt_tokens"], relay.usage["memory"]["cost_usd"]) == (7, 0.3)


@pytest.mark.parametrize("passing", [error(429), error(503), (200, error(502)[1]),
                                     (200, {"choices": [{"error": {"code": 502, "message": "cut off"}}]})])
def test_passing_failures_are_tried_again(relay, upstream, passing):
    upstream.replies = [passing, passing]
    assert ask()[0] == 200
    assert len(upstream.seen) == 3 and relay.lost == 0 and relay.usage["memory"]["calls"] == 1


def test_a_call_that_never_comes_through_is_noted_and_a_bad_request_is_not(relay, upstream):
    upstream.replies = [error(400, "bad schema")]
    status, body = ask()
    assert status == 400 and b"bad schema" in body and len(upstream.seen) == 1 and relay.lost == 0
    upstream.replies = [error(503)] * 20
    assert ask()[0] == 503 and relay.lost == 1


@pytest.mark.parametrize("reply, why", [(error(402, "Insufficient credits"), "no credits"),
                                        (error(403, "Key limit exceeded"), "Key limit exceeded")])
def test_nothing_is_sent_once_the_credits_are_gone(relay, upstream, reply, why):
    upstream.replies = [reply]
    assert ask()[0] == 402 and ask()[0] == 402
    assert len(upstream.seen) == 1 and relay.refused == 2 and why in relay.stopped


def test_nothing_is_sent_once_the_host_is_gone(relay, upstream):
    upstream.replies = [error(404, "No allowed providers are available for the selected model.")] * TRIES
    assert ask()[0] == 402 and ask()[0] == 402
    assert len(upstream.seen) == TRIES and relay.refused == 2 and "no longer serves" in relay.stopped


def test_the_tiebreaker_has_its_own_host():
    assert host_for("long") == MEMORY_HOST != host_for("tiebreak")


def test_the_spending_limit_holds_within_a_story(upstream):
    with Relay(None, 0.15, upstream=f"http://127.0.0.1:{upstream.server_address[1]}") as r:
        assert [ask()[0] for _ in range(4)] == [200, 200, 402, 402]
    assert len(upstream.seen) == 2 and "limit" in r.stopped


def test_the_environment_is_put_back(upstream):
    with Relay():
        assert "127.0.0.1" in os.environ["OPENROUTER_BASE_URL"]
    assert "OPENROUTER_BASE_URL" not in os.environ and openrouter_url() == "https://openrouter.ai/api/v1"


# ---------------------------------------------------------------- with the runner


class Shrugs(MemoryAdapter):
    """A product that carries on when its LLM fails, and doesn't count its calls."""

    name = "shrugs"
    packages = ("pytest",)
    llm = MEMORY_MODEL

    def start_scenario(self, scenario): ...

    def ingest_session(self, session):
        ask()

    def retrieve(self, question):
        return RetrievalResult(context="something")


def run(tmp_path, relay, scns=SCNS, run_id="r", **config):
    cfg = RunConfig(system="cognee", split="mini", reader="fake", run_id=run_id, **config)
    return run_benchmark(Shrugs(), scns, cfg, reader=FunctionReader(lambda *a: "UNKNOWN", name="fake"), out_dir=tmp_path,
                         log=lambda m: None, relay=relay)


CALLS = [len(s.sessions) for s in SCNS]


def test_a_run_without_credits_keeps_its_stories_and_carries_on(tmp_path, relay, upstream, monkeypatch):
    monkeypatch.setattr(provenance, "workflow_run", lambda: "log-1")
    upstream.replies = [ok()] * (CALLS[0] + 1) + [error(402)]
    s = run(tmp_path, relay)
    assert (s["n_scenarios"], s["errors"]) == (1, 2) and "no credits" in s["stopped"]
    assert s["adapter_usage"]["calls"] == CALLS[0] + 1
    assert s["provenance"]["llm_host"] == MEMORY_HOST

    monkeypatch.setattr(provenance, "workflow_run", lambda: "log-2")
    with Relay(MEMORY_HOST, upstream=relay.upstream) as topped_up:
        s = run(tmp_path, topped_up)
    assert (s["n_scenarios"], s["errors"], s["stopped"]) == (3, 0, None)
    # The cost and the logs of both parts, including the story that had to be done again.
    assert s["adapter_usage"]["calls"] == sum(CALLS) + 1
    assert s["provenance"]["llm_served"] == {f"{MEMORY_MODEL} (Ornn)": sum(CALLS) + 1}
    assert s["provenance"]["workflow_runs"] == ["log-1", "log-2"]


def test_a_story_with_a_lost_call_is_done_again(tmp_path, relay, upstream):
    upstream.replies = [ok()] + [error(503)] * 6
    s = run(tmp_path, relay)
    assert (s["n_scenarios"], s["errors"]) == (3, 0)
    assert s["adapter_usage"]["calls"] == sum(CALLS) + CALLS[0] - 1


def test_a_run_only_carries_on_with_the_same_settings(tmp_path, relay):
    run(tmp_path, relay, SCNS[:1])
    with pytest.raises(provenance.Changed, match="context_budget"):
        run(tmp_path, relay, context_budget=50)
    relay.host = "another/host"
    with pytest.raises(provenance.Changed, match="llm_host"):
        run(tmp_path, relay)


def test_no_story_starts_after_the_time_is_up(tmp_path, relay):
    s = run(tmp_path, relay, max_minutes=0)
    assert (s["n_scenarios"], s["errors"]) == (0, 3) and "minutes" in s["stopped"]


def test_a_merged_run_says_that_a_part_stopped(tmp_path, relay, upstream):
    run(tmp_path, relay, SCNS[:1], "a")
    upstream.replies = [error(402)]
    run(tmp_path, relay, SCNS[1:], "b")
    merged = merge_runs([tmp_path / "a", tmp_path / "b"], tmp_path / "ab")
    assert merged["errors"] == 2 and "no credits" in merged["stopped"]
