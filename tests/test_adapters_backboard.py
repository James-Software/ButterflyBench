"""The Backboard adapter against a stand-in for backboard-sdk."""

from __future__ import annotations

import itertools
import sys
import types
from types import SimpleNamespace

import pytest

from ripplebench.adapters import get_adapter
from ripplebench.relay import MEMORY_HOST, MEMORY_MODEL
from ripplebench.runner import RunConfig, run_benchmark
from ripplebench.schema import Probe, Scenario, Session, Turn


class Refused(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class FakeBackboard:
    """Keeps every message sent with memory on, and returns all of them for a question."""

    def __init__(self, api_key, timeout):
        self.sent, self.memories, self.threads, self.calls = [], {}, itertools.count(1), []
        self.fail_with, self.running, self.balance, self.closed = [], 0, 300.0, False

    async def create_assistant(self, name):
        self.memories[name] = []
        self.calls.append(("create", name))
        return SimpleNamespace(assistant_id=name)

    async def send_message(self, content, *, assistant_id, thread_id=None, **kwargs):
        if self.fail_with:
            raise Refused(self.fail_with.pop(0))
        self.sent.append({"content": content, "thread_id": thread_id, **kwargs})
        self.balance -= 0.01
        mode = kwargs.get("memory_pro") or kwargs.get("memory")
        found = [{"memory": m, "score": 0.9} for m in self.memories[assistant_id]]
        if mode == "Auto":
            self.memories[assistant_id].append(content)
        return SimpleNamespace(messages=[{
            "thread_id": thread_id or f"t{next(self.threads)}", "content": "a reply", "status": "COMPLETED",
            "input_tokens": 100, "output_tokens": 10, "model_provider": "openrouter", "model_name": "m",
            "memory_operation_id": "op" if mode == "Auto" else None, "retrieved_memories": found}])

    async def get_memory_operation_status(self, operation_id):
        self.calls.append(("status", operation_id))
        if self.running:
            self.running -= 1
            return SimpleNamespace(status="IN_PROGRESS")
        return SimpleNamespace(status=getattr(self, "ends_as", "COMPLETED"))

    async def reset_memories(self, assistant_id):
        self.calls.append(("reset", assistant_id))

    async def delete_assistant(self, assistant_id):
        self.calls.append(("delete", assistant_id))

    async def _make_request(self, method, endpoint):
        assert (method, endpoint) == ("GET", "/billing/balance")
        return SimpleNamespace(json=lambda: {"balance_usd": self.balance})

    async def aclose(self):
        self.closed = True


@pytest.fixture
def ready(monkeypatch):
    module = types.ModuleType("backboard")
    module.BackboardClient = FakeBackboard
    monkeypatch.setitem(sys.modules, "backboard", module)
    monkeypatch.setenv("BACKBOARD_API_KEY", "k")
    made = []

    def make(**options):
        a = get_adapter("backboard", run_id="r1", **options)
        a.setup()
        a._sleep = lambda s: None
        made.append(a)
        return a

    yield make
    for a in made:
        a.teardown()


def story(sid="move-01"):
    return Scenario(
        id=sid, domain="home", update_style="explicit", persona="Ana", ask_date="2026-03-01",
        sessions=[
            Session("s1", "2026-01-05", "background", [
                Turn("user", "I live in Oslo."), Turn("assistant", "Nice."), Turn("user", "I have a cat.")]),
            Session("s2", "2026-02-05", "update", [Turn("user", "I moved to Rome.")]),
        ],
        probes=[Probe("p1", "Where do I live?", "direct", 0, answers=["Rome"], stale=["Oslo"], evidence=["Rome"])],
    )


def test_a_session_is_a_thread_and_a_question_saves_nothing(ready):
    a = ready()
    a.start_scenario(story())
    for s in story().sessions:
        a.ingest_session(s)
    found = a.retrieve("Where do I live?")
    sent = a._client.sent
    assert [(m["content"], m["thread_id"]) for m in sent] == [
        ("[2026-01-05] I live in Oslo.", None), ("[2026-01-05] I have a cat.", "t1"),
        ("[2026-02-05] I moved to Rome.", None), ("Where do I live?", None)]
    assert [m["memory_pro"] for m in sent] == ["Auto", "Auto", "Auto", "Readonly"]
    assert all("memory" not in m for m in sent)
    assert all(m["model_name"] == MEMORY_MODEL and m["llm_provider"] == "openrouter" for m in sent)
    assert all(m["openrouter"] == {"providers": [MEMORY_HOST], "allow_fallbacks": False} for m in sent)
    assert found.items == ["[2026-01-05] I live in Oslo.", "[2026-01-05] I have a cat.", "[2026-02-05] I moved to Rome."]
    assert found.native_answer == "a reply"
    assert a.usage == {"prompt_tokens": 400, "completion_tokens": 40, "calls": 4}
    assert a.llm_served == {"m (openrouter)": 4}
    name = a._assistant_id
    a.end_scenario()
    assert a._client.calls[-2:] == [("reset", name), ("delete", name)]


def test_the_next_message_waits_for_the_memory_of_the_last(ready):
    a = ready()
    a.start_scenario(story())
    a._client.running = 3
    a.ingest_session(story().sessions[1])
    assert a._client.calls.count(("status", "op")) == 4
    a._client.ends_as = "ERROR"
    with pytest.raises(RuntimeError, match="ended as ERROR"):
        a.ingest_session(story().sessions[1])
    a._client.running, a.operation_timeout = 10**9, -1
    with pytest.raises(RuntimeError, match="ended as IN_PROGRESS"):
        a.ingest_session(story().sessions[1])


def test_other_settings(ready):
    a = ready(memory="lite", llm="openai:gpt-x", include_assistant="true", track_balance="true")
    a.start_scenario(story())
    a.ingest_session(story().sessions[0])
    last = a._client.sent[-1]
    assert last["memory"] == "Auto" and "memory_pro" not in last and "openrouter" not in last
    assert (last["llm_provider"], last["model_name"]) == ("openai", "gpt-x")
    assert last["content"] == "[2026-01-05] (you said earlier: Nice.)\n[2026-01-05] I have a cat."
    a.end_scenario()
    assert a.usage["cost_usd"] == pytest.approx(0.02)
    for bad in ({"memory": "off"}, {"llm": "gpt-x"}):
        with pytest.raises(ValueError):
            get_adapter("backboard", **bad)


def test_refused_requests_are_sent_again_but_wrong_ones_are_not(ready):
    a = ready()
    a.start_scenario(story())
    a._client.fail_with = [429, 503]
    a.ingest_session(story().sessions[1])
    assert len(a._client.sent) == 1
    a._client.fail_with = [400]
    with pytest.raises(Refused):
        a.ingest_session(story().sessions[1])
    a._client.fail_with = [None]  # a timeout: the message may have arrived
    with pytest.raises(Refused):
        a.ingest_session(story().sessions[1])
    assert len(a._client.sent) == 1


def test_memories_without_text_are_an_error_not_an_empty_result(ready):
    a = ready()
    a.start_scenario(story())

    async def send_message(*_, **__):
        return SimpleNamespace(messages=[{"status": "COMPLETED", "retrieved_memories": [{"id": 1, "note": "x"}]}])

    a._client.send_message = send_message
    with pytest.raises(RuntimeError, match=r"only \['id', 'note'\]"):
        a.retrieve("Where do I live?")


def test_a_run_stops_when_the_credits_are_gone_and_carries_on(ready, tmp_path, monkeypatch):
    stories = [story("move-01"), story("move-02"), story("move-03")]
    config = RunConfig(system="backboard", split="mini", answer_mode="context", run_id="r")
    send, count = FakeBackboard.send_message, itertools.count(1)

    async def until_credits_end(self, *args, **kwargs):
        if next(count) > 5:  # the first story takes four messages
            raise Refused(402)
        return await send(self, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(FakeBackboard, "send_message", until_credits_end)
        first = run_benchmark(ready(), stories, config, out_dir=tmp_path, log=lambda m: None)
    assert first["stopped"] == "Backboard has no credits left"
    assert (first["n_scenarios"], first["errors"]) == (1, 2)
    second = run_benchmark(ready(), stories, config, out_dir=tmp_path, log=lambda m: None)
    assert second["stopped"] is None and (second["n_scenarios"], second["errors"]) == (3, 0)
    assert second["adapter_usage"]["calls"] == 13  # the dropped story's one message counts too


def test_a_limit_needs_the_balance(ready, tmp_path):
    config = RunConfig(system="backboard", split="mini", answer_mode="context", max_cost_usd=1)
    with pytest.raises(ValueError, match="doesn't report what its LLM calls cost"):
        run_benchmark(ready(), [story()], config, out_dir=tmp_path)


def test_no_story_starts_under_the_balance_to_keep(ready, tmp_path, monkeypatch):
    stories = [story("move-01"), story("move-02"), story("move-03")]
    config = RunConfig(system="backboard", split="mini", answer_mode="context", run_id="r")
    monkeypatch.setenv("BACKBOARD_MIN_BALANCE", "299.95")  # a story takes four messages of a cent each
    adapter = ready()
    first = run_benchmark(adapter, stories, config, out_dir=tmp_path, log=lambda m: None)
    assert first["stopped"] == "Backboard's balance is $299.92, under the $299.95 it has to keep"
    assert (first["n_scenarios"], first["errors"], first["adapter_usage"]["calls"]) == (2, 1, 8)  # the second was finished
    monkeypatch.setenv("BACKBOARD_MIN_BALANCE", "299")
    second = run_benchmark(ready(), stories, config, out_dir=tmp_path, log=lambda m: None)
    assert second["stopped"] is None and second["n_scenarios"] == 3
