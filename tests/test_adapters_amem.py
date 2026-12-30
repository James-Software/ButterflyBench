"""A-MEM adapter (``a-mem``): A-mem-sys in-process, OpenRouter LLM, local embeddings.

The unit tests at the top run with plain system Python (no A-MEM, chromadb or
fastembed needed). The tests at the bottom run only where A-mem-sys and
chromadb are installed (``pytest.importorskip``): they drive the real
``AgenticMemorySystem`` (note construction, evolution, linking, Chroma index)
against the fake OpenAI-compatible server in ``fake_openai_server.py`` and a
bag-of-words embedder, so no network and no model download is needed::

    pip install "agentic-memory @ git+https://github.com/WujiangXu/A-mem-sys.git@f303dfc71e07bdc787f4bc135d4cea328ae30e99"
    python -m pytest -q tests/test_adapters_amem.py
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from butterflybench.adapters.amem_adapter import (
    AMEM_COMMIT,
    INSTALL_HINT,
    AMemAdapter,
    CountingOpenAI,
    amem_time,
    make_embedding_function,
)
from butterflybench.adapters.base import AdapterUnavailable
from butterflybench.schema import Probe, Scenario, Session, Turn

sys.path.insert(0, os.path.dirname(__file__))
from fake_openai_server import FakeOpenAI  # noqa: E402

KEYS = ["OPENROUTER_API_KEY", "OPENAI_API_KEY", "BUTTERFLYBENCH_LLM"]
SLUG = "deepseek/deepseek-v4.1-flash"
LLM = f"openrouter:{SLUG}"
SRC = str(Path(__file__).resolve().parents[1] / "src")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)


def make_scenario(sid="move-01") -> Scenario:
    return Scenario(
        id=sid,
        domain="home",
        update_style="explicit",
        persona="Maya",
        ask_date="2026-06-01",
        sessions=[
            Session(
                id="s1",
                date="2026-03-14",
                kind="background",
                turns=[Turn("user", "I live in Boston."), Turn("assistant", "Nice city!")],
            ),
            Session(
                id="s2",
                date="2026-05-02",
                kind="update",
                turns=[Turn("user", "I just moved to Seattle.")],
            ),
        ],
        probes=[Probe(id="p1", question="Where does Maya live?", kind="direct", hop=0, answers=["Seattle"])],
    )


def bag_of_words(texts, dims=1024):
    """Deterministic fake embedding: hashed bag of words, unit length."""
    out = []
    for t in texts:
        v = [0.0] * dims
        for w in re.findall(r"\w+", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dims] += 1.0
        n = sum(x * x for x in v) ** 0.5 or 1.0
        out.append([x / n for x in v])
    return out


# ================================================================ no library needed
def test_module_imports_without_library():
    code = (
        "import sys; import butterflybench.adapters.amem_adapter as m; "
        "print(m.AMemAdapter.name, any(k.split('.')[0] in ('agentic_memory', 'chromadb', 'litellm') for k in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**os.environ, "PYTHONPATH": SRC})
    assert out.stdout.split() == ["a-mem", "False"]


def test_setup_without_library_raises_unavailable(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    for mod in ("agentic_memory", "agentic_memory.memory_system", "agentic_memory.retrievers"):
        monkeypatch.setitem(sys.modules, mod, None)
    a = AMemAdapter(llm=LLM)
    with pytest.raises(AdapterUnavailable, match=r"A-mem-sys") as err:
        a.setup()
    assert AMEM_COMMIT in str(err.value) and "git+https://github.com/WujiangXu/A-mem-sys.git" in INSTALL_HINT


def test_setup_needs_key_and_model(monkeypatch):
    with pytest.raises(AdapterUnavailable, match="OPENROUTER_API_KEY"):
        AMemAdapter(llm=LLM).setup()
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    with pytest.raises(AdapterUnavailable, match="BUTTERFLYBENCH_LLM"):
        AMemAdapter().setup()


def test_options(monkeypatch):
    a = AMemAdapter(llm=LLM)
    assert (a.name, a.required_env, a.llm, a.top_k, a.search) == ("a-mem", ("OPENROUTER_API_KEY",), SLUG, 10, "agentic")
    assert a.embedding_model == "perplexity-ai/pplx-embed-v1-0.6b" and a.evo_threshold == 100
    monkeypatch.setenv("BUTTERFLYBENCH_LLM", "openrouter:openai/gpt-6-luna")
    assert AMemAdapter().llm == "openai/gpt-6-luna"
    assert AMemAdapter(llm=LLM).llm == SLUG  # option wins over env
    with pytest.raises(ValueError, match="openrouter:<model slug>"):
        AMemAdapter(llm=SLUG)
    with pytest.raises(ValueError, match="search"):
        AMemAdapter(llm=LLM, search="bm25")
    with pytest.raises(RuntimeError, match="setup"):
        AMemAdapter(llm=LLM).start_scenario(make_scenario())


def test_amem_time():
    assert amem_time("2026-03-14") == "202603141200"
    assert amem_time("2026-03-14T08:30:00") == "202603140830"
    assert amem_time("not a date") == ""


def test_openai_client_points_at_openrouter(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    client = AMemAdapter(llm=LLM)._openai_client()
    assert str(client.base_url).rstrip("/") == "https://openrouter.ai/api/v1"
    assert client.api_key == "test-not-a-key"


def test_counting_client_adds_routing_and_counts():
    from butterflybench.adapters.selfhosted import UsageCounter

    sent = []

    def create(**kw):
        sent.append(kw)
        if kw.get("model") == "boom":
            raise ConnectionError("down")
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=4, cost=0.5)
        message = SimpleNamespace(content=kw.get("_content", '{"keywords": []}'))
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=usage)

    inner = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), base_url="u")
    counter = UsageCounter()
    stats = {"ok": 0, "errors": 0, "last_error": "", "lock": __import__("threading").Lock()}
    client = CountingOpenAI(inner, counter, stats)
    client.chat.completions.create(model="m", response_format={"type": "json_schema"}, extra_body={"x": 1})
    client.chat.completions.create(model="m", response_format={"type": "json_object"})
    with pytest.raises(ConnectionError):
        client.chat.completions.create(model="boom")
    assert sent[0]["extra_body"] == {"x": 1, "provider": {"require_parameters": True}}
    assert "extra_body" not in sent[1]
    assert counter.usage == {"prompt_tokens": 20, "completion_tokens": 8, "calls": 2, "cost_usd": 1.0}
    assert stats["ok"] == 2 and stats["errors"] == 1 and "down" in stats["last_error"]
    assert client.base_url == "u"  # other attributes pass through
    off = CountingOpenAI(inner, UsageCounter(), stats, require_parameters=False)
    off.chat.completions.create(model="m", response_format={"type": "json_schema"})
    assert "extra_body" not in sent[-1]
    # replies A-MEM cannot parse are counted as errors (A-MEM itself would drop them silently)
    off.chat.completions.create(model="m", response_format={"type": "json_schema"}, _content="")
    assert stats["errors"] == 2 and "empty completion" in stats["last_error"]
    off.chat.completions.create(model="m", response_format={"type": "json_schema"}, _content="```json\n{}```")
    assert stats["errors"] == 3 and "not JSON" in stats["last_error"]
    off.chat.completions.create(model="m", _content="plain text is fine without a JSON format")
    assert stats["ok"] == 4 and stats["errors"] == 3


def test_embedding_function_wraps_embed_fn():
    pytest.importorskip("numpy")

    class Base:
        pass

    calls = []
    ef = make_embedding_function(Base, lambda texts: calls.append(texts) or [[1.0, 0.0]] * len(texts), "m")
    out = ef(("a", "b"))
    assert calls == [["a", "b"]] and [list(v) for v in out] == [[1.0, 0.0], [1.0, 0.0]]
    assert ef.name() == "butterflybench-local-fastembed" and ef.default_space() == "cosine"
    assert ef.get_config() == {"model_name": "m"} and ef.is_legacy() is False
    assert type(ef.build_from_config({"model_name": "m"})) is type(ef)
    with pytest.raises(ValueError):
        ef.build_from_config({"model_name": "other"})


# ================================================================ real A-MEM, fake LLM + embedder
CITIES = ("Boston", "Seattle")


def amem_reply(body: dict) -> dict:
    """Answers A-MEM's two prompts (note analysis, memory evolution) about Maya's city."""
    prompt = body["messages"][-1]["content"]
    if "Content for analysis:" in prompt:
        content = prompt.split("Content for analysis:", 1)[1]
        cities = [c for c in CITIES if c in content]
        out = {
            "keywords": [c.lower() for c in cities] or ["chat"],
            "context": f"Maya talks about living in {cities[0]}." if cities else "Small talk.",
            "tags": ["residence"] if cities else ["smalltalk"],
        }
    elif "memory evolution agent" in prompt:
        ids = re.findall(r"memory_id:(\S+)\t", prompt)
        n = int(re.search(r"The number of neighbors is (\d+)\.", prompt).group(1))
        assert n == len(ids)
        out = {
            "should_evolve": True,
            "actions": ["strengthen", "update_neighbor"],
            "suggested_connections": ids,
            "tags_to_update": ["residence", "linked"],
            "new_context_neighborhood": ["Earlier conversation about where Maya lives."] * n,
            "new_tags_neighborhood": [["residence", "history"]] * n,
        }
    else:
        raise AssertionError(f"unexpected prompt: {prompt[:200]}")
    return {
        "id": "chatcmpl-amem",
        "object": "chat.completion",
        "created": 0,
        "model": body.get("model"),
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": json.dumps(out)}}],
        "usage": {"prompt_tokens": 300, "completion_tokens": 60, "total_tokens": 360, "cost": 0.0002},
    }


@pytest.fixture
def amem_lib(monkeypatch):
    pytest.importorskip("chromadb")
    pytest.importorskip("agentic_memory.memory_system")
    import agentic_memory.retrievers as retrievers

    def no_model(*a, **k):
        raise AssertionError("A-MEM's sentence-transformers embedding function must not be built")

    monkeypatch.setattr(retrievers, "SentenceTransformerEmbeddingFunction", no_model)
    return retrievers


@pytest.fixture
def llm_server():
    srv = FakeOpenAI().start()
    srv.chat_reply = amem_reply
    yield srv
    srv.stop()


def make_amem(srv, **options):
    import httpx
    from openai import OpenAI

    a = AMemAdapter(**{"llm": LLM, "run_id": "r1", **options})
    a._openai_client = lambda: OpenAI(api_key="test-not-a-key", base_url=srv.base_url, max_retries=0,
                                      http_client=httpx.Client(trust_env=False))
    embedded = []
    a._embed_fn = lambda: (lambda texts: embedded.extend(texts) or bag_of_words(texts))
    a.setup()
    return a, embedded


def chat_requests(srv):
    return [r for r in srv.requests if r["path"].endswith("/chat/completions")]


@pytest.mark.parametrize("evo_threshold", [100, 1])
def test_real_amem_flow(monkeypatch, amem_lib, llm_server, evo_threshold):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    a, embedded = make_amem(llm_server, evo_threshold=evo_threshold)
    root = Path(a._root)

    scenario = make_scenario()
    a.start_scenario(scenario)
    store = Path(a._scenario_dir)
    assert store.parent == root and store.name == "r1_move_01" and store.is_dir()
    for s in scenario.sessions:
        a.ingest_session(s)
    a.finish_ingest()

    reqs = chat_requests(llm_server)
    # note 1: analysis only; notes 2 and 3: analysis + evolution against their neighbours
    assert len(reqs) == 5
    body = reqs[0]["body"]
    assert reqs[0]["auth"] == "Bearer test-not-a-key"
    assert body["model"] == SLUG and body["response_format"]["type"] == "json_schema"
    assert body["provider"] == {"require_parameters": True}
    assert body["messages"][0] == {"role": "system", "content": "You must respond with a JSON object."}
    assert "[2026-03-14] Maya: I live in Boston." in body["messages"][-1]["content"]
    evo = reqs[4]["body"]["messages"][-1]["content"]
    assert "talk start time:202603141200" in evo and "[2026-03-14] Assistant: Nice city!" in evo

    assert a.usage == {"prompt_tokens": 1500, "completion_tokens": 300, "calls": 5, "cost_usd": 0.001}
    assert a.last_ingest == {"notes": 3, "llm_calls": 5, "llm_errors": 0, "evolutions": 2, "links": 3}
    notes = {n.content: n for n in a._system.memories.values()}
    seattle = notes["[2026-05-02] Maya: I just moved to Seattle."]
    assert seattle.timestamp == "202605021200" and seattle.keywords == ["seattle"]
    assert seattle.tags == ["residence", "linked"] and len(seattle.links) == 2
    # A-MEM indexes the note text plus its context, keywords and tags
    assert any(t.startswith("[2026-05-02] Maya: I just moved to Seattle. context: ") and "keywords: seattle" in t
               for t in embedded)

    res = a.retrieve("Where does Maya live?")
    assert sorted(res.items) == [
        "[2026-03-14] Assistant: Nice city! (context: Earlier conversation about where Maya lives.; "
        "tags: residence, history)",
        "[2026-03-14] Maya: I live in Boston. (context: Earlier conversation about where Maya lives.; "
        "tags: residence, history)",
        "[2026-05-02] Maya: I just moved to Seattle. (context: Maya talks about living in Seattle.; "
        "tags: residence, linked)",
    ]
    assert res.context.startswith("- [") and res.native_answer is None
    assert res.meta["search"] == "agentic" and len(res.meta["ids"]) == 3
    assert a._system.retriever.collection.count() == 3

    # another scenario gets its own store; end_scenario deletes it
    a.start_scenario(make_scenario("move-02"))
    assert not store.exists()
    assert a.retrieve("Where does Maya live?").items == []
    other = Path(a._scenario_dir)
    a.end_scenario()
    assert not other.exists()
    a.teardown()
    assert not root.exists()


def test_real_amem_options(monkeypatch, amem_lib, llm_server, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    a, _ = make_amem(llm_server, root_dir=str(tmp_path / "amem"), include_assistant=False, show_metadata=False,
                     search="vector", top_k=1, require_parameters=False)
    scenario = make_scenario()
    a.start_scenario(scenario)
    for s in scenario.sessions:
        a.ingest_session(s)
    a.finish_ingest()
    assert a.last_ingest["notes"] == 2  # assistant turn skipped
    assert all("provider" not in r["body"] for r in chat_requests(llm_server))
    res = a.retrieve("Where does Maya live now after she moved to Seattle?")
    assert res.items == ["[2026-05-02] Maya: I just moved to Seattle."] and res.meta["search"] == "vector"
    a.end_scenario()
    a.teardown()
    assert (tmp_path / "amem").exists()  # a root_dir you passed is never deleted


def test_real_amem_all_llm_calls_failing(monkeypatch, amem_lib, llm_server):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")

    def broken(body):
        raise RuntimeError("upstream down")

    llm_server.chat_reply = broken
    a, _ = make_amem(llm_server)
    a.start_scenario(make_scenario())
    a.ingest_session(make_scenario().sessions[0])
    assert a.last_ingest["notes"] == 2 and a.last_ingest["llm_errors"] == 3
    with pytest.raises(RuntimeError, match="all 3 LLM calls failed"):
        a.finish_ingest()
    assert a.usage["calls"] == 0
    a.end_scenario()
    a.teardown()


def test_real_amem_unusable_replies_and_swallowed_search_errors(monkeypatch, amem_lib, llm_server):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")

    def empty(body):  # what a reasoning model that ran out of tokens returns
        reply = amem_reply(body)
        reply["choices"][0]["message"]["content"] = ""
        reply["choices"][0]["finish_reason"] = "length"
        return reply

    llm_server.chat_reply = empty
    a, _ = make_amem(llm_server)
    a.start_scenario(make_scenario())
    a.ingest_session(make_scenario().sessions[0])
    assert a.last_ingest["notes"] == 2 and a.last_ingest["llm_errors"] == 3
    with pytest.raises(RuntimeError, match="empty completion"):
        a.finish_ingest()

    def broken_search(query, k=5):
        raise ValueError("index unreadable")

    monkeypatch.setattr(a._system.retriever, "search", broken_search)
    with pytest.raises(ValueError, match="index unreadable"):
        a.retrieve("Where does Maya live?")  # search_agentic alone would return []
    a.end_scenario()
    a.teardown()


def test_real_amem_needs_fastembed_for_local_embeddings(monkeypatch, amem_lib):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    monkeypatch.setitem(sys.modules, "fastembed", None)
    with pytest.raises(AdapterUnavailable, match="fastembed"):
        AMemAdapter(llm=LLM).setup()
