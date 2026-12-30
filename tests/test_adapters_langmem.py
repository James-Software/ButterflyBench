"""LangMem adapter: OpenRouter LLM + local embeddings + LangGraph InMemoryStore.

* Plain tests run anywhere (no langmem needed): registry-independent import,
  environment and install-hint errors, usage counting and rendering helpers.
* Real-library tests run only where langmem is installed
  (``pytest.importorskip``). They drive the real ``MemoryStoreManager``,
  trustcall and ``ChatOpenAI`` against the fake OpenAI-compatible server in
  ``fake_openai_server.py`` with a hashed bag-of-words embedder, so no network
  and no model download is needed.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import sys
from types import SimpleNamespace

import pytest

from butterflybench.adapters.base import AdapterUnavailable, MemoryAdapter
from butterflybench.schema import Probe, Scenario, Session, Turn

sys.path.insert(0, os.path.dirname(__file__))
from fake_openai_server import FakeOpenAI  # noqa: E402

KEYS = ["OPENROUTER_API_KEY", "OPENAI_API_KEY", "BUTTERFLYBENCH_LLM"]
SLUG = "deepseek/deepseek-v4.1-flash"
LLM = f"openrouter:{SLUG}"
KEY = "test-not-a-key"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    # LangSmith tracing would try to reach the network.
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")


def make_adapter(**options):
    from butterflybench.adapters.langmem_adapter import LangMemAdapter

    return LangMemAdapter(**options)


def test_memories_are_embedded_one_at_a_time_and_cut_to_a_length():
    from butterflybench.adapters.langmem_adapter import MAX_EMBED_TOKENS, bounded_embed_fn

    calls, limits = [], []
    tokenizer = SimpleNamespace(enable_truncation=lambda max_length: limits.append(max_length))
    embedder = SimpleNamespace(
        _load=lambda: SimpleNamespace(model=SimpleNamespace(tokenizer=tokenizer)),
        embed=lambda texts: calls.append(texts) or [[float(len(t))] for t in texts],
    )
    embed = bounded_embed_fn(embedder)
    assert embed(["a", "bbb"]) == [[1.0], [3.0]] and embed([]) == []
    assert calls == [["a"], ["bbb"]] and limits == [MAX_EMBED_TOKENS]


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
                turns=[
                    Turn("user", "I live in Boston."),
                    Turn("assistant", "Nice city!"),
                    Turn("user", "I drive a red Honda."),
                    Turn("user", "I am vegetarian."),
                ],
            ),
            Session(id="s2", date="2026-05-02", kind="update", turns=[Turn("user", "I just moved to Seattle.")]),
            Session(id="s3", date="2026-05-20", kind="filler", turns=[Turn("user", "I sold my car last week.")]),
            Session(id="s4", date="2026-05-21", kind="filler", turns=[]),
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


# ================================================================ no langmem needed
def test_module_imports_without_langmem(monkeypatch):
    for mod in ("langmem", "langchain_openai", "langgraph.store.memory"):
        monkeypatch.setitem(sys.modules, mod, None)
    import butterflybench.adapters.langmem_adapter as la

    la = importlib.reload(la)
    assert la.LangMemAdapter.name == "langmem"
    assert la.LangMemAdapter.required_env == ("OPENROUTER_API_KEY",)
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    a = la.LangMemAdapter(llm=LLM)
    with pytest.raises(AdapterUnavailable, match=r"langmem==0\.0\.30"):
        a.setup()


def test_setup_needs_key_and_model(monkeypatch):
    with pytest.raises(AdapterUnavailable, match="OPENROUTER_API_KEY"):
        make_adapter(llm=LLM).setup()
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    with pytest.raises(AdapterUnavailable, match="BUTTERFLYBENCH_LLM"):
        make_adapter().setup()


def test_llm_option_env_and_defaults(monkeypatch):
    monkeypatch.setenv("BUTTERFLYBENCH_LLM", "openrouter:openai/gpt-6-luna")
    a = make_adapter()
    assert a.llm == "openai/gpt-6-luna"
    assert make_adapter(llm=LLM).llm == SLUG  # option wins over env
    with pytest.raises(ValueError, match="openrouter:<model slug>"):
        make_adapter(llm=SLUG)
    assert (a.top_k, a.query_limit, a.max_steps) == (10, 5, 1)
    assert a.enable_inserts is True and a.enable_deletes is False
    assert a.embedding_model == "perplexity-ai/pplx-embed-v1-0.6b"
    assert a._embedding_dims() == 1024


def test_chat_model_kwargs(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    assert make_adapter(llm=LLM).chat_model_kwargs() == {
        "model": SLUG,
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": KEY,
        "use_responses_api": False,
    }
    assert make_adapter(llm=LLM, max_tokens=4000).chat_model_kwargs()["max_tokens"] == 4000
    assert make_adapter(llm=LLM, temperature=0).chat_model_kwargs()["temperature"] == 0.0


def test_usage_handler_reads_llm_output_and_usage_metadata():
    from butterflybench.adapters.langmem_adapter import make_usage_handler
    from butterflybench.adapters.selfhosted import UsageCounter

    c = UsageCounter()
    h = make_usage_handler(object, c)
    h.on_llm_end(SimpleNamespace(llm_output={"token_usage": {"prompt_tokens": 10, "completion_tokens": 5,
                                                             "cost": 0.25}}, generations=[]))
    msg = SimpleNamespace(usage_metadata={"input_tokens": 3, "output_tokens": 4})
    h.on_llm_end(SimpleNamespace(llm_output=None, generations=[[SimpleNamespace(message=msg)]]))
    h.on_llm_end(SimpleNamespace(llm_output={}, generations=[]))
    assert c.usage == {"prompt_tokens": 13, "completion_tokens": 9, "calls": 3, "cost_usd": 0.25}


def test_memory_text():
    from butterflybench.adapters.langmem_adapter import memory_text

    assert memory_text({"kind": "Memory", "content": {"content": "Maya lives\n in Seattle"}}) == "Maya lives in Seattle"
    assert memory_text({"kind": "Other", "content": {"b": 1, "a": "x"}}) == '{"a": "x", "b": 1}'
    assert memory_text({"kind": "Memory", "content": "plain"}) == "plain"
    assert memory_text({"kind": "Memory", "content": {"content": ""}}) == ""


def test_embeddings_wrapper():
    from butterflybench.adapters.langmem_adapter import make_embeddings

    emb = make_embeddings(object, lambda texts: [[float(len(t))] for t in texts])
    assert emb.embed_documents(["a", "bb"]) == [[1.0], [2.0]]
    assert emb.embed_query("abc") == [3.0]


# ================================================================ real langmem, fake LLM + embedder
class MemoryFakeOpenAI(FakeOpenAI):
    """Answers LangMem's extraction prompts about Maya with trustcall tool calls.

    * no existing memories: one ``Memory`` call per stated fact;
    * a move with an existing city memory: ``PatchDoc`` replacing its content;
    * a sold car with an existing car memory: ``RemoveDoc`` (when offered).
    """

    FACTS = (
        (r"I live in (\w+)", "Maya lives in {0} (as of {d})"),
        (r"I drive a ([\w ]+?)\.", "Maya drives a {0} (as of {d})"),
        (r"I am (vegetarian)", "Maya is {0} (as of {d})"),
    )

    def chat_reply(self, body: dict) -> dict:
        msgs = body.get("messages") or []
        tools = {t.get("function", {}).get("name") for t in body.get("tools") or []}
        text = "\n".join(m["content"] if isinstance(m.get("content"), str) else "" for m in msgs)
        m = re.search(r"<session_[^>]*>\n(.*?)\n</session_", text, re.S)
        lines = re.findall(r"\[(\d{4}-\d\d-\d\d)\] ([^\n]+)", m.group(1) if m else "")
        existing = re.findall(r'<instance id=(\S+) schema_type="Memory">\n(.*?)\n</instance>', text, re.S)
        calls = []
        for d, said in lines:
            for pattern, template in self.FACTS:
                if (hit := re.search(pattern, said)) and "Memory" in tools:
                    calls.append(("Memory", {"content": template.format(hit.group(1), d=d)}))
            if (hit := re.search(r"moved to (\w+)", said)) and "PatchDoc" in tools:
                for doc_id, doc in existing:
                    if "lives in" in doc:
                        value = f"Maya lives in {hit.group(1)} (moved {d}; before that Boston)"
                        calls.append(("PatchDoc", {"json_doc_id": doc_id, "planned_edits": "replace the city",
                                                   "patches": [{"op": "replace", "path": "/content", "value": value}]}))
            if "sold my car" in said and "RemoveDoc" in tools:
                calls += [("RemoveDoc", {"json_doc_id": doc_id}) for doc_id, doc in existing if "drives" in doc]
        n = len(self.requests)
        message = {"role": "assistant", "content": None if calls else "Nothing to record."}
        if calls:
            message["tool_calls"] = [
                {"id": f"call_{n}_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                for i, (name, args) in enumerate(calls)
            ]
        return {
            "id": f"chatcmpl-{n}",
            "object": "chat.completion",
            "created": 0,
            "model": body.get("model"),
            "choices": [{"index": 0, "finish_reason": "tool_calls" if calls else "stop", "message": message}],
            "usage": {"prompt_tokens": 300, "completion_tokens": 40, "total_tokens": 340, "cost": 0.0005},
        }


@pytest.fixture
def server():
    srv = MemoryFakeOpenAI().start()
    yield srv
    srv.stop()


def real_adapter(monkeypatch, server, **options):
    pytest.importorskip("langmem")
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    a = make_adapter(**{"llm": LLM, "run_id": "run.7", **options})
    a._llm_base_url = lambda: server.base_url
    embedded = []
    a._embed_fn = lambda: (lambda texts: embedded.append(list(texts)) or bag_of_words(texts))
    a.setup()
    return a, embedded


def chat_requests(server):
    return [r for r in server.requests if r["path"].endswith("/chat/completions")]


def test_real_langmem_flow(monkeypatch, server):
    a, embedded = real_adapter(monkeypatch, server, enable_deletes=True)
    assert isinstance(a, MemoryAdapter)
    scenario = make_scenario()

    a.start_scenario(scenario)
    assert a._ns == ("butterflybench", "run_7_move_01")  # "." is not allowed in a namespace label
    for s in scenario.sessions:
        a.ingest_session(s)
    a.finish_ingest()

    reqs = chat_requests(server)
    assert len(reqs) == 3  # one extraction call per non-empty session
    first = reqs[0]["body"]
    assert first["model"] == SLUG and "temperature" not in first  # the model's own default
    assert reqs[0]["auth"] == f"Bearer {KEY}"
    prompt = "\n".join(m["content"] for m in first["messages"] if isinstance(m.get("content"), str))
    assert "[2026-03-14] I live in Boston." in prompt and "[2026-03-14] Nice city!" in prompt
    assert {t["function"]["name"] for t in first["tools"]} == {"Memory"}
    # later sessions see the stored memories and may patch or remove them
    assert {t["function"]["name"] for t in reqs[2]["body"]["tools"]} == {"Memory", "PatchDoc", "RemoveDoc"}
    assert a.last_ingest == {"sessions": 3, "puts": 4}  # 3 inserts + 1 patch; the removal is a delete
    assert embedded  # the local embedder indexed the memories

    res = a.retrieve("Where does Maya live?")
    assert sorted(res.items) == [
        "Maya is vegetarian (as of 2026-03-14)",
        "Maya lives in Seattle (moved 2026-05-02; before that Boston)",
    ]
    ranked = a.retrieve("Which city does Maya live in? Maya lives in")
    assert ranked.items[0].startswith("Maya lives in Seattle")  # the closest memory comes first
    assert res.context == "\n".join(f"- {t}" for t in res.items)
    assert res.native_answer is None
    assert res.meta["namespace"] == ["butterflybench", "run_7_move_01"] and len(res.meta["scores"]) == 2
    assert a.usage == {"prompt_tokens": 900, "completion_tokens": 120, "calls": 3, "cost_usd": 0.0015}

    # top_k caps the hits
    a.top_k = 1
    assert len(a.retrieve("Where does Maya live?").items) == 1
    a.top_k = 10

    # another scenario's namespace is empty, and end_scenario deletes this one
    a.start_scenario(make_scenario("move-02"))
    assert a.retrieve("Where does Maya live?").items == []
    a.end_scenario()
    a.start_scenario(scenario)
    a.end_scenario()
    a.start_scenario(scenario)
    assert a.retrieve("Where does Maya live?").items == []
    a.end_scenario()
    a.teardown()
    assert a._loop is None


def test_real_langmem_without_deletes(monkeypatch, server):
    a, _ = real_adapter(monkeypatch, server, enable_deletes=False, top_k=5)
    scenario = make_scenario()
    a.start_scenario(scenario)
    for s in scenario.sessions:
        a.ingest_session(s)
    reqs = chat_requests(server)
    assert {t["function"]["name"] for t in reqs[2]["body"]["tools"]} == {"Memory", "PatchDoc"}
    res = a.retrieve("Where does Maya live?")
    assert sorted(res.items) == [
        "Maya drives a red Honda (as of 2026-03-14)",  # no RemoveDoc offered, so it stays
        "Maya is vegetarian (as of 2026-03-14)",
        "Maya lives in Seattle (moved 2026-05-02; before that Boston)",
    ]
    a.end_scenario()
    a.teardown()


def test_session_messages_date_prefix():
    s = make_scenario().sessions[0]
    assert make_adapter(llm=LLM).session_messages(s)[:2] == [
        {"role": "user", "content": "[2026-03-14] I live in Boston."},
        {"role": "assistant", "content": "[2026-03-14] Nice city!"},
    ]
    assert make_adapter(llm=LLM, date_prefix=False).session_messages(s)[0] == {
        "role": "user", "content": "I live in Boston."}


def test_real_langmem_fastembed_hint(monkeypatch):
    pytest.importorskip("langmem")
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    monkeypatch.setitem(sys.modules, "fastembed", None)
    with pytest.raises(AdapterUnavailable, match="fastembed"):
        make_adapter(llm=LLM).setup()
