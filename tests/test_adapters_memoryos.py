"""MemoryOS adapter (BAI-LAB/MemoryOS, in-process).

* Tests without the library run anywhere: registry-free construction, option
  checks, turn pairing, and ``AdapterUnavailable`` when MemoryOS or one of its
  dependencies is missing.
* Real-library tests run only where MemoryOS can be loaded: ``MEMORYOS_SRC``
  points at the ``memoryos-pypi`` directory of a BAI-LAB/MemoryOS checkout (or
  a ``memoryos`` package is importable), and ``faiss`` / ``openai`` are
  installed. They drive the real ``Memoryos`` pipeline against
  ``fake_openai_server.FakeOpenAI`` with a bag-of-words embedder: no network,
  no model download.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import types
from pathlib import Path

import pytest

import butterflybench.adapters.memoryos_adapter as ma
from butterflybench.adapters.base import AdapterUnavailable
from butterflybench.schema import Probe, Scenario, Session, Turn

sys.path.insert(0, os.path.dirname(__file__))
from fake_openai_server import FakeOpenAI  # noqa: E402

SLUG = "deepseek/deepseek-v4.1-flash"
LLM = f"openrouter:{SLUG}"
KEYS = ["OPENROUTER_API_KEY", "BUTTERFLYBENCH_LLM"]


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
            Session(id="s1", date="2026-03-14", kind="background",
                    turns=[Turn("user", "I live in Boston."), Turn("assistant", "Nice city!")]),
            Session(id="s2", date="2026-04-01", kind="background",
                    turns=[Turn("user", "I adopted a cat named Miso."), Turn("assistant", "Cute!")]),
            Session(id="s3", date="2026-05-02", kind="update", turns=[Turn("user", "I just moved to Seattle.")]),
        ],
        probes=[Probe(id="p1", question="Where does Maya live?", kind="direct", hop=0, answers=["Seattle"])],
    )


def bag_of_words(texts, dims=256):
    """Deterministic fake embedding: hashed bag of words, unit length."""
    out = []
    for t in texts:
        v = [0.0] * dims
        for w in re.findall(r"\w+", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dims] += 1.0
        n = sum(x * x for x in v) ** 0.5 or 1.0
        out.append([x / n for x in v])
    return out


# ================================================================ without the library
def test_options_and_env(monkeypatch):
    a = ma.MemoryOSAdapter(llm=LLM)
    assert a.name == "memoryos" and a.required_env == ("OPENROUTER_API_KEY",)
    assert a.llm == SLUG and a.top_k is None
    # MemoryOS's own retrieval defaults (Memoryos.__init__, Retriever.retrieve_context)
    assert (a.retrieval_queue_capacity, a.top_k_knowledge, a.top_k_sessions) == (7, 20, 5)
    assert a.short_term_capacity == 10 and a.mid_term_heat_threshold == 5.0
    assert a.embedding_model == "perplexity-ai/pplx-embed-v1-0.6b"
    assert a.base_url == "https://openrouter.ai/api/v1"
    b = ma.MemoryOSAdapter(llm=LLM, top_k=4, retrieval_queue_capacity=9)
    assert (b.retrieval_queue_capacity, b.top_k_knowledge) == (9, 4)
    monkeypatch.setenv("BUTTERFLYBENCH_LLM", "openrouter:openai/gpt-6-luna")
    assert ma.MemoryOSAdapter().llm == "openai/gpt-6-luna"
    with pytest.raises(ValueError, match="openrouter:<model slug>"):
        ma.MemoryOSAdapter(llm=SLUG)
    with pytest.raises(ValueError, match="at least 1"):
        ma.MemoryOSAdapter(llm=LLM, top_k=0)


def test_setup_needs_key_and_model(monkeypatch):
    with pytest.raises(AdapterUnavailable, match="OPENROUTER_API_KEY"):
        ma.MemoryOSAdapter(llm=LLM).setup()
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    with pytest.raises(AdapterUnavailable, match="BUTTERFLYBENCH_LLM"):
        ma.MemoryOSAdapter().setup()


def test_setup_without_library(monkeypatch, tmp_path):
    """The module imports without MemoryOS; setup raises AdapterUnavailable with the install hint."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    monkeypatch.delenv("MEMORYOS_SRC", raising=False)
    monkeypatch.setattr(ma, "_loaded", {})
    monkeypatch.setitem(sys.modules, "memoryos", None)
    with pytest.raises(AdapterUnavailable, match="MEMORYOS_SRC"):
        ma.MemoryOSAdapter(llm=LLM).setup()
    # a directory that is not memoryos-pypi (dependencies stubbed so this runs without them)
    for dep in ("numpy", "faiss", "openai"):
        monkeypatch.setitem(sys.modules, dep, types.ModuleType(dep))
    with pytest.raises(AdapterUnavailable, match="not MemoryOS's memoryos-pypi"):
        ma.MemoryOSAdapter(llm=LLM, memoryos_src=str(tmp_path)).setup()
    # a missing dependency is named
    monkeypatch.setitem(sys.modules, "faiss", None)
    with pytest.raises(AdapterUnavailable, match="faiss-cpu"):
        ma.MemoryOSAdapter(llm=LLM, memoryos_src=str(tmp_path)).setup()


def test_qa_pairs():
    s = Session(id="s", date="2026-01-02", kind="background", turns=[
        Turn("assistant", "Welcome."),
        Turn("user", "Hi."), Turn("user", "I live in Boston."), Turn("assistant", "Nice."),
        Turn("assistant", "Anything else?"), Turn("user", "No."),
    ])
    assert ma.qa_pairs(s) == [
        ("(no message)", "Welcome."),
        ("Hi.\nI live in Boston.", "Nice.\nAnything else?"),
        ("No.", "(no reply)"),
    ]


# ================================================================ real MemoryOS, fake LLM + embedder
def _need_memoryos():
    pytest.importorskip("numpy")
    pytest.importorskip("faiss")
    pytest.importorskip("openai")
    if not os.environ.get("MEMORYOS_SRC"):
        pytest.importorskip("memoryos")
    try:
        return ma.load_memoryos()
    except AdapterUnavailable as exc:
        pytest.skip(f"MemoryOS not loadable: {exc}")


CITIES = ("Boston", "Seattle")


class MemoryOSFakeLLM(FakeOpenAI):
    """Answers MemoryOS's prompts (picked by their system prompt) about Maya."""

    empty_continuity = False

    def chat_reply(self, body: dict) -> dict:
        msgs = body.get("messages") or []
        system = msgs[0]["content"] if msgs else ""
        user = msgs[-1]["content"] if msgs else ""
        cities = [c for c in CITIES if c in user]
        city = cities[-1] if cities else "somewhere"
        if "continuity detector" in system:
            text = "" if self.empty_continuity else "false"
        elif "meta-summary updater" in system:
            text = "Maya talks about home."
        elif "analyzing dialogue topics" in system:
            text = json.dumps([{"theme": "Home", "keywords": ["home", "city"], "content": f"Maya live city {city}"}])
        elif "user preference analysis" in system:
            text = "Travel Interest ( Medium ): Maya talks about the cities they live in."
        elif "knowledge extraction assistant" in system:
            text = (f"【User Private Data】\n- Maya lives in {city}: home city\n"
                    f"【Assistant Knowledge】\n- Assistant welcomed Maya to {city}")
        else:
            text = "Noted."
        return {
            "id": "chatcmpl-x", "object": "chat.completion", "created": 0, "model": body.get("model"),
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12, "cost": 0.0001},
        }


@pytest.fixture
def fake_llm(monkeypatch):
    srv = MemoryOSFakeLLM().start()
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(var, ",".join(filter(None, [os.environ.get(var), "127.0.0.1", "localhost"])))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    yield srv
    srv.stop()


def make_adapter(srv, **options):
    a = ma.MemoryOSAdapter(**{
        "llm": LLM, "run_id": "r1", "openrouter_base_url": srv.base_url,
        "short_term_capacity": 2, "mid_term_heat_threshold": 1.5, **options,
    })
    embedded = []
    a._embed_fn = lambda: (lambda texts: embedded.append(list(texts)) or bag_of_words(texts))
    return a, embedded


def test_real_memoryos_pipeline(fake_llm):
    pkg = _need_memoryos()
    a, embedded = make_adapter(fake_llm)
    a.setup()
    root = Path(a._root)
    assert pkg.utils.get_embedding == a.get_embedding
    assert pkg.mid_term.get_embedding == a.get_embedding and pkg.long_term.get_embedding == a.get_embedding

    scenario = make_scenario()
    a.start_scenario(scenario)
    user_dir = root / "r1_move_01" / "users" / "r1_move_01"
    for s in scenario.sessions:
        a.ingest_session(s)
    a.finish_ingest()
    assert a.last_ingest == {"pairs": 3}

    # the third pair pushed the first one to mid-term (continuity, meta, multi-summary), and the
    # mid-term session's heat crossed the threshold (profile + knowledge extraction)
    chats = [r for r in fake_llm.requests if r["path"].endswith("/chat/completions")]
    assert len(chats) == 5
    assert all(r["body"]["model"] == SLUG and r["auth"] == "Bearer test-not-a-key" for r in chats)
    assert not [r for r in fake_llm.requests if r["path"].endswith("/embeddings")]
    assert a.usage == {"prompt_tokens": 50, "completion_tokens": 10, "calls": 5, "cost_usd": 0.0005}
    assert embedded and all(len(batch) == 1 for batch in embedded)

    short = json.loads((user_dir / "short_term.json").read_text())
    assert [p["timestamp"] for p in short] == ["2026-04-01 12:00:00", "2026-05-02 12:00:00"]
    assert short[1]["user_input"] == "[2026-05-02] I just moved to Seattle."
    assert short[1]["agent_response"] == "[2026-05-02] (no reply)"
    mid = json.loads((user_dir / "mid_term.json").read_text())
    (session,) = mid["sessions"].values()
    assert session["summary"] == "Maya live city Boston"
    assert [p["analyzed"] for p in session["details"]] == [True]

    res = a.retrieve("Where does Maya live?")
    assert res.items == [
        "User: [2026-04-01] I adopted a cat named Miso. | Assistant: [2026-04-01] Cute!",
        "User: [2026-05-02] I just moved to Seattle. | Assistant: [2026-05-02] (no reply)",
        "User: [2026-03-14] I live in Boston. | Assistant: [2026-03-14] Nice city! "
        "(conversation overview: Maya talks about home.)",
        "Travel Interest ( Medium ): Maya talks about the cities they live in.",
        "Maya lives in Boston: home city",
        "Assistant welcomed Maya to Boston",
    ]
    assert res.context.startswith("[Recent conversation]\n- User: [2026-04-01]")
    headers = ["[Recent conversation]", "[Retrieved history]", "[User profile]", "[User knowledge]",
               "[Assistant knowledge]"]
    assert [res.context.index(h) for h in headers] == sorted(res.context.index(h) for h in headers)
    assert "[User profile]\nTravel Interest" in res.context and not res.meta["lines_dropped"]
    assert res.native_answer is None
    assert res.meta["mid_term_pages"] == 1 and res.meta["has_profile"] is True
    assert len(chats) == len([r for r in fake_llm.requests if r["path"].endswith("/chat/completions")])

    # a second scenario starts empty, and end_scenario deletes its files
    a.end_scenario()
    assert not (root / "r1_move_01").exists()
    a.start_scenario(make_scenario("move-02"))
    empty = a.retrieve("Where does Maya live?")
    assert empty.items == [] and empty.context == ""
    a.end_scenario()
    a.teardown()
    assert not root.exists()


def test_real_memoryos_top_k_and_options(fake_llm, tmp_path):
    _need_memoryos()
    a, _ = make_adapter(fake_llm, top_k=1, date_prefix=False, root_dir=str(tmp_path / "m"), keep_data=True)
    a.setup()
    a.start_scenario(make_scenario())
    for s in make_scenario().sessions:
        a.ingest_session(s)
    res = a.retrieve("Where does Maya live?")
    assert res.items[0] == "User: I adopted a cat named Miso. | Assistant: Cute!"
    assert res.meta["user_knowledge"] == 1 and res.meta["mid_term_pages"] == 1
    a.end_scenario()
    a.teardown()
    assert (tmp_path / "m" / "r1_move_01" / "users" / "r1_move_01" / "mid_term.json").exists()


def test_real_memoryos_strict_raises_on_empty_completion(fake_llm):
    _need_memoryos()
    fake_llm.empty_continuity = True
    a, _ = make_adapter(fake_llm)
    a.setup()
    scenario = make_scenario()
    a.start_scenario(scenario)
    a.ingest_session(scenario.sessions[0])
    a.ingest_session(scenario.sessions[1])
    with pytest.raises(RuntimeError, match="empty completion"):
        a.ingest_session(scenario.sessions[2])
    a.end_scenario()
    a.teardown()

    lenient, _ = make_adapter(fake_llm, strict=False)
    lenient.setup()
    lenient.start_scenario(scenario)
    for s in scenario.sessions:
        lenient.ingest_session(s)
    lenient.end_scenario()
    lenient.teardown()


def test_memoryos_raises_small_max_tokens():
    from types import SimpleNamespace

    from butterflybench.adapters.memoryos_adapter import _CountingCompletions

    seen = []

    class Inner:
        def create(self, **kw):
            seen.append(kw)
            msg = SimpleNamespace(content="true")
            return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=None)

    adapter = SimpleNamespace(min_max_tokens=4096, _llm_errors=[], _counter=SimpleNamespace(record=lambda r: None))
    _CountingCompletions(Inner(), adapter).create(model="m", max_tokens=10)
    _CountingCompletions(Inner(), adapter).create(model="m", max_tokens=8000)
    assert [k["max_tokens"] for k in seen] == [4096, 8000]
    adapter.min_max_tokens = 0
    _CountingCompletions(Inner(), adapter).create(model="m", max_tokens=10)
    assert seen[-1]["max_tokens"] == 10


def test_fit_keeps_every_section_within_budget():
    recent = ma._Section("Recent conversation", [f"old pair {i} " + "x" * 80 for i in range(30)], drop_oldest=True)
    pages = ma._Section("Retrieved history", [f"page {i} " + "y" * 80 for i in range(30)])
    profile = ma._Section("User profile", ["Lives in Seattle.", "Has a cat."], bullets=False)
    know = ma._Section("User knowledge", ["Maya lives in Seattle"])
    text = ma._fit([recent, pages, profile, know], 1500)
    assert len(text) <= 1500
    # the two long sections were trimmed (oldest pairs, lowest-ranked pages); the short ones are whole
    assert "old pair 29" in text and "old pair 0 " not in text
    assert "page 0 " in text and "page 29" not in text
    assert text.endswith("[User profile]\nLives in Seattle.\nHas a cat.\n\n[User knowledge]\n- Maya lives in Seattle")
    assert recent.dropped and pages.dropped and not profile.dropped and not know.dropped
    assert ma._fit([ma._Section("Empty", [])], 10) == ""


def test_real_memoryos_swallowed_retrieval_error_raises(fake_llm):
    _need_memoryos()
    a, _ = make_adapter(fake_llm)
    a.setup()
    a.start_scenario(make_scenario())
    for s in make_scenario().sessions:
        a.ingest_session(s)

    def broken(text, *args, **kwargs):
        raise OSError("embedder gone")

    a._embed = lambda texts: broken(texts)
    a._cache.clear()
    # retrieve_context turns each failed search into [] and only prints the error
    with pytest.raises(RuntimeError, match="Error in retrieval task .*embedder gone"):
        a.retrieve("Where does Maya live now?")
    a.strict = False
    res = a.retrieve("Where does Maya live now?")
    assert res.meta["mid_term_pages"] == 0 and res.meta["user_knowledge"] == 0
    a.end_scenario()
    a.teardown()
