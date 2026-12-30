"""Self-hosted adapters (mem0-oss, graphiti): OpenRouter LLM + local embeddings.

Two kinds of tests:

* Fake-SDK tests run anywhere (no mem0, graphiti-core or fastembed needed):
  they check what the adapters send to the libraries.
* Real-store tests run only where the SDKs are installed
  (``pytest.importorskip``). They drive the real Mem0 ``Memory`` (local Qdrant +
  SQLite) and the real ``Graphiti`` (embedded Relate graph) with a fake LLM and
  a fake embedder, so no network and no model download is needed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from butterflybench.adapters import ADAPTERS, get_adapter
from butterflybench.adapters.base import AdapterUnavailable, MemoryAdapter
from butterflybench.schema import Probe, Scenario, Session, Turn

# Never send library telemetry from tests (both libraries read these at import).
os.environ.setdefault("MEM0_TELEMETRY", "False")
os.environ.setdefault("GRAPHITI_TELEMETRY_ENABLED", "false")

KEYS = ["OPENROUTER_API_KEY", "OPENAI_API_KEY", "BUTTERFLYBENCH_LLM", "MEM0_API_KEY"]
SLUG = "deepseek/deepseek-v4.1-flash"
LLM = f"openrouter:{SLUG}"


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


def drive(adapter: MemoryAdapter, scenario: Scenario):
    adapter.start_scenario(scenario)
    for s in scenario.sessions:
        adapter.ingest_session(s)
    adapter.finish_ingest()
    results = [adapter.retrieve(p.question) for p in scenario.probes]
    adapter.end_scenario()
    return results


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


def chat_response(content: str, prompt_tokens=100, completion_tokens=20, cost=0.0005):
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, cost=cost)
    msg = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


@pytest.fixture
def fake_fastembed(monkeypatch):
    """A stand-in ``fastembed`` package with just what ``selfhosted`` touches."""
    fe = types.ModuleType("fastembed")
    registry = [{"model": "BAAI/bge-small-en-v1.5", "dim": 384}]

    class TextEmbedding:
        @staticmethod
        def list_supported_models():
            return list(registry)

        @staticmethod
        def add_custom_model(**kw):
            registry.append({"model": kw["model"], "dim": kw["dim"], **kw})

    fe.TextEmbedding = TextEmbedding
    common = types.ModuleType("fastembed.common")
    md = types.ModuleType("fastembed.common.model_description")
    md.ModelSource = lambda **kw: kw
    md.PoolingType = SimpleNamespace(DISABLED="disabled")
    monkeypatch.setitem(sys.modules, "fastembed", fe)
    monkeypatch.setitem(sys.modules, "fastembed.common", common)
    monkeypatch.setitem(sys.modules, "fastembed.common.model_description", md)
    fe.registry = registry
    return fe


# ================================================================ registry / env
def test_registry_has_selfhosted_adapters():
    assert ADAPTERS["mem0-oss"] == "butterflybench.adapters.mem0_adapter:Mem0OSSAdapter"
    assert ADAPTERS["graphiti"] == "butterflybench.adapters.graphiti_adapter:GraphitiAdapter"
    assert get_adapter("mem0-oss").mode == "oss"
    assert get_adapter("mem0").mode == "hosted"


@pytest.mark.parametrize(
    "name,options,missing",
    [
        ("mem0-oss", {}, "OPENAI_API_KEY"),
        ("mem0-oss", {"llm": LLM}, "OPENROUTER_API_KEY"),
        ("mem0", {"mode": "oss", "llm": LLM}, "OPENROUTER_API_KEY"),
        ("graphiti", {"llm": LLM}, "OPENROUTER_API_KEY"),
        ("graphiti", {}, "OPENROUTER_API_KEY"),
    ],
)
def test_setup_raises_when_env_missing(name, options, missing):
    with pytest.raises(AdapterUnavailable, match=missing):
        get_adapter(name, **options).setup()


def test_llm_option_and_env_default(monkeypatch):
    assert get_adapter("mem0-oss", llm=LLM).llm == SLUG
    monkeypatch.setenv("BUTTERFLYBENCH_LLM", "openrouter:openai/gpt-6-luna")
    assert get_adapter("mem0-oss").llm == "openai/gpt-6-luna"
    assert get_adapter("mem0-oss").required_env == ("OPENROUTER_API_KEY",)
    assert get_adapter("graphiti").llm == "openai/gpt-6-luna"
    assert get_adapter("graphiti", llm=LLM).llm == SLUG  # option wins over env
    for name in ("mem0-oss", "graphiti"):
        with pytest.raises(ValueError, match="openrouter:<model slug>"):
            get_adapter(name, llm="deepseek/deepseek-v4.1-flash")
    with pytest.raises(ValueError, match="mode='oss'"):
        get_adapter("mem0", llm=LLM)


def test_mem0_oss_refuses_openrouter_key_without_model(monkeypatch, fake_fastembed):
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    with pytest.raises(AdapterUnavailable, match="llm='openrouter:<slug>'"):
        get_adapter("mem0-oss").setup()


def test_graphiti_needs_a_model(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    with pytest.raises(AdapterUnavailable, match="BUTTERFLYBENCH_LLM"):
        get_adapter("graphiti").setup()


def test_selfhosted_install_hints(monkeypatch, fake_fastembed):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    monkeypatch.setitem(sys.modules, "mem0", None)
    with pytest.raises(AdapterUnavailable, match=r"mem0ai\[nlp\]"):
        get_adapter("mem0-oss", llm=LLM, root_dir=None).setup()
    for mod in ("graphiti_core", "graphiti_core.driver.relate_driver"):
        monkeypatch.setitem(sys.modules, mod, None)
    with pytest.raises(AdapterUnavailable, match=r"graphiti-core\[relate\]"):
        get_adapter("graphiti", llm=LLM).setup()
    monkeypatch.setitem(sys.modules, "fastembed", None)
    with pytest.raises(AdapterUnavailable, match="fastembed"):
        get_adapter("graphiti", llm=LLM).setup()


def test_pplx_registration_matches_cognee(fake_fastembed):
    from butterflybench.adapters.selfhosted import PPLX_EMBED_MODEL, embedding_dims, register_pplx_embed

    register_pplx_embed()
    register_pplx_embed()  # idempotent
    (entry,) = [m for m in fake_fastembed.registry if m["model"] == PPLX_EMBED_MODEL]
    assert entry["dim"] == 1024
    assert entry["model_file"] == "onnx/model_quantized.onnx"
    assert entry["output_name"] == "pooler_output" and entry["normalization"] is True
    assert embedding_dims(PPLX_EMBED_MODEL) == 1024
    assert embedding_dims("BAAI/bge-small-en-v1.5") == 384


def test_usage_counter_reads_openrouter_cost():
    from butterflybench.adapters.selfhosted import UsageCounter

    c = UsageCounter()
    c.record(chat_response("{}", 10, 5, cost=0.25))
    c.record({"usage": {"prompt_tokens": 1, "completion_tokens": 2}})
    c.record(SimpleNamespace(usage=None))
    assert c.usage == {"prompt_tokens": 11, "completion_tokens": 7, "calls": 3, "cost_usd": 0.25}


# ================================================================ mem0-oss (fake SDK)
class FakeMemory:
    instances: list = []

    def __init__(self, config):
        self.config = config
        self.calls = []
        FakeMemory.instances.append(self)

    @classmethod
    def from_config(cls, config):
        return cls(config)

    def add(self, messages, **kw):
        assert "timestamp" not in kw, "OSS Memory.add rejects timestamp"
        self.calls.append(("add", messages, kw))
        cb = self.config["llm"]["config"]["response_callback"]
        cb(None, chat_response("{}"), {})  # one extraction call per add
        return {"results": []}

    def search(self, query, **kw):
        assert "user_id" not in kw
        self.calls.append(("search", query, kw))
        return {
            "results": [
                {"memory": "Maya lives in Seattle", "created_at": "2026-05-02T12:00:00+00:00",
                 "updated_at": "2026-05-02T12:00:00+00:00", "score": 0.8},
                {"memory": "Maya lives in Boston", "created_at": "2026-03-14T12:00:00+00:00",
                 "updated_at": "2026-03-14T12:00:00+00:00", "score": 0.6},
            ]
        }

    def delete_all(self, **kw):
        self.calls.append(("delete_all", kw))

    def close(self):
        self.calls.append(("close",))


@pytest.fixture
def fake_mem0_oss(monkeypatch, fake_fastembed):
    FakeMemory.instances = []
    mod = types.ModuleType("mem0")
    mod.Memory = FakeMemory
    monkeypatch.setitem(sys.modules, "mem0", mod)
    monkeypatch.setenv("MEM0_DIR", "/nonexistent-not-used")
    return mod


def test_mem0_oss_config_and_flow(monkeypatch, fake_mem0_oss, fake_fastembed):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    a = get_adapter("mem0-oss", llm=LLM, run_id="r1")
    a.setup()
    (mem,) = FakeMemory.instances
    cfg = mem.config
    root = a._root
    assert root and os.path.isdir(root)
    llm = cfg["llm"]
    assert llm["provider"] == "openai"
    assert llm["config"]["model"] == SLUG
    assert llm["config"]["openrouter_base_url"] == "https://openrouter.ai/api/v1"
    assert llm["config"]["api_key"] == "test-not-a-key"
    assert cfg["embedder"] == {
        "provider": "fastembed",
        "config": {"model": "perplexity-ai/pplx-embed-v1-0.6b", "embedding_dims": 1024},
    }
    vs = cfg["vector_store"]
    assert vs["provider"] == "qdrant"
    assert vs["config"]["embedding_model_dims"] == 1024 and vs["config"]["on_disk"] is True
    assert vs["config"]["path"] == os.path.join(root, "qdrant")
    assert cfg["history_db_path"] == os.path.join(root, "history.db")
    assert os.environ["MEM0_TELEMETRY"].lower() == "false"
    # pplx-embed was registered with fastembed before Memory was built
    assert any(m["model"] == "perplexity-ai/pplx-embed-v1-0.6b" for m in fake_fastembed.registry)

    (res,) = drive(a, make_scenario())
    adds = [c for c in mem.calls if c[0] == "add"]
    assert len(adds) == 2
    assert adds[0][1] == [
        {"role": "user", "content": "[2026-03-14] I live in Boston."},
        {"role": "assistant", "content": "[2026-03-14] Nice city!"},
    ]
    kw = adds[0][2]
    assert kw["user_id"] == "r1_move_01" and kw["infer"] is True
    assert kw["metadata"] == {"session_id": "s1", "session_date": "2026-03-14",
                              "created_at": "2026-03-14T12:00:00+00:00"}
    (search,) = [c for c in mem.calls if c[0] == "search"]
    assert search[2] == {"filters": {"user_id": "r1_move_01"}, "top_k": 20, "threshold": 0.0}
    assert res.items == ["Maya lives in Seattle (created 2026-05-02)", "Maya lives in Boston (created 2026-03-14)"]
    assert res.native_answer is None and res.meta["mode"] == "oss"
    assert res.meta["search_features"] == {"bm25": None, "spacy": None}  # fake SDK: unknown
    assert mem.calls[-1] == ("delete_all", {"user_id": "r1_move_01"})
    assert a.usage == {"prompt_tokens": 200, "completion_tokens": 40, "calls": 2, "cost_usd": 0.001}

    a.teardown()
    assert mem.calls[-1] == ("close",)
    assert not os.path.exists(root)


def test_mem0_oss_refuses_search_without_bm25(monkeypatch, fake_mem0_oss):
    class Store:
        _has_bm25_slot = True

        def _get_bm25_encoder(self):
            return None  # Mem0's sentinel for "BM25 model failed to load"

    monkeypatch.setattr(FakeMemory, "vector_store", Store(), raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    with pytest.raises(AdapterUnavailable, match="bm25"):
        get_adapter("mem0-oss", llm=LLM, run_id="r1").setup()
    a = get_adapter("mem0-oss", llm=LLM, run_id="r1", require_hybrid_search=False)
    a.setup()
    assert a.search_features["bm25"] is False
    a.teardown()


def test_mem0_oss_without_llm_uses_openai_and_options(monkeypatch, fake_mem0_oss, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-key")
    a = get_adapter("mem0", mode="oss", root_dir=str(tmp_path / "m"), date_prefix=False,
                    use_timestamps=False, max_tokens=4000, top_k=3, run_id="r2")
    a.setup()
    (mem,) = FakeMemory.instances
    llm_cfg = mem.config["llm"]["config"]
    assert "model" not in llm_cfg and "api_key" not in llm_cfg  # Mem0's own OpenAI default
    assert llm_cfg["max_tokens"] == 4000
    drive(a, make_scenario())
    add = [c for c in mem.calls if c[0] == "add"][0]
    assert add[1][0]["content"] == "I live in Boston."
    assert "created_at" not in add[2]["metadata"]
    assert [c for c in mem.calls if c[0] == "search"][0][2]["top_k"] == 3
    a.teardown()
    assert (tmp_path / "m").exists()  # a root_dir you passed is never deleted


# ================================================================ graphiti (fake SDK)
class FakeGraphitiWorld:
    """Records what the adapter hands to Graphiti's classes."""

    def __init__(self):
        self.log = []
        self.edges, self.nodes = [], []
        world = self

        class EmbedderClient:
            pass

        class CrossEncoderClient:
            pass

        class LLMConfig:
            def __init__(self, **kw):
                self.kw = kw

        class OpenAIGenericClient:
            def __init__(self, config=None, client=None, max_tokens=16384, structured_output_mode="json_schema"):
                self.config, self.client = config, client
                self.max_tokens, self.structured_output_mode = max_tokens, structured_output_mode
                world.llm_client = self

        class LLMTransport:
            def __init__(self, client):
                self.client = client

            def model(self, id, **kw):
                return ("model", self.client, id, kw)

        class LLMRuntime:
            def __init__(self, model):
                self.model = model

        class RelateDriver:
            def __init__(self, database):
                self.database = database

        class Graphiti:
            def __init__(self, graph_driver, *, embedder, cross_encoder, llm_runtime, max_coroutines):
                self.driver = graph_driver
                self.embedder, self.cross_encoder = embedder, cross_encoder
                self.llm_runtime, self.max_coroutines = llm_runtime, max_coroutines
                world.graphiti = self

            async def build_indices_and_constraints(self):
                world.log.append(("build_indices",))

            async def add_episode(self, **kw):
                world.log.append(("add_episode", kw))
                # simulate one LLM call through the client the adapter built
                await world.llm_client.client.chat.completions.create(model="x", messages=[])
                await self.embedder.create_batch(["a", "b"])
                return SimpleNamespace(nodes=[1, 2], edges=[1])

            async def search(self, query, *, group_ids, scope="edges", limit, sim_min_score=0.6):
                world.log.append(("search", query, group_ids, scope, limit, sim_min_score))
                return SimpleNamespace(edges=list(world.edges) if "edges" in scope else [],
                                       nodes=list(world.nodes) if "nodes" in scope else [])

            async def close(self):
                world.log.append(("close",))

        async def clear_data(driver, group_ids=None):
            world.log.append(("clear_data", driver, group_ids))

        self.classes = {
            "Graphiti": Graphiti,
            "CrossEncoderClient": CrossEncoderClient,
            "RelateDriver": RelateDriver,
            "EmbedderClient": EmbedderClient,
            "LLMRuntime": LLMRuntime,
            "LLMTransport": LLMTransport,
            "LLMConfig": LLMConfig,
            "OpenAIGenericClient": OpenAIGenericClient,
            "EpisodeType": SimpleNamespace(message="message"),
            "clear_data": clear_data,
        }


class FakeAsyncOpenAI:
    def __init__(self):
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.base_url = "https://openrouter.ai/api/v1"

    async def _create(self, **kw):
        self.requests.append(kw)
        return chat_response("{}", 50, 10, cost=0.001)


@pytest.fixture
def fake_graphiti(monkeypatch, fake_fastembed):
    import butterflybench.adapters.graphiti_adapter as ga

    world = FakeGraphitiWorld()
    monkeypatch.setattr(ga, "_graphiti_classes", lambda: world.classes)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    return world


def make_graphiti(world, **options):
    a = get_adapter("graphiti", **{"llm": LLM, "run_id": "r1", **options})
    raw = FakeAsyncOpenAI()
    a._openai_client = lambda: raw
    embedded = []
    a._embed_fn = lambda: (lambda texts: embedded.append(list(texts)) or bag_of_words(texts))
    a.setup()
    return a, raw, embedded


def test_graphiti_setup_wiring(fake_graphiti):
    w = fake_graphiti
    a, raw, _ = make_graphiti(w)
    root = a._root
    assert w.graphiti.driver.database == os.path.join(root, "graph.relate")
    cfg = w.llm_client.config.kw
    assert cfg == {"api_key": "test-not-a-key", "base_url": "https://openrouter.ai/api/v1",
                   "model": SLUG, "small_model": SLUG}
    assert w.llm_client.structured_output_mode == "json_schema"
    assert w.llm_client.max_tokens == 16384  # Graphiti's own default untouched
    kind, client, model_id, kw = w.graphiti.llm_runtime.model
    assert client is w.llm_client and model_id == SLUG and kw == {}
    assert w.graphiti.max_coroutines == 4
    assert w.log == [("build_indices",)]
    assert os.environ["GRAPHITI_TELEMETRY_ENABLED"] == "false"
    a.teardown()
    assert w.log[-1] == ("close",) and not os.path.exists(root)


def test_graphiti_flow_and_rendering(fake_graphiti):
    w = fake_graphiti
    w.edges = [
        SimpleNamespace(fact="Maya lives in Seattle", valid_at=datetime(2026, 5, 2, 12, tzinfo=timezone.utc),
                        invalid_at=None, expired_at=None),
        SimpleNamespace(fact="Maya lives in Boston", valid_at=datetime(2026, 3, 14, 12, tzinfo=timezone.utc),
                        invalid_at=datetime(2026, 5, 2, 12, tzinfo=timezone.utc),
                        expired_at=datetime(2026, 12, 28, 9, tzinfo=timezone.utc)),
        SimpleNamespace(fact="Maya likes tea", valid_at=None, invalid_at=None,
                        expired_at=datetime(2026, 12, 28, 9, tzinfo=timezone.utc)),
        SimpleNamespace(fact="", valid_at=None, invalid_at=None, expired_at=None),
    ]
    w.nodes = [SimpleNamespace(name="Maya", summary="Maya is vegan\nsince May 2026."),
               SimpleNamespace(name="Seattle", summary="")]
    a, raw, embedded = make_graphiti(w, top_k=7, run_id="run.7")
    (res,) = drive(a, make_scenario())
    eps = [e[1] for e in w.log if e[0] == "add_episode"]
    assert len(eps) == 2
    assert eps[0]["episode_body"] == "Maya: I live in Boston.\nAssistant: Nice city!"
    assert eps[0]["reference_time"] == datetime(2026, 3, 14, 12, tzinfo=timezone.utc)
    assert eps[0]["group_id"] == "run_7_move_01"  # "." is not allowed in a group id
    assert eps[0]["source"] == "message" and eps[0]["name"] == "run_7_move_01_s1"
    assert eps[1]["source_description"] == "chat session on 2026-05-02"
    # sim_min_score 0, not Graphiti's default 0.6, which drops most matches with the local embedding model
    assert ("search", "Where does Maya live?", ["run_7_move_01"], ["edges", "nodes"], 7, 0.0) in w.log
    assert res.items == [
        "Maya lives in Seattle (valid from 2026-05-02)",
        "Maya lives in Boston (valid 2026-03-14 to 2026-05-02) [no longer true]",
        "Maya likes tea (valid ? to ?) [no longer true]",
        "Maya: Maya is vegan since May 2026.",  # facts about one entity are in its summary
    ]
    assert res.context.startswith("- Maya lives in Seattle")
    assert res.native_answer is None
    assert w.log[-1][0] == "clear_data" and w.log[-1][2] == ["run_7_move_01"]
    assert a.usage == {"prompt_tokens": 100, "completion_tokens": 20, "calls": 2, "cost_usd": 0.002}
    assert embedded == [["a", "b"], ["a", "b"]]
    assert a.last_ingest == {"episodes": 2, "nodes": 4, "edges": 2}
    a.teardown()


def test_graphiti_options(fake_graphiti):
    w = fake_graphiti
    w.edges = [SimpleNamespace(fact="Maya lives in Boston", valid_at=None,
                               invalid_at=datetime(2026, 5, 2, tzinfo=timezone.utc), expired_at=None)]
    a, _, _ = make_graphiti(w, structured_output="json_schema", max_tokens=8000, max_coroutines=2,
                            include_invalid=False)
    assert w.llm_client.structured_output_mode == "json_schema"
    assert w.llm_client.max_tokens == 8000
    assert w.graphiti.llm_runtime.model[3] == {"max_tokens": 8000}
    assert w.graphiti.max_coroutines == 2
    (res,) = drive(a, make_scenario())
    assert res.items == [] and res.meta["skipped_invalid"] == 1
    a.teardown()
    with pytest.raises(ValueError, match="structured_output"):
        get_adapter("graphiti", llm=LLM, structured_output="tools")
    w.nodes = [SimpleNamespace(name="Maya", summary="Maya is vegan.")]
    a, _, _ = make_graphiti(w, scope="edges")
    (res,) = drive(a, make_scenario())
    assert res.items == ["Maya lives in Boston (valid ? to 2026-05-02) [no longer true]"]
    a.teardown()
    with pytest.raises(ValueError, match="scope"):
        get_adapter("graphiti", llm=LLM, scope="episodes")


def test_graphiti_embedder_client_shapes():
    import asyncio

    from butterflybench.adapters.graphiti_adapter import make_embedder_client, make_noop_cross_encoder

    class Base:
        pass

    emb = make_embedder_client(Base, lambda texts: [[float(len(t))] for t in texts])
    assert asyncio.run(emb.create("abc")) == [3.0]
    assert asyncio.run(emb.create(["abcd", "x"])) == [4.0]
    assert asyncio.run(emb.create_batch(["a", "bb"])) == [[1.0], [2.0]]
    with pytest.raises(TypeError):
        asyncio.run(emb.create([1, 2, 3]))
    ce = make_noop_cross_encoder(Base)
    ranked = asyncio.run(ce.rank("q", ["p1", "p2"]))
    assert [p for p, _ in ranked] == ["p1", "p2"] and ranked[0][1] > ranked[1][1]


# ================================================================ real stores, fake LLM + embedder
CITIES = ("Boston", "Seattle")


def _block(text, tag):
    m = re.search(rf"<{tag}>\n(.*?)\n</{tag}>", text, re.S)
    return m.group(1) if m else ""


def _schema_default(schema, defs):
    if "$ref" in schema:
        return _schema_default(defs[schema["$ref"].split("/")[-1]], defs)
    if "anyOf" in schema:
        return None
    t = schema.get("type")
    if t == "object":
        req = schema.get("required", [])
        return {k: _schema_default(v, defs) for k, v in schema.get("properties", {}).items() if k in req}
    return {"array": [], "string": "", "integer": 0, "number": 0, "boolean": False}.get(t)


class GraphitiFakeLLM:
    """An ``AsyncOpenAI`` stand-in that answers Graphiti's prompts about Maya's city."""

    def __init__(self):
        self.requests = []
        self.titles = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kw):
        self.requests.append(kw)
        msgs = kw["messages"]
        rf = kw.get("response_format") or {}
        if rf.get("type") == "json_schema":
            schema = rf["json_schema"]["schema"]
        else:
            m = re.search(r"Respond with a JSON object in the following format:\n\n(\{.*\})\s*$",
                          msgs[-1]["content"], re.S)
            schema = json.loads(m.group(1)) if m else {}
        title = schema.get("title")
        self.titles.append(title)
        text = "\n".join(m["content"] for m in msgs)
        if title == "ExtractedEntities":
            cur = _block(text, "CURRENT MESSAGE")
            out = {"extracted_entities": [{"name": "Maya", "entity_type_id": 0, "episode_indices": [0]}]
                   + [{"name": c, "entity_type_id": 0, "episode_indices": [0]} for c in CITIES if c in cur]}
        elif title == "ExtractedEdges":
            cur, ents = _block(text, "CURRENT_MESSAGE"), _block(text, "ENTITIES")
            ref = _block(text, "REFERENCE_TIME")[:10]
            out = {"edges": [
                {"source_entity_name": "Maya", "target_entity_name": c, "relation_type": "LIVES_IN",
                 "fact": f"Maya lives in {c}", "valid_at": f"{ref}T12:00:00Z", "invalid_at": None,
                 "episode_indices": [0]}
                for c in CITIES if c in cur and c in ents]}
        elif title == "EdgeDuplicate":
            moved = "Boston" in _block(text, "FACT INVALIDATION CANDIDATES") and "Seattle" in _block(text, "NEW FACT")
            out = {"duplicate_facts": [], "contradicted_facts": [0] if moved else []}
        else:
            out = _schema_default(schema, schema.get("$defs", {}))
        return chat_response(json.dumps(out), 300, 60, cost=0.0002)


@pytest.mark.parametrize("structured_output", ["json_object", "json_schema"])
def test_graphiti_real_relate_store(monkeypatch, tmp_path, structured_output):
    pytest.importorskip("fastembed")
    pytest.importorskip("graphiti_core.driver.relate_driver")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    a = get_adapter("graphiti", llm=LLM, run_id="r1", structured_output=structured_output)
    fake = GraphitiFakeLLM()
    a._openai_client = lambda: fake
    a._embed_fn = lambda: bag_of_words
    a.setup()
    root = Path(a._root)
    assert (root / "graph.relate").exists()

    scenario = make_scenario()
    a.start_scenario(scenario)
    for s in scenario.sessions:
        a.ingest_session(s)
    # graph extraction ran through the real OpenAIGenericClient
    assert fake.titles == ["ExtractedEntities", "ExtractedEdges", "ExtractedEntities", "ExtractedEdges",
                           "EdgeDuplicate"]
    req = fake.requests[0]
    assert req["model"] == SLUG
    assert req["response_format"]["type"] == structured_output
    assert a.last_ingest["episodes"] == 2 and a.last_ingest["edges"] >= 2  # includes the invalidated edge

    res = a.retrieve("Where does Maya live?")
    assert res.items[:2] == [
        "Maya lives in Seattle (valid from 2026-05-02)",
        "Maya lives in Boston (valid 2026-03-14 to 2026-05-02) [no longer true]",
    ]
    assert sorted(i.split(":")[0] for i in res.items[2:]) == ["Boston", "Maya", "Seattle"]  # entity summaries
    assert a.usage == {"prompt_tokens": 1500, "completion_tokens": 300, "calls": 5, "cost_usd": 0.001}

    # another scenario's group is not visible, and end_scenario deletes the group
    other = make_scenario("move-02")
    a.start_scenario(other)
    assert a.retrieve("Where does Maya live?").items == []
    a.end_scenario()
    a.start_scenario(scenario)
    a.end_scenario()
    a.start_scenario(scenario)
    assert a.retrieve("Where does Maya live?").items == []
    a.end_scenario()
    a.teardown()
    assert not root.exists()


@pytest.fixture
def real_mem0(monkeypatch, tmp_path):
    monkeypatch.setenv("MEM0_DIR", str(tmp_path / "mem0_home"))
    fastembed = pytest.importorskip("fastembed")
    pytest.importorskip("qdrant_client")
    pytest.importorskip("mem0")
    import mem0.embeddings.fastembed as mem0_fastembed
    import mem0.llms.openai as mem0_openai
    import numpy as np

    class FakeTextEmbedding:
        """Stands in for fastembed's model inside Mem0's own fastembed embedder."""

        made = []

        def __init__(self, model_name=None, **kw):
            FakeTextEmbedding.made.append(model_name)
            self.embedding_size = 1024

        def embed(self, docs, **kw):
            docs = [docs] if isinstance(docs, str) else list(docs)
            for v in bag_of_words(docs):
                yield np.asarray(v, dtype=np.float32)

    class NoSparse(fastembed.SparseTextEmbedding):
        """Qdrant's BM25 model needs a download; Mem0 carries on without it."""

        def __init__(self, *a, **k):
            raise RuntimeError("no model downloads in tests")

    llm_requests = []

    class FakeOpenAI:
        def __init__(self, api_key=None, base_url=None, **kw):
            self.api_key, self.base_url = api_key, base_url
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kw):
            llm_requests.append((self, kw))
            prompt = kw["messages"][-1]["content"]
            new = prompt.split("## New Messages")[1].split("## Observation Date")[0]
            facts = [{"text": f"Maya lives in {c} (as of {d})"}
                     for d, c in re.findall(r"\[(\d{4}-\d\d-\d\d)\] [^\n]*?(Boston|Seattle)", new)]
            return chat_response(json.dumps({"memory": facts}), 400, 30, cost=0.0001)

    monkeypatch.setattr(mem0_fastembed, "TextEmbedding", FakeTextEmbedding)
    monkeypatch.setattr(fastembed, "SparseTextEmbedding", NoSparse)
    monkeypatch.setattr(mem0_openai, "OpenAI", FakeOpenAI)
    return SimpleNamespace(requests=llm_requests, made=FakeTextEmbedding.made)


def test_mem0_oss_real_qdrant_store(monkeypatch, real_mem0):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    with pytest.raises(AdapterUnavailable, match="bm25"):  # this test blocks the BM25 model
        get_adapter("mem0-oss", llm=LLM, run_id="r0").setup()
    real_mem0.made.clear()
    a = get_adapter("mem0-oss", llm=LLM, run_id="r1", require_hybrid_search=False)
    a.setup()
    assert a.search_features["bm25"] is False
    root = Path(a._root)
    assert real_mem0.made == ["perplexity-ai/pplx-embed-v1-0.6b"]
    assert (root / "qdrant").is_dir() and (root / "history.db").exists()

    scenario = make_scenario()
    a.start_scenario(scenario)
    for s in scenario.sessions:
        a.ingest_session(s)
    assert len(real_mem0.requests) == 2  # one extraction call per session
    client, req = real_mem0.requests[0]
    assert client.base_url == "https://openrouter.ai/api/v1" and client.api_key == "test-not-a-key"
    assert req["model"] == SLUG and req["response_format"] == {"type": "json_object"}
    assert "user: [2026-03-14] I live in Boston." in req["messages"][-1]["content"]

    res = a.retrieve("Where does Maya live?")
    assert sorted(res.items) == [
        "Maya lives in Boston (as of 2026-03-14) (created 2026-03-14)",
        "Maya lives in Seattle (as of 2026-05-02) (created 2026-05-02)",
    ]
    assert a.usage == {"prompt_tokens": 800, "completion_tokens": 60, "calls": 2, "cost_usd": 0.0002}

    other = make_scenario("move-02")
    a.start_scenario(other)
    assert a.retrieve("Where does Maya live?").items == []  # user_id isolation
    a.end_scenario()
    a.start_scenario(scenario)
    a.end_scenario()  # delete_all for this scenario's user
    assert a._client.get_all(filters={"user_id": "r1_move_01"})["results"] == []
    a.teardown()
    assert not root.exists()


def test_graphiti_unwraps_schema_echo():
    from butterflybench.adapters.graphiti_adapter import unwrap_schema_echo

    echoed = {"properties": {"duplicate_facts": [], "contradicted_facts": [1]}, "type": "object"}
    assert unwrap_schema_echo(echoed) == {"duplicate_facts": [], "contradicted_facts": [1]}
    real = {"properties": {"a": 1}, "name": "x"}
    assert unwrap_schema_echo(real) is real
    assert unwrap_schema_echo([1]) == [1]


def test_graphiti_requires_schema_enforcing_provider():
    import asyncio

    from butterflybench.adapters.graphiti_adapter import _CountingCompletions

    seen = []

    class Inner:
        async def create(self, **kw):
            seen.append(kw)
            return None

    class Counter:
        def record(self, r):
            pass

    c = _CountingCompletions(Inner(), Counter())
    asyncio.run(c.create(model="m", response_format={"type": "json_schema", "json_schema": {}},
                         extra_body={"prompt_cache_options": {"x": 1}}))
    asyncio.run(c.create(model="m", response_format={"type": "json_object"}))
    assert seen[0]["extra_body"] == {"prompt_cache_options": {"x": 1}, "provider": {"require_parameters": True}}
    assert "extra_body" not in seen[1]
