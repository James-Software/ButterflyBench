"""Product adapter tests with fake SDKs: no network, no keys, no SDK installs."""

from __future__ import annotations

import enum
import sys
import types
from types import SimpleNamespace

import pytest

from butterflybench.adapters import ADAPTERS, adapter_class, get_adapter
from butterflybench.adapters.base import AdapterUnavailable, MemoryAdapter
from butterflybench.schema import Probe, Scenario, Session, Turn

ALL_KEYS = [
    "LLM_API_KEY",
    "COGNEE_API_KEY",
    "COGNEE_SERVICE_URL",
    "MEM0_API_KEY",
    "OPENAI_API_KEY",
    "ZEP_API_KEY",
    "LETTA_API_KEY",
    "LETTA_BASE_URL",
    "BUTTERFLYBENCH_LETTA_MODEL",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ALL_KEYS:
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


# ---------------------------------------------------------------- registry
def test_registry_lists_products_and_baselines():
    for name in ["null", "full-context", "recency", "bm25", "cognee", "mem0", "zep", "letta"]:
        assert name in ADAPTERS
        assert ":" in ADAPTERS[name]


def test_get_adapter_builds_product_without_sdk():
    a = get_adapter("mem0", top_k=3, run_id="r1")
    assert a.name == "mem0" and a.top_k == 3
    assert adapter_class("zep").name == "zep"
    with pytest.raises(KeyError):
        get_adapter("nope")


# ---------------------------------------------------------------- missing env / sdk
@pytest.mark.parametrize(
    "name,options,missing",
    [
        ("cognee", {}, "LLM_API_KEY"),
        ("cognee", {"mode": "cloud"}, "COGNEE_API_KEY"),
        ("mem0", {}, "MEM0_API_KEY"),
        ("mem0", {"mode": "oss"}, "OPENAI_API_KEY"),
        ("zep", {}, "ZEP_API_KEY"),
        ("letta", {}, "LETTA_API_KEY"),
    ],
)
def test_setup_raises_when_env_missing(name, options, missing):
    a = get_adapter(name, **options)
    with pytest.raises(AdapterUnavailable, match=missing):
        a.setup()


@pytest.mark.parametrize(
    "name,env,module",
    [
        ("cognee", "LLM_API_KEY", "cognee"),
        ("mem0", "MEM0_API_KEY", "mem0"),
        ("zep", "ZEP_API_KEY", "zep_cloud"),
        ("letta", "LETTA_API_KEY", "letta_client"),
    ],
)
def test_setup_raises_install_hint_when_sdk_missing(monkeypatch, name, env, module):
    monkeypatch.setenv(env, "test-not-a-key")
    monkeypatch.setitem(sys.modules, module, None)  # makes import fail
    if module == "zep_cloud":
        monkeypatch.setitem(sys.modules, "zep_cloud.client", None)
    with pytest.raises(AdapterUnavailable, match=rf"butterflybench\[{name}\]"):
        get_adapter(name).setup()


def test_cognee_chunks_mode_needs_no_key():
    assert get_adapter("cognee", pipeline="chunks").required_env == ()


# ---------------------------------------------------------------- cognee fake
class FakeCognee(types.ModuleType):
    def __init__(self):
        super().__init__("cognee")
        self.calls: list[tuple] = []
        self.SearchType = enum.Enum(
            "SearchType", ["GRAPH_COMPLETION", "HYBRID_COMPLETION", "CHUNKS", "RAG_COMPLETION", "SUMMARIES"]
        )
        roots = {}
        self.roots = roots
        self.config = SimpleNamespace(
            data_root_directory=lambda p: roots.__setitem__("data", p),
            system_root_directory=lambda p: roots.__setitem__("system", p),
        )
        calls = self.calls

        async def prune_data():
            calls.append(("prune_data",))

        async def prune_system(metadata=False, **kw):
            calls.append(("prune_system", metadata))

        self.prune = SimpleNamespace(prune_data=prune_data, prune_system=prune_system)
        self.recall_payload: list = []
        self.verbose_payload: list = []

    async def remember(self, data, dataset_name="main_dataset", **kw):
        self.calls.append(("remember", data, dataset_name, kw))

    async def recall(self, query_text, query_type=None, *, datasets=None, top_k=15, auto_route=True, session_id=None):
        self.calls.append(("recall", query_text, query_type, datasets, top_k, auto_route, session_id))
        return self.recall_payload

    async def add(self, data, dataset_name="main_dataset", **kw):
        self.calls.append(("add", data, dataset_name))

    async def cognify(self, datasets=None, **kw):
        self.calls.append(("cognify", datasets))

    async def search(self, query_text, query_type=None, datasets=None, top_k=15, only_context=False,
                     verbose=False, **kw):
        self.calls.append(("search", query_text, query_type, datasets, top_k))
        if verbose:
            self.calls.append(("search_flags", only_context, verbose))
            # cognee's verbose shape: text_result is None under only_context
            return [dict(e, text_result=None if only_context else e.get("text_result"))
                    for e in self.verbose_payload]
        return [SimpleNamespace(search_result=[{"text": "chunk A"}, {"text": "chunk B"}], dataset_name=datasets[0])]

    async def forget(self, *, dataset=None, **kw):
        self.calls.append(("forget", dataset))

    async def serve(self, url=None, api_key=None):
        self.calls.append(("serve", url, api_key))

    async def disconnect(self, clear_saved=False):
        self.calls.append(("disconnect", clear_saved))


@pytest.fixture
def fake_cognee(monkeypatch):
    mod = FakeCognee()
    monkeypatch.setitem(sys.modules, "cognee", mod)
    monkeypatch.delenv("ENABLE_BACKEND_ACCESS_CONTROL", raising=False)
    return mod


GRAPH_CONTEXT = "Maya -- lives_in -- Seattle\nMaya -- lived_in -- Boston"


def test_cognee_local_default_reads_hybrid_context(monkeypatch, fake_cognee, tmp_path):
    monkeypatch.setenv("LLM_API_KEY", "test-not-a-key")
    fake_cognee.verbose_payload = [
        {"text_result": "Seattle.", "context_result": GRAPH_CONTEXT, "objects_result": None},
    ]
    a = get_adapter("cognee", run_id="r1", root_dir=str(tmp_path / "cg"))
    a.setup()
    import os

    assert os.environ["ENABLE_BACKEND_ACCESS_CONTROL"] == "false"
    assert fake_cognee.roots["data"].startswith(str(tmp_path))
    assert fake_cognee.roots["system"].startswith(str(tmp_path))

    (res,) = drive(a, make_scenario())
    a.teardown()

    remembers = [c for c in fake_cognee.calls if c[0] == "remember"]
    assert len(remembers) == 2  # one per session
    assert all(c[2] == "r1_move_01" for c in remembers)
    assert remembers[0][1].startswith("[2026-03-14] user: I live in Boston.")
    assert "[2026-03-14] assistant: Nice city!" in remembers[0][1]
    assert all("session_id" not in c[3] for c in remembers)

    assert not [c for c in fake_cognee.calls if c[0] == "recall"]
    (search,) = [c for c in fake_cognee.calls if c[0] == "search"]
    assert search[2] is fake_cognee.SearchType.HYBRID_COMPLETION  # cognee's default type
    assert search[3] == ["r1_move_01"]
    assert search[4] == 15  # cognee's default top_k
    assert ("search_flags", True, True) in fake_cognee.calls  # only_context, verbose

    # The reader gets the retrieved graph context, not Cognee's answer.
    assert res.context == GRAPH_CONTEXT
    assert res.items == [GRAPH_CONTEXT]
    assert res.native_answer is None
    assert res.meta["only_context"] is True
    assert ("forget", "r1_move_01") in fake_cognee.calls


def test_cognee_native_keeps_context_for_reader(monkeypatch, fake_cognee):
    monkeypatch.setenv("LLM_API_KEY", "test-not-a-key")
    fake_cognee.verbose_payload = [
        {"text_result": "Seattle.", "context_result": GRAPH_CONTEXT, "objects_result": None},
    ]
    a = get_adapter("cognee", run_id="r1", native=True, query_type="graph_completion", top_k=10)
    a.setup()
    (res,) = drive(a, make_scenario())
    a.teardown()
    (search,) = [c for c in fake_cognee.calls if c[0] == "search"]
    assert search[2] is fake_cognee.SearchType.GRAPH_COMPLETION and search[4] == 10
    assert ("search_flags", False, True) in fake_cognee.calls  # one completion call
    assert res.context == GRAPH_CONTEXT
    assert res.native_answer == "Seattle."


def test_cognee_context_list_and_dataset_errors(monkeypatch, fake_cognee):
    monkeypatch.setenv("LLM_API_KEY", "test-not-a-key")
    fake_cognee.verbose_payload = [
        {"dataset_name": "r1_move_01", "context_result": ["fact one", "", "fact two"]},
        {"dataset_name": "r1_move_01", "context_result": None, "error": "graph is empty"},
    ]
    a = get_adapter("cognee", run_id="r1")
    a.setup()
    (res,) = drive(a, make_scenario())
    a.teardown()
    assert res.items == ["fact one", "fact two"]
    assert res.context == "fact one\n\nfact two"
    assert res.meta["errors"] == ["graph is empty"]


def test_cognee_turn_ingest_and_chunks_query(monkeypatch, fake_cognee):
    monkeypatch.setenv("LLM_API_KEY", "test-not-a-key")
    fake_cognee.recall_payload = [
        SimpleNamespace(source="system", text="memory warming up"),
        {"source": "graph", "text": "I live in Boston."},
        {"source": "graph", "text": "moved to Seattle"},
    ]
    a = get_adapter("cognee", run_id="r1", ingest="turn", query_type="chunks")
    a.setup()
    (res,) = drive(a, make_scenario())
    a.teardown()
    assert len([c for c in fake_cognee.calls if c[0] == "remember"]) == 3  # one per turn
    (recall,) = [c for c in fake_cognee.calls if c[0] == "recall"]
    assert recall[2] is fake_cognee.SearchType.CHUNKS
    assert recall[5] is False  # auto_route off: the pinned type runs
    assert recall[6] is None  # never a session_id
    assert res.meta["markers"] == ["memory warming up"]
    assert res.native_answer is None
    assert res.items == ["I live in Boston.", "moved to Seattle"]
    assert "moved to Seattle" in res.context


def test_cognee_v1_api_and_reset_all(monkeypatch, fake_cognee):
    monkeypatch.setenv("LLM_API_KEY", "test-not-a-key")
    a = get_adapter("cognee", run_id="r1", api="v1", query_type="CHUNKS", reset="all")
    a.setup()
    (res,) = drive(a, make_scenario())
    a.teardown()
    names = [c[0] for c in fake_cognee.calls]
    assert names.count("add") == 2 and names.count("cognify") == 1
    assert names.index("cognify") > max(i for i, n in enumerate(names) if n == "add")
    assert ("cognify", ["r1_move_01"]) in fake_cognee.calls
    assert res.items == ["chunk A", "chunk B"]
    assert ("prune_data",) in fake_cognee.calls and ("prune_system", True) in fake_cognee.calls


def test_cognee_cloud_restores_credentials(monkeypatch, fake_cognee, tmp_path):
    monkeypatch.setenv("COGNEE_API_KEY", "test-not-a-key")
    monkeypatch.setenv("COGNEE_SERVICE_URL", "https://example.invalid")
    cred = tmp_path / "cloud_credentials.json"

    async def serve(url=None, api_key=None):
        fake_cognee.calls.append(("serve", url, api_key))
        cred.write_text('{"api_key": "written-by-serve"}')

    fake_cognee.serve = serve
    creds_mod = types.ModuleType("cognee.api.v1.serve.credentials")
    creds_mod.get_credentials_path = lambda: cred
    monkeypatch.setitem(sys.modules, "cognee.api.v1.serve.credentials", creds_mod)
    for parent in ["cognee.api", "cognee.api.v1", "cognee.api.v1.serve"]:
        monkeypatch.setitem(sys.modules, parent, types.ModuleType(parent))

    a = get_adapter("cognee", mode="cloud", run_id="r1")
    a.setup()
    assert ("serve", "https://example.invalid", "test-not-a-key") in fake_cognee.calls
    assert not cred.exists()  # key not left on disk
    a.teardown()
    assert ("disconnect", False) in fake_cognee.calls


# ---------------------------------------------------------------- mem0 fake
class FakeMemoryClient:
    instances: list["FakeMemoryClient"] = []

    def __init__(self, api_key=None, host=None):
        self.api_key = api_key
        self.calls: list[tuple] = []
        self.counts = [0, 1, 2, 2, 2]  # background processing settles at 2
        FakeMemoryClient.instances.append(self)

    def add(self, messages, **kw):
        self.calls.append(("add", messages, kw))
        return {"status": "PENDING"}

    def get_all(self, **kw):
        assert "user_id" not in kw, "user_id must be inside filters"
        self.calls.append(("get_all", kw))
        n = self.counts.pop(0) if len(self.counts) > 1 else self.counts[0]
        return {"count": n, "results": [{}] * n}

    def search(self, query, **kw):
        assert "user_id" not in kw, "user_id must be inside filters"
        self.calls.append(("search", query, kw))
        return {
            "results": [
                {"memory": "Lives in Seattle", "created_at": "2026-05-02T12:00:00Z", "updated_at": "2026-05-02T12:00:00Z", "score": 0.9},
                {"memory": "Used to live in Boston", "created_at": "2026-03-14T12:00:00Z", "updated_at": "2026-05-02T12:00:00Z", "score": 0.5},
            ]
        }

    def delete_all(self, **kw):
        self.calls.append(("delete_all", kw))


@pytest.fixture
def fake_mem0(monkeypatch):
    FakeMemoryClient.instances = []
    mod = types.ModuleType("mem0")
    mod.MemoryClient = FakeMemoryClient
    mod.Memory = object
    monkeypatch.setitem(sys.modules, "mem0", mod)
    return mod


def test_mem0_hosted_flow(monkeypatch, fake_mem0):
    monkeypatch.setenv("MEM0_API_KEY", "test-not-a-key")
    a = get_adapter("mem0", run_id="r1", poll_interval=0)
    a._sleep = lambda s: None
    a.setup()
    (client,) = FakeMemoryClient.instances
    assert client.api_key == "test-not-a-key"
    (res,) = drive(a, make_scenario())

    adds = [c for c in client.calls if c[0] == "add"]
    assert len(adds) == 2
    assert adds[0][1] == [{"role": "user", "content": "I live in Boston."}, {"role": "assistant", "content": "Nice city!"}]
    assert adds[0][2]["user_id"] == "r1_move_01"
    assert adds[0][2]["timestamp"] == 1773489600  # 2026-03-14T12:00Z

    polls = [c for c in client.calls if c[0] == "get_all"]
    assert len(polls) >= 3  # waited for the count to settle
    assert all(p[1]["filters"] == {"user_id": "r1_move_01"} for p in polls)

    (search,) = [c for c in client.calls if c[0] == "search"]
    assert search[2]["filters"] == {"user_id": "r1_move_01"} and search[2]["top_k"] == 10
    assert res.items[0].startswith("Lives in Seattle (created 2026-05-02")
    assert "updated 2026-05-02" in res.items[1]
    assert "- Used to live in Boston" in res.context
    assert res.native_answer is None
    assert client.calls[-1] == ("delete_all", {"user_id": "r1_move_01"})


def test_mem0_settle_timeout(monkeypatch, fake_mem0):
    monkeypatch.setenv("MEM0_API_KEY", "test-not-a-key")
    a = get_adapter("mem0", run_id="r1", settle_seconds=5, poll_interval=1)
    t = [0.0]
    a._clock = lambda: t[0]
    a._sleep = lambda s: t.__setitem__(0, t[0] + s)
    a.setup()
    client = FakeMemoryClient.instances[0]
    client.counts = [0]  # never produces anything
    a.start_scenario(make_scenario())
    a.ingest_session(make_scenario().sessions[0])
    a.finish_ingest()  # must return, not loop forever
    assert t[0] >= 5


# ---------------------------------------------------------------- zep fake
class FakeZep:
    instances: list["FakeZep"] = []

    def __init__(self, api_key=None):
        self.api_key = api_key
        self.calls: list[tuple] = []
        self.task_polls: dict[str, int] = {}
        calls = self.calls
        n_threads = [0]
        owner = self

        def user_create(**kw):
            calls.append(("user.create", kw))
            return SimpleNamespace(uuid_="user-uuid-1", graph_uuid="graph-uuid-1", user_id=kw.get("user_id"))

        def thread_create(**kw):
            n_threads[0] += 1
            calls.append(("thread.create", kw))
            return SimpleNamespace(uuid_=f"thread-{n_threads[0]}")

        def add_messages(thread_uuid, *, messages):
            calls.append(("thread.add_messages", thread_uuid, list(messages)))
            tid = f"task-{len([c for c in calls if c[0] == 'thread.add_messages'])}"
            owner.task_polls[tid] = 0
            return SimpleNamespace(task=SimpleNamespace(uuid_=tid, status="pending"), context=None)

        def task_get(task_uuid):
            owner.task_polls[task_uuid] += 1
            calls.append(("task.get", task_uuid))
            done = owner.task_polls[task_uuid] >= 2
            return SimpleNamespace(uuid_=task_uuid, status="succeeded" if done else "processing")

        def search_edges(graph_uuid, **kw):
            calls.append(("graph.search_edges", graph_uuid, kw))
            return SimpleNamespace(
                items=[
                    SimpleNamespace(fact="Maya lives in Seattle", valid_at="2026-05-02T12:00:00Z", invalid_at=None, expired_at=None),
                    SimpleNamespace(fact="Maya lives in Boston", valid_at="2026-03-14T12:00:00Z", invalid_at="2026-05-02T12:00:00Z", expired_at=None),
                ]
            )

        def get_context(thread_uuid):
            calls.append(("thread.get_context", thread_uuid))
            return SimpleNamespace(context="FACTS: Maya lives in Seattle")

        def user_delete(user_uuid):
            calls.append(("user.delete", user_uuid))

        self.user = SimpleNamespace(create=user_create, delete=user_delete)
        self.thread = SimpleNamespace(create=thread_create, add_messages=add_messages, get_context=get_context)
        self.task = SimpleNamespace(get=task_get)
        self.graph = SimpleNamespace(search_edges=search_edges)
        FakeZep.instances.append(self)


class FakeAddMessage:
    def __init__(self, **kw):
        self.__dict__.update(kw)


@pytest.fixture
def fake_zep(monkeypatch):
    FakeZep.instances = []
    pkg = types.ModuleType("zep_cloud")
    pkg.AddMessage = FakeAddMessage
    client_mod = types.ModuleType("zep_cloud.client")
    client_mod.Zep = FakeZep
    pkg.client = client_mod
    monkeypatch.setitem(sys.modules, "zep_cloud", pkg)
    monkeypatch.setitem(sys.modules, "zep_cloud.client", client_mod)
    monkeypatch.setenv("ZEP_API_KEY", "test-not-a-key")
    return pkg


def test_zep_edges_flow(fake_zep):
    a = get_adapter("zep", run_id="r1", poll_interval=0, include_invalid=False)
    a._sleep = lambda s: None
    a.setup()
    (res,) = drive(a, make_scenario())
    (z,) = FakeZep.instances
    calls = z.calls

    assert calls[0] == ("user.create", {"user_id": "r1_move_01", "first_name": "Maya"})
    threads = [c for c in calls if c[0] == "thread.create"]
    assert len(threads) == 2 and threads[0][1] == {"user_uuid": "user-uuid-1"}
    adds = [c for c in calls if c[0] == "thread.add_messages"]
    assert [c[1] for c in adds] == ["thread-1", "thread-2"]
    m0 = adds[0][2][0]
    assert (m0.role, m0.name, m0.content) == ("user", "Maya", "I live in Boston.")
    assert m0.reference_time == "2026-03-14T12:00:00Z"
    assert adds[0][2][1].name == "assistant"

    polls = [c for c in calls if c[0] == "task.get"]
    assert {p[1] for p in polls} == {"task-1", "task-2"} and len(polls) == 4  # waited until succeeded
    first_search = next(i for i, c in enumerate(calls) if c[0] == "graph.search_edges")
    assert first_search > max(i for i, c in enumerate(calls) if c[0] == "task.get")

    (search,) = [c for c in calls if c[0] == "graph.search_edges"]
    assert search[1] == "graph-uuid-1" and search[2]["page_size"] == 10
    assert res.items == ["Maya lives in Seattle (valid from 2026-05-02)"]
    assert "Boston" not in res.context  # invalidated edge skipped
    assert res.meta["skipped_invalid"] == 1
    assert calls[-1] == ("user.delete", "user-uuid-1")


def test_zep_include_invalid_and_thread_mode(fake_zep):
    a = get_adapter("zep", run_id="r1", include_invalid=True, poll_interval=0)
    a._sleep = lambda s: None
    a.setup()
    (res,) = drive(a, make_scenario())
    assert any("Boston" in i and "[no longer true]" in i and "2026-03-14 to 2026-05-02" in i for i in res.items)

    b = get_adapter("zep", run_id="r2", context_mode="thread", thread_per_session=False, poll_interval=0)
    b._sleep = lambda s: None
    b.setup()
    (res2,) = drive(b, make_scenario())
    z = FakeZep.instances[-1]
    assert len([c for c in z.calls if c[0] == "thread.create"]) == 1
    assert ("thread.get_context", "thread-1") in z.calls
    assert res2.context == "FACTS: Maya lives in Seattle"


# ---------------------------------------------------------------- letta fake
class FakeLetta:
    instances: list["FakeLetta"] = []

    def __init__(self, **kw):
        self.init_kwargs = kw
        self.calls: list[tuple] = []
        calls = self.calls

        def create(**kw):
            calls.append(("agents.create", kw))
            return SimpleNamespace(id="agent-1")

        def messages_create(agent_id, *, messages):
            calls.append(("messages.create", agent_id, messages))
            return SimpleNamespace(
                messages=[
                    SimpleNamespace(message_type="reasoning_message", content=None),
                    SimpleNamespace(message_type="assistant_message", content=[SimpleNamespace(text="Seattle.")]),
                ]
            )

        def blocks_retrieve(label, *, agent_id):
            calls.append(("blocks.retrieve", label, agent_id))
            return SimpleNamespace(value="Name: Maya. Lives in Seattle (moved from Boston).")

        def passages_search(agent_id, *, query, top_k):
            calls.append(("passages.search", agent_id, query, top_k))
            return SimpleNamespace(count=1, results=[SimpleNamespace(content="Maya moved to Seattle", timestamp="2026-05-02 12:00")])

        def delete(agent_id):
            calls.append(("agents.delete", agent_id))

        self.agents = SimpleNamespace(
            create=create,
            delete=delete,
            messages=SimpleNamespace(create=messages_create),
            blocks=SimpleNamespace(retrieve=blocks_retrieve),
            passages=SimpleNamespace(search=passages_search),
        )
        FakeLetta.instances.append(self)


@pytest.fixture
def fake_letta(monkeypatch):
    FakeLetta.instances = []
    mod = types.ModuleType("letta_client")
    mod.Letta = FakeLetta
    monkeypatch.setitem(sys.modules, "letta_client", mod)
    return mod


def test_letta_flow_without_native(monkeypatch, fake_letta):
    monkeypatch.setenv("LETTA_API_KEY", "test-not-a-key")
    monkeypatch.setenv("BUTTERFLYBENCH_LETTA_MODEL", "anthropic/some-model")
    a = get_adapter("letta", run_id="r1")
    a.setup()
    (res,) = drive(a, make_scenario())
    (c,) = FakeLetta.instances
    assert c.init_kwargs == {"api_key": "test-not-a-key"}

    create = c.calls[0]
    assert create[0] == "agents.create"
    assert create[1]["name"] == "r1_move_01"
    assert create[1]["model"] == "anthropic/some-model"
    assert create[1]["embedding"] == "openai/text-embedding-3-small"
    labels = [b["label"] for b in create[1]["memory_blocks"]]
    assert labels == ["human", "persona"]

    sent = [x for x in c.calls if x[0] == "messages.create"]
    assert len(sent) == 2  # user turns only, no question (native off)
    assert sent[0][1] == "agent-1"
    assert sent[0][2] == [{"role": "user", "content": "[2026-03-14] I live in Boston."}]

    assert "Lives in Seattle" in res.context and "Maya moved to Seattle" in res.context and "(saved" not in res.context
    assert res.native_answer is None
    assert c.calls[-1] == ("agents.delete", "agent-1")


def test_letta_native_asks_after_context(monkeypatch, fake_letta):
    monkeypatch.setenv("LETTA_BASE_URL", "http://localhost:8283")  # self-hosted: no key needed
    a = get_adapter("letta", run_id="r1", native=True, model="openai/gpt-4.1")
    a.setup()
    (res,) = drive(a, make_scenario())
    c = FakeLetta.instances[0]
    assert c.init_kwargs == {"base_url": "http://localhost:8283"}
    assert c.calls[0][1]["model"] == "openai/gpt-4.1"
    names = [x[0] for x in c.calls]
    last_send = max(i for i, n in enumerate(names) if n == "messages.create")
    assert names.index("blocks.retrieve") < last_send and names.index("passages.search") < last_send
    assert c.calls[last_send][2] == [{"role": "user", "content": "Where does Maya live?"}]
    assert res.native_answer == "Seattle."


def test_zep_keeps_invalid_edges_by_default(fake_zep):
    a = get_adapter("zep", run_id="r1", poll_interval=0)
    a._sleep = lambda s: None
    a.setup()
    (res,) = drive(a, make_scenario())
    assert "[no longer true]" in res.context and "Boston" in res.context


def test_cognee_chunks_pins_local_embeddings(monkeypatch):
    import os

    from butterflybench.adapters import get_adapter
    from butterflybench.adapters.base import AdapterUnavailable

    for k in ("EMBEDDING_PROVIDER", "EMBEDDING_MODEL", "EMBEDDING_DIMENSIONS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LLM_API_KEY", "sk-or-not-openai")
    a = get_adapter("cognee", pipeline="chunks")
    try:
        a.setup()
    except AdapterUnavailable:
        pass  # cognee not installed here; the env is set before the import
    assert os.environ["EMBEDDING_PROVIDER"] == "fastembed"
    assert os.environ["EMBEDDING_MODEL"] == "perplexity-ai/pplx-embed-v1-0.6b"


def _clear_embedding_env(monkeypatch):
    for k in ("EMBEDDING_PROVIDER", "EMBEDDING_MODEL", "EMBEDDING_DIMENSIONS",
              "LLM_PROVIDER", "LLM_MODEL", "LLM_ENDPOINT", "BUTTERFLYBENCH_LLM", "BUTTERFLYBENCH_COGNEE_LLM"):
        monkeypatch.delenv(k, raising=False)


@pytest.mark.parametrize("options", [{"llm": "openrouter:deepseek/deepseek-v4.1-flash"}, {}])
def test_cognee_graph_pipeline_pins_local_embeddings(monkeypatch, fake_cognee, options):
    import os

    _clear_embedding_env(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    monkeypatch.setenv("LLM_API_KEY", "test-not-a-key")
    a = get_adapter("cognee", run_id="r1", **options)
    a.setup()
    a.teardown()
    assert os.environ["EMBEDDING_PROVIDER"] == "fastembed"
    assert os.environ["EMBEDDING_MODEL"] == "perplexity-ai/pplx-embed-v1-0.6b"
    assert os.environ["EMBEDDING_DIMENSIONS"] == "1024"
    if options:
        assert os.environ["LLM_PROVIDER"] == "custom"
        assert os.environ["LLM_MODEL"] == "openrouter/deepseek/deepseek-v4.1-flash"
        assert os.environ["LLM_API_KEY"] == "test-openrouter-key"


def test_cognee_reasserts_env_a_dotenv_overrode(monkeypatch, fake_cognee):
    """cognee loads a project .env with override=True at import."""
    import os

    from butterflybench.adapters.cognee_adapter import CogneeAdapter

    _clear_embedding_env(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")

    def import_with_dotenv():
        os.environ["EMBEDDING_PROVIDER"] = "openai"
        os.environ["EMBEDDING_MODEL"] = "openai/text-embedding-3-large"
        os.environ["LLM_API_KEY"] = "key-from-dotenv"
        return fake_cognee

    monkeypatch.setattr(CogneeAdapter, "_import_cognee", staticmethod(import_with_dotenv))
    a = get_adapter("cognee", run_id="r1", llm="openrouter:deepseek/deepseek-v4.1-flash")
    a.setup()
    a.teardown()
    assert sorted(a.env_reasserted) == ["EMBEDDING_MODEL", "EMBEDDING_PROVIDER", "LLM_API_KEY"]
    assert os.environ["EMBEDDING_PROVIDER"] == "fastembed"
    assert os.environ["EMBEDDING_MODEL"] == "perplexity-ai/pplx-embed-v1-0.6b"
    assert os.environ["LLM_API_KEY"] == "test-openrouter-key"
