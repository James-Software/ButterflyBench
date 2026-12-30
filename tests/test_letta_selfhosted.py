"""Self-hosted Letta (mode="selfhosted" / adapter "letta-selfhosted").

The unit tests run with plain system Python: a fake ``letta_client``, a hash
embedder in place of fastembed, and a fake ``letta`` executable. No network.

The integration test at the bottom drives a real Letta server (letta==0.16.8)
against a fake OpenAI-compatible server for both the LLM and the embeddings.
It runs only when ``letta_client`` is importable and both ``LETTA_PG_URI``
(Postgres with pgvector) and a server executable (``LETTA_SERVER_BIN`` or
``letta`` on PATH) are available, e.g.::

    LETTA_PG_URI=postgresql://letta:letta@127.0.0.1:5432/letta \\
    LETTA_SERVER_BIN=/path/to/venv-letta/bin/letta \\
    PYTHONPATH=src /path/to/venv-letta/bin/python -m pytest -q tests/test_letta_selfhosted.py
"""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import shutil
import stat
import struct
import sys
import types
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest

from butterflybench import embed_server
from butterflybench.adapters import ADAPTERS, get_adapter
from butterflybench.adapters import letta_adapter as la
from butterflybench.adapters.base import AdapterUnavailable
from butterflybench.schema import Probe, Scenario, Session, Turn

sys.path.insert(0, os.path.dirname(__file__))
from fake_openai_server import FakeOpenAI, hash_vector  # noqa: E402

KEYS = [
    "OPENROUTER_API_KEY",
    "BUTTERFLYBENCH_LLM",
    "LETTA_API_KEY",
    "LETTA_BASE_URL",
    "LETTA_SERVER_BIN",
    "LETTA_ALEMBIC_DIR",
    "BUTTERFLYBENCH_LETTA_MODEL",
]
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, request):
    keep = {"LETTA_PG_URI", "LETTA_SERVER_BIN"} if request.node.name.startswith("test_integration") else set()
    for k in KEYS + ["LETTA_PG_URI"]:
        if k not in keep:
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
            Session(id="s2", date="2026-05-02", kind="update", turns=[Turn("user", "I just moved to Seattle.")]),
        ],
        probes=[Probe(id="p1", question="Where does Maya live?", kind="direct", hop=0, answers=["Seattle"])],
    )


def drive(adapter, scenario):
    adapter.start_scenario(scenario)
    for s in scenario.sessions:
        adapter.ingest_session(s)
    adapter.finish_ingest()
    results = [adapter.retrieve(p.question) for p in scenario.probes]
    adapter.end_scenario()
    return results


def post_json(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with NO_PROXY.open(req, timeout=10) as r:
        return json.loads(r.read())


# ---------------------------------------------------------------- fakes
class FakeLetta:
    instances: list[FakeLetta] = []
    blocks = [
        SimpleNamespace(label="human", value="Lives in Seattle."),
        SimpleNamespace(label="persona", value=la.DEFAULT_PERSONA),
    ]
    history = [  # newest first, as messages.list(order="desc") returns them
        SimpleNamespace(id="m4", message_type="assistant_message", content="Noted."),
        SimpleNamespace(id="m3", message_type="user_message", content="[2026-05-02] I just moved to Seattle."),
        SimpleNamespace(id="m2", message_type="tool_call_message", content=None),
        SimpleNamespace(id="m1", message_type="user_message", content="[2026-03-14] I live in Boston."),
        SimpleNamespace(id="m0", message_type="user_message", content="evicted from the context window"),
    ]

    def __init__(self, **kw):
        self.init_kwargs = kw
        self.calls: list[tuple] = []
        calls = self.calls

        def create(**kw):
            calls.append(("agents.create", kw))
            return SimpleNamespace(id="agent-1")

        def retrieve(agent_id):
            return SimpleNamespace(id=agent_id, message_ids=["m1", "m2", "m3", "m4"])

        def messages_create(agent_id, *, messages):
            calls.append(("messages.create", agent_id, messages))
            return SimpleNamespace(
                messages=[SimpleNamespace(message_type="assistant_message", content="Seattle.")],
                usage=SimpleNamespace(prompt_tokens=3000, completion_tokens=40, step_count=2),
            )

        def messages_list(agent_id, *, order, limit, include_return_message_types):
            calls.append(("messages.list", agent_id, order, limit, tuple(include_return_message_types)))
            return SimpleNamespace(items=list(FakeLetta.history))

        def blocks_list(agent_id):
            calls.append(("blocks.list", agent_id))
            return SimpleNamespace(items=list(FakeLetta.blocks))

        def passages_search(agent_id, *, query, top_k):
            calls.append(("passages.search", agent_id, query, top_k))
            return SimpleNamespace(results=[SimpleNamespace(content="User moved to Seattle")])

        def delete(agent_id):
            calls.append(("agents.delete", agent_id))

        self.agents = SimpleNamespace(
            create=create,
            retrieve=retrieve,
            delete=delete,
            messages=SimpleNamespace(create=messages_create, list=messages_list),
            blocks=SimpleNamespace(list=blocks_list),
            passages=SimpleNamespace(search=passages_search),
        )
        FakeLetta.instances.append(self)


@pytest.fixture
def fake_sdk(monkeypatch):
    """Fake letta_client, a pretend-healthy server and a hash embedder (no fastembed)."""
    FakeLetta.instances = []
    mod = types.ModuleType("letta_client")
    mod.Letta = FakeLetta
    monkeypatch.setitem(sys.modules, "letta_client", mod)
    monkeypatch.setitem(sys.modules, "fastembed", types.ModuleType("fastembed"))
    monkeypatch.setattr(la, "server_healthy", lambda url, timeout=2.0: True)
    monkeypatch.setattr(
        embed_server, "fastembed_fn",
        lambda model=None: (lambda texts: [hash_vector(t, 8) for t in texts], 8, model or "hash"),
    )
    return mod


# ---------------------------------------------------------------- options / errors
def test_registry_and_mode_preset():
    assert ADAPTERS["letta-selfhosted"].endswith(":LettaSelfHostedAdapter")
    a = get_adapter("letta-selfhosted", llm="openrouter:deepseek/deepseek-v4.1-flash")
    assert a.name == "letta-selfhosted" and a.mode == "selfhosted" and a.selfhosted
    assert a.required_env == ("OPENROUTER_API_KEY",)
    assert a.archival_tools is False and a.recall is True
    b = get_adapter("letta", mode="selfhosted", llm="openrouter:x/y")
    assert b.selfhosted and b.name == "letta"
    cloud = get_adapter("letta")
    assert cloud.mode == "cloud" and cloud.required_env == ("LETTA_API_KEY",) and cloud.archival_tools is False


def test_bad_options():
    with pytest.raises(ValueError, match="mode"):
        get_adapter("letta", mode="docker")
    with pytest.raises(ValueError, match="openrouter:"):
        get_adapter("letta-selfhosted", llm="deepseek/deepseek-v4.1-flash")
    with pytest.raises(ValueError, match="embedding_dim"):
        get_adapter("letta-selfhosted", llm="openrouter:x/y", embedding_endpoint="http://127.0.0.1:1/v1")


def test_llm_from_env(monkeypatch):
    monkeypatch.setenv("BUTTERFLYBENCH_LLM", "openrouter:openai/gpt-6-luna")
    a = get_adapter("letta-selfhosted")
    assert a.llm == "openai/gpt-6-luna"
    assert a.llm_config()["handle"] == "openrouter/openai/gpt-6-luna"


def test_setup_needs_a_model(fake_sdk):
    with pytest.raises(AdapterUnavailable, match="BUTTERFLYBENCH_LLM"):
        get_adapter("letta-selfhosted").setup()


def test_setup_needs_openrouter_key(fake_sdk):
    with pytest.raises(AdapterUnavailable, match="OPENROUTER_API_KEY"):
        get_adapter("letta-selfhosted", llm="openrouter:x/y").setup()


def test_setup_without_server(monkeypatch, fake_sdk):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    monkeypatch.setattr(la, "server_healthy", lambda url, timeout=2.0: False)
    with pytest.raises(AdapterUnavailable, match="no Letta server at http://localhost:8283"):
        get_adapter("letta-selfhosted", llm="openrouter:x/y").setup()


def test_start_server_needs_postgres(monkeypatch, fake_sdk):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    monkeypatch.setattr(la, "server_healthy", lambda url, timeout=2.0: False)
    a = get_adapter("letta-selfhosted", llm="openrouter:x/y", start_server=True, letta_bin="/nonexistent/letta")
    with pytest.raises(AdapterUnavailable, match="LETTA_PG_URI"):
        a.setup()


def test_missing_sdk_hint(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    monkeypatch.setitem(sys.modules, "letta_client", None)
    with pytest.raises(AdapterUnavailable, match=r"butterflybench\[letta\]"):
        get_adapter("letta-selfhosted", llm="openrouter:x/y").setup()


# ---------------------------------------------------------------- flow
def test_selfhosted_flow(monkeypatch, fake_sdk):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    monkeypatch.setenv("LETTA_API_KEY", "cloud-key-not-for-local")
    a = get_adapter("letta-selfhosted", run_id="r1", llm="openrouter:deepseek/deepseek-v4.1-flash", native=True)
    a.setup()
    (c,) = FakeLetta.instances
    assert c.init_kwargs == {"base_url": "http://localhost:8283", "api_key": "butterflybench-local"}  # the key never goes to the Letta client
    emb_url = a.embedding_endpoint
    assert emb_url.startswith("http://127.0.0.1:") and emb_url.endswith("/v1")
    # the local embeddings server really answers, in OpenAI's format
    out = post_json(emb_url + "/embeddings", {"model": "m", "input": ["hello", "world"]})
    assert [d["index"] for d in out["data"]] == [0, 1] and len(out["data"][0]["embedding"]) == 8

    (res,) = drive(a, make_scenario())
    kind, create = c.calls[0]
    assert kind == "agents.create" and create["name"] == "r1_move_01"
    assert "model" not in create and "embedding" not in create
    assert create["llm_config"] == {
        "model": "deepseek/deepseek-v4.1-flash",
        "model_endpoint_type": "openrouter",
        "model_endpoint": "https://openrouter.ai/api/v1",
        "provider_name": "openrouter",
        "provider_category": "base",
        "handle": "openrouter/deepseek/deepseek-v4.1-flash",
        "context_window": 32000,
    }
    assert create["embedding_config"]["embedding_endpoint_type"] == "openai"
    assert create["embedding_config"]["embedding_endpoint"] == emb_url
    assert create["embedding_config"]["embedding_dim"] == 8
    assert "tools" not in create  # Letta's default tool set for letta_v1_agent
    sent = [x for x in c.calls if x[0] == "messages.create"]
    assert sent[0][2] == [{"role": "user", "content": "[2026-03-14] I live in Boston."}]
    assert len(sent) == 3  # two user turns + the native question
    assert not [x for x in c.calls if x[0] == "passages.search"]  # no archival tools, no archival store
    assert ("messages.list", "agent-1", "desc", la.RECALL_FETCH_LIMIT, ("user_message", "assistant_message")) in c.calls
    assert res.context == (
        "Core memory (human block):\nLives in Seattle.\n\n"
        "Recent conversation (in-context messages):\n"
        "- User: [2026-03-14] I live in Boston.\n"
        "- User: [2026-05-02] I just moved to Seattle.\n"
        "- Assistant: Noted."
    )
    assert res.meta["blocks"] == ["human"] and res.meta["n_recent"] == 3
    assert res.native_answer == "Seattle."
    assert a.usage == {"prompt_tokens": 9000, "completion_tokens": 120, "calls": 6, "messages": 3}
    assert c.calls[-1] == ("agents.delete", "agent-1")

    srv = a._embed_server
    a.teardown()
    assert a._embed_server is None
    with pytest.raises(OSError):
        NO_PROXY.open(srv.base_url + "/models", timeout=2)


def test_selfhosted_options(monkeypatch, fake_sdk):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    monkeypatch.setenv("LETTA_BASE_URL", "http://127.0.0.1:9999/")
    a = get_adapter(
        "letta-selfhosted", run_id="r1", llm="openrouter:a/b", context_window=64000, temperature=0.2,
        max_tokens=2048, archival_tools=True, embedding_endpoint="http://emb:1/v1", embedding_dim=1024,
        openrouter_base_url="http://fake:1/v1",
    )
    a.setup()
    assert a._embed_server is None  # an external endpoint was given
    a.start_scenario(make_scenario())
    a.teardown()
    create = FakeLetta.instances[0].calls[0][1]
    assert FakeLetta.instances[0].init_kwargs == {"base_url": "http://127.0.0.1:9999", "api_key": "butterflybench-local"}
    assert create["tools"] == ["archival_memory_insert", "archival_memory_search"]
    llm = create["llm_config"]
    assert (llm["context_window"], llm["temperature"], llm["max_tokens"]) == (64000, 0.2, 2048)
    assert llm["model_endpoint"] == "http://fake:1/v1"
    assert create["embedding_config"]["embedding_endpoint"] == "http://emb:1/v1"
    assert create["embedding_config"]["embedding_dim"] == 1024


def test_selfhosted_server_handle_without_llm(monkeypatch, fake_sdk):
    a = get_adapter("letta-selfhosted", run_id="r1", model="openrouter/some/model")
    assert a.required_env == ()
    a.setup()
    a.start_scenario(make_scenario())
    a.teardown()
    create = FakeLetta.instances[0].calls[0][1]
    assert create["model"] == "openrouter/some/model" and "llm_config" not in create


def test_retrieve_archival_blocks_and_budget(monkeypatch, fake_sdk):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    monkeypatch.setattr(FakeLetta, "blocks", [
        SimpleNamespace(label="human", value="Lives in Seattle."),
        SimpleNamespace(label="persona", value="I keep notes on Maya's moves."),  # edited by the agent
        SimpleNamespace(label="notes", value="   "),
    ])
    a = get_adapter("letta-selfhosted", run_id="r1", llm="openrouter:a/b", archival_tools=True, recall=False, top_k=3)
    a.setup()
    a.start_scenario(make_scenario())
    res = a.retrieve("Where does Maya live?")
    c = FakeLetta.instances[0]
    assert ("passages.search", "agent-1", "Where does Maya live?", 3) in c.calls
    assert not [x for x in c.calls if x[0] == "messages.list"]
    assert res.context == (
        "Core memory (human block):\nLives in Seattle.\n\n"
        "Core memory (persona block):\nI keep notes on Maya's moves.\n\n"
        "Archival memory:\n- User moved to Seattle"
    )
    assert res.items == ["Lives in Seattle.", "I keep notes on Maya's moves.", "User moved to Seattle"]

    # the recall section takes only what is left of the 4,000-character budget, newest messages first
    monkeypatch.setattr(FakeLetta, "blocks", [SimpleNamespace(label="human", value="x" * 3900)])
    a.archival_tools, a.recall = False, True
    res = a.retrieve("Where does Maya live?")
    assert len(res.context) <= la.MAX_CONTEXT_CHARS
    assert res.context.endswith("- Assistant: Noted.") and "Boston" not in res.context
    a.end_scenario()
    a.teardown()


# ---------------------------------------------------------------- embed server
def test_embed_server_formats_and_errors():
    srv = embed_server.EmbedServer(lambda texts: [[1.0, 2.0, 0.5] for _ in texts], model_name="m").start()
    try:
        out = post_json(srv.base_url + "/embeddings", {"input": "one", "model": "x"})
        assert out["data"][0]["embedding"] == [1.0, 2.0, 0.5] and out["model"] == "x"
        out = post_json(srv.base_url + "/embeddings", {"input": ["a", "b"], "encoding_format": "base64"})
        raw = base64.b64decode(out["data"][1]["embedding"])
        assert list(struct.unpack("<3f", raw)) == [1.0, 2.0, 0.5]
        for bad in ({"input": [1, 2]}, {"input": "x", "encoding_format": "int8"}):
            with pytest.raises(urllib.error.HTTPError) as e:
                post_json(srv.base_url + "/embeddings", bad)
            assert e.value.code == 400
        with NO_PROXY.open(f"http://127.0.0.1:{srv.port}/health", timeout=5) as r:
            assert json.loads(r.read())["status"] == "ok"
    finally:
        srv.stop()


def test_embed_server_reports_embed_errors():
    def boom(texts):
        raise RuntimeError("model missing")

    srv = embed_server.EmbedServer(boom).start()
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            post_json(srv.base_url + "/embeddings", {"input": "x"})
        assert e.value.code == 500 and "model missing" in e.value.read().decode()
    finally:
        srv.stop()


# ---------------------------------------------------------------- server process
FAKE_LETTA = """\
#!{python}
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
assert sys.argv[1:4] == ["server", "--host", "127.0.0.1"], sys.argv
port = int(sys.argv[5])
open(os.path.join(os.getcwd(), "env.json"), "w").write(json.dumps({{k: os.environ.get(k) for k in ("LETTA_PG_URI", "LETTA_DIR")}}))
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        ok = self.path == "/v1/health/"
        self.send_response(200 if ok else 404); self.end_headers()
        if ok: self.wfile.write(b'{{"status": "ok"}}')
HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def fake_letta_bin(tmp_path):
    d = tmp_path / "bin"
    d.mkdir()
    exe = d / "letta"
    exe.write_text(FAKE_LETTA.format(python=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    (d / "python").symlink_to(sys.executable)
    return str(exe)


def test_server_process_start_and_stop(monkeypatch, fake_letta_bin):
    monkeypatch.setattr(la.LettaServerProcess, "check_package", lambda self: "0.16.8")
    url = f"http://127.0.0.1:{_free_port()}"
    p = la.LettaServerProcess(fake_letta_bin, url, "postgresql://u:secret@h/db", timeout=30)
    assert p.python == os.path.join(os.path.dirname(fake_letta_bin), "python")
    p.start(migrate=False)
    try:
        assert la.server_healthy(url) and p.startup_seconds is not None
        env = json.loads(open(os.path.join(p.workdir, "env.json")).read())
        assert env["LETTA_PG_URI"] == "postgresql://u:secret@h/db"
        assert env["LETTA_DIR"] == os.path.join(p.workdir, "letta")
        workdir = p.workdir
    finally:
        p.stop()
    assert not la.server_healthy(url) and not os.path.exists(workdir)


def test_server_process_reports_crash(monkeypatch, tmp_path):
    monkeypatch.setattr(la.LettaServerProcess, "check_package", lambda self: "0.16.8")
    exe = tmp_path / "letta"
    exe.write_text(f"#!{sys.executable}\nimport sys\nprint('boom: no database')\nsys.exit(3)\n")
    exe.chmod(0o755)
    p = la.LettaServerProcess(str(exe), f"http://127.0.0.1:{_free_port()}", "postgresql://x", timeout=30)
    with pytest.raises(AdapterUnavailable, match="boom: no database"):
        p.start(migrate=False)
    p.stop()


def test_check_package_rejects_non_server(fake_letta_bin):
    # the fake bin's python is this interpreter, which has no letta.server
    if importlib.util.find_spec("letta") is not None:
        pytest.skip("letta is importable here")
    p = la.LettaServerProcess(fake_letta_bin, "http://127.0.0.1:1", "postgresql://x")
    with pytest.raises(AdapterUnavailable, match="not Letta's server"):
        p.check_package()


def test_alembic_dir_must_hold_migrations(tmp_path):
    p = la.LettaServerProcess("letta", "http://127.0.0.1:1", "postgresql://x")
    p.workdir = str(tmp_path)
    with pytest.raises(AdapterUnavailable, match="no alembic/"):
        p._alembic_dir("0.16.8", str(tmp_path))
    (tmp_path / "alembic").mkdir()
    assert p._alembic_dir("0.16.8", str(tmp_path)) == str(tmp_path)


def test_redact_uri():
    assert la._redact_uri("postgresql://letta:pw@localhost:5432/letta") == "postgresql://letta:***@localhost:5432/letta"


# ---------------------------------------------------------------- integration
def _server_bin() -> str | None:
    b = os.environ.get("LETTA_SERVER_BIN") or shutil.which("letta")
    if not b:
        return None
    sib = os.path.join(os.path.dirname(os.path.abspath(b)), "python")
    py = sib if os.path.exists(sib) else sys.executable
    import subprocess

    r = subprocess.run([py, "-c", "import letta.server"], capture_output=True, timeout=120)
    return b if r.returncode == 0 else None


@pytest.mark.skipif(
    importlib.util.find_spec("letta_client") is None or not os.environ.get("LETTA_PG_URI"),
    reason="needs letta_client, LETTA_PG_URI and a letta server executable",
)
def test_integration_real_letta_server_with_fake_llm(monkeypatch):
    bin_ = _server_bin()
    if not bin_:
        pytest.skip("no letta server executable (LETTA_SERVER_BIN)")
    fake = FakeOpenAI(embed_dim=1024).start()
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    a = get_adapter(
        "letta-selfhosted",
        run_id="itest",
        llm="openrouter:deepseek/deepseek-v4.1-flash",
        start_server=True,
        letta_bin=bin_,
        base_url=f"http://127.0.0.1:{_free_port()}",
        openrouter_base_url=fake.base_url,
        embedding_endpoint=fake.base_url,
        embedding_dim=1024,
        archival_tools=True,
        native=True,
    )
    try:
        a.setup()
        print(f"letta server healthy after {a._server.startup_seconds}s")
        (res,) = drive(a, make_scenario())
    finally:
        a.teardown()
        fake.stop()
    chats = [r for r in fake.requests if r["path"].endswith("/chat/completions")]
    embeds = [r for r in fake.requests if r["path"].endswith("/embeddings")]
    assert chats and embeds
    assert {r["auth"] for r in chats} == {"Bearer or-test-key"}  # OpenRouter key, from the server's env
    assert {r["body"]["model"] for r in chats} == {"deepseek/deepseek-v4.1-flash"}
    tools = {t["function"]["name"] for t in chats[0]["body"]["tools"]}
    assert {"archival_memory_insert", "archival_memory_search"} <= tools
    assert "User said: [2026-05-02] I just moved to Seattle." in res.context
    assert "Recent conversation (in-context messages):\n- User: [2026-03-14] I live in Boston." in res.context
    assert res.context.endswith("- User: [2026-05-02] I just moved to Seattle.\n- Assistant: Noted.")
    assert res.native_answer == "Noted."
    assert a.usage["messages"] == 3 and a.usage["calls"] == len(chats)
