"""Letta adapter (verified against letta-client 1.12.1 and the letta 0.16.8 server).

Letta has retired this V1 API server (0.16.8 is its last release) in favor of
Letta Code, which this adapter doesn't cover. The leaderboard calls the
self-hosted system "Letta V1 server".

Letta (formerly MemGPT) runs a stateful agent that edits its own memory: an
in-context "human" block plus an archival store it writes to with tools. The
benchmark therefore lets the agent manage memory itself: every user turn is
sent to the agent as a message, and the agent decides what to keep.

Two modes, chosen with ``mode``:

``mode="cloud"`` (default)
    Letta Cloud through ``letta-client``. Needs ``LETTA_API_KEY``; set
    ``LETTA_BASE_URL`` to point at another server (the key is then optional).
    The agent uses a Letta model handle (``model``) and embedding handle.

``mode="selfhosted"`` (also registered as the adapter ``letta-selfhosted``)
    Letta's open-source server on this machine, no Letta account. The agent's
    LLM is an OpenRouter model, ``llm="openrouter:<slug>"`` (or env
    ``BUTTERFLYBENCH_LLM``), sent as an explicit ``llm_config`` with
    ``model_endpoint_type="openrouter"``; the Letta server then calls
    ``https://openrouter.ai/api/v1`` with ``OPENROUTER_API_KEY`` from *its own*
    environment. Embeddings are local: the adapter starts
    ``butterflybench.embed_server`` (fastembed, ``perplexity-ai/pplx-embed-v1-0.6b``,
    1024 dims, the model the other self-hosted systems use) on a free
    127.0.0.1 port and gives Letta an ``embedding_config`` of type ``openai``
    pointing at it. Pass ``embedding_endpoint`` to use another
    OpenAI-compatible embeddings URL instead.

    The server must be the *server* package ``letta==0.16.8`` (PyPI ``letta``
    0.32 and later is Letta Code, a terminal app with no server). Since 0.12 it
    needs PostgreSQL with pgvector (no SQLite), and the wheel carries no schema:
    tables come from the alembic migrations in the source distribution.
    ``start_server=True`` handles all of that: it runs
    ``alembic upgrade head`` against ``LETTA_PG_URI`` (from ``LETTA_ALEMBIC_DIR``,
    or from the matching sdist fetched with ``pip download``), launches
    ``letta server`` as a subprocess with a temporary ``LETTA_DIR``, waits for
    ``/v1/health/`` and stops it in ``teardown``. Without ``start_server`` the
    adapter connects to a server already running at ``base_url``.

Isolation: one agent per scenario (named after the run namespace, tagged
``butterflybench``), deleted in ``end_scenario``.

Agent: Letta's default agent type (``letta_v1_agent``) with its default tool
set, ``memory_insert`` / ``memory_replace`` (edit core memory blocks) and
``conversation_search`` (recall memory), and the two blocks of Letta's own
examples, ``human`` (empty) and ``persona``. Letta 0.16 leaves
``archival_memory_insert`` / ``archival_memory_search`` out of that set
(``DEPRECATED_LETTA_TOOLS`` in ``letta/constants.py``); ``archival_tools=True``
attaches them.

Ingest (``ingest="messages"``, the only mode): each user turn is sent as
``[YYYY-MM-DD] <text>`` so the agent knows when it was said (the letta_v1 path
does not wrap user messages with a server time). Assistant turns from the
scenario are not sent (the agent writes its own replies) unless
``include_assistant=True``, which sends them as extra context in the user
message. Ingest is synchronous, so ``finish_ingest`` does nothing.

Retrieval (self-hosted): ``context`` is the memory the agent itself works
from, in this order:

1. every core memory block (``agents.blocks.list``), as the agent sees them in
   its system prompt; the ``persona`` block only when its value differs from
   the configured persona;
2. with ``archival_tools``, the top ``top_k`` archival passages for the
   question (``agents.passages.search``, the archival_memory_search tool's
   default of 5);
3. with ``recall`` (default True), the newest in-context user and assistant
   messages (``agents.messages.list`` filtered to the agent's
   ``message_ids``), oldest first, as many as fit in the remaining budget.

Cloud mode keeps its own retrieval: the "human" block plus the top archival
passages, without the recall section (``recall`` defaults to False there).

The whole context is capped at 4,000 characters. The recall search tool
(``conversation_search``) is not emulated: on a self-hosted server without
Turbopuffer it is a substring match over message text, which depends on the
agent choosing its own query; ``native=True`` covers that path.

``usage`` totals the agent's LLM tokens and steps (one step = one LLM call) as
Letta reports them per message.

Options (both modes)
    top_k             archival passages per question, default 5.
    native            ask the agent for an answer too (default False).
    include_assistant also pass the scenario's assistant turns (default False).
    persona           persona block text.
    archival_tools    also give the agent ``archival_memory_insert`` and
                      ``archival_memory_search`` (default False, Letta's
                      default tool set).
    recall            add the newest in-context messages to the context
                      (default True self-hosted, False cloud).

Options (cloud)
    model             LLM handle; option > env ``BUTTERFLYBENCH_LETTA_MODEL`` >
                      "openai/gpt-4.1-mini".
    embedding         embedding handle, default "openai/text-embedding-3-small".

Options (self-hosted)
    llm               "openrouter:<slug>" (or env ``BUTTERFLYBENCH_LLM``). Without
                      it, ``model`` must be a handle the server already knows.
    base_url          server URL; option > env ``LETTA_BASE_URL`` >
                      "http://localhost:8283".
    start_server      launch ``letta server`` (default False).
    letta_bin         the server's ``letta`` executable; option > env
                      ``LETTA_SERVER_BIN`` > ``letta`` on PATH.
    pg_uri            Postgres URI for a started server; option > env
                      ``LETTA_PG_URI``.
    migrate           run alembic before starting (default True).
    alembic_dir       Letta source dir holding ``alembic/``; option > env
                      ``LETTA_ALEMBIC_DIR`` > sdist fetched with pip.
    server_timeout    seconds to wait for health (default 300).
                      A server run with ``--secure`` takes its password from
                      env ``LETTA_SERVER_PASSWORD`` (never ``LETTA_API_KEY``).
    context_window    the agent's context window, default 32000.
    temperature, max_tokens   passed into the agent's ``llm_config`` if set.
    openrouter_base_url  default "https://openrouter.ai/api/v1" (tests point it
                      at a fake server; the key is still OPENROUTER_API_KEY).
    embedding_model   fastembed model, default "perplexity-ai/pplx-embed-v1-0.6b".
    embedding_endpoint  external OpenAI-compatible embeddings URL (no local
                      server is started); needs ``embedding_dim``.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

from butterflybench.adapters.base import (
    AdapterUnavailable,
    MemoryAdapter,
    RetrievalResult,
)
from butterflybench.schema import Scenario, Session

MAX_CONTEXT_CHARS = 4000
INSTALL_HINT = "pip install 'butterflybench[letta]'"
SERVER_INSTALL_HINT = (
    "pip install 'letta[server]==0.16.8' 'letta-client==1.12.1' 'pydantic<2.13' asyncpg pgvector pg8000 "
    "(in its own venv; PyPI letta>=0.32 is Letta Code, not the server)"
)
DEFAULT_MODEL = "openai/gpt-4.1-mini"
DEFAULT_EMBEDDING = "openai/text-embedding-3-small"
DEFAULT_PERSONA = "You are a helpful assistant that remembers facts about the user."
DEFAULT_BASE_URL = "http://localhost:8283"
DEFAULT_CONTEXT_WINDOW = 32000
ARCHIVAL_TOOLS = ["archival_memory_insert", "archival_memory_search"]
RECALL_FETCH_LIMIT = 100  # newest stored messages read for the recall section
RECALL_LINE_CHARS = 500
MODES = ("cloud", "selfhosted")


def _truncate(text: str, limit: int = MAX_CONTEXT_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 15].rstrip() + "\n...[truncated]"


def _content_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for p in content:
        text = p.get("text") if isinstance(p, dict) else getattr(p, "text", None)
        if text:
            parts.append(text)
    return "\n".join(parts)


def _page_items(page) -> list:
    """The items of one letta-client page (iterating a page would fetch every page)."""
    items = getattr(page, "items", None)
    if items is None or callable(items):
        items = list(page or [])
    return list(items)


def _bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _redact_uri(uri: str) -> str:
    """``postgresql://user:***@host/db`` for messages."""
    parts = urllib.parse.urlsplit(uri)
    if parts.password:
        netloc = parts.netloc.replace(f":{parts.password}@", ":***@")
        return urllib.parse.urlunsplit(parts._replace(netloc=netloc))
    return uri


def server_healthy(base_url: str, timeout: float = 2.0) -> bool:
    """True when a Letta server answers ``GET /v1/health/`` (no proxy)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(base_url.rstrip("/") + "/v1/health/", timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def server_version(base_url: str, timeout: float = 5.0) -> str | None:
    """The version a Letta server reports about itself."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(base_url.rstrip("/") + "/v1/health/", timeout=timeout) as resp:
            return json.loads(resp.read()).get("version") or None
    except (OSError, ValueError, AttributeError):
        return None


class LettaServerProcess:
    """A ``letta server`` subprocess with its own temporary ``LETTA_DIR``."""

    def __init__(self, letta_bin: str, base_url: str, pg_uri: str, *, timeout: float = 300.0, env: dict | None = None):
        self.letta_bin = letta_bin
        self.base_url = base_url
        self.pg_uri = pg_uri
        self.timeout = timeout
        self.env = dict(os.environ if env is None else env)
        self.proc: subprocess.Popen | None = None
        self.workdir: str | None = None
        self.log_path: str | None = None
        self.startup_seconds: float | None = None

    @property
    def python(self) -> str:
        """The interpreter next to ``letta_bin`` (its venv's python)."""
        path = self.letta_bin if os.sep in self.letta_bin else (shutil.which(self.letta_bin) or self.letta_bin)
        d = os.path.dirname(os.path.abspath(path))  # not realpath: a venv's python is a symlink
        for name in ("python", "python3"):
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
        return sys.executable

    def _run(self, args: list[str], *, cwd: str | None = None, timeout: float = 600) -> subprocess.CompletedProcess:
        return subprocess.run(
            args, cwd=cwd, env=self._server_env(), capture_output=True, text=True, timeout=timeout, check=False
        )

    def _server_env(self) -> dict:
        env = dict(self.env)
        env["LETTA_PG_URI"] = self.pg_uri
        if self.workdir:
            env["LETTA_DIR"] = os.path.join(self.workdir, "letta")
        return env

    def check_package(self) -> str:
        """The letta server version, or raise if ``letta_bin`` is not the server."""
        code = (
            "import importlib.util as u, sys\n"
            "if u.find_spec('letta') is None or u.find_spec('letta.server') is None: sys.exit(3)\n"
            "from importlib.metadata import version; print(version('letta'))\n"
        )
        r = self._run([self.python, "-c", code], timeout=120)
        if r.returncode != 0:
            raise AdapterUnavailable(
                f"{self.letta_bin} is not Letta's server (no letta.server module in {self.python}): "
                + SERVER_INSTALL_HINT
            )
        return r.stdout.strip().splitlines()[-1]

    def _alembic_dir(self, version: str, alembic_dir: str | None) -> str:
        if alembic_dir:
            if not os.path.isdir(os.path.join(alembic_dir, "alembic")):
                raise AdapterUnavailable(f"{alembic_dir} has no alembic/ directory (want Letta's source tree)")
            return alembic_dir
        dl = os.path.join(self.workdir, "sdist")
        os.makedirs(dl, exist_ok=True)
        r = self._run(
            [self.python, "-m", "pip", "download", "--no-deps", "--no-binary", ":all:", f"letta=={version}", "-d", dl],
            timeout=600,
        )
        tars = [f for f in os.listdir(dl) if f.endswith(".tar.gz")]
        if r.returncode != 0 or not tars:
            raise AdapterUnavailable(
                f"could not fetch letta=={version}'s source for its migrations (set LETTA_ALEMBIC_DIR): "
                + (r.stderr or r.stdout)[-800:]
            )
        src = os.path.join(dl, "src")
        with tarfile.open(os.path.join(dl, tars[0])) as tf:
            if hasattr(tarfile, "data_filter"):
                tf.extractall(src, filter="data")
            else:  # pragma: no cover - Python without the extraction filter
                tf.extractall(src)  # noqa: S202
        root = os.path.join(src, f"letta-{version}")
        if not os.path.isdir(os.path.join(root, "alembic")):
            raise AdapterUnavailable(f"letta=={version}'s source has no alembic/ directory")
        return root

    def ensure_pgvector(self) -> None:
        """``CREATE EXTENSION IF NOT EXISTS vector`` (Letta's migrations assume it exists)."""
        code = (
            "import os, sqlalchemy as sa\n"
            "from letta.database_utils import get_database_uri_for_context as uri\n"
            "e = sa.create_engine(uri(os.environ['LETTA_PG_URI'], 'sync'))\n"
            "with e.begin() as c: c.exec_driver_sql('CREATE EXTENSION IF NOT EXISTS vector')\n"
        )
        r = self._run([self.python, "-c", code], timeout=120)
        if r.returncode != 0:
            raise AdapterUnavailable(
                f"could not enable pgvector in {_redact_uri(self.pg_uri)} (Letta needs Postgres with the "
                "pgvector extension, e.g. the pgvector/pgvector:pg16 image or apt postgresql-16-pgvector): "
                + (r.stderr or r.stdout)[-800:]
            )

    def migrate(self, version: str, alembic_dir: str | None = None) -> None:
        self.ensure_pgvector()
        root = self._alembic_dir(version, alembic_dir)
        r = self._run([self.python, "-m", "alembic", "upgrade", "head"], cwd=root, timeout=900)
        if r.returncode != 0:
            raise AdapterUnavailable(
                f"Letta's database migration failed against {_redact_uri(self.pg_uri)} "
                "(Postgres with the pgvector extension is required): " + (r.stderr or r.stdout)[-1500:]
            )

    def start(self, *, migrate: bool = True, alembic_dir: str | None = None) -> None:
        parts = urllib.parse.urlsplit(self.base_url)
        host = parts.hostname or "localhost"
        port = parts.port or 8283
        self.workdir = tempfile.mkdtemp(prefix="butterflybench_letta_")
        os.makedirs(os.path.join(self.workdir, "letta"), exist_ok=True)
        t0 = time.monotonic()
        version = self.check_package()
        if migrate:
            self.migrate(version, alembic_dir)
        self.log_path = os.path.join(self.workdir, "server.log")
        log = open(self.log_path, "wb")  # noqa: SIM115 - closed with the process
        try:
            self.proc = subprocess.Popen(
                [self.letta_bin, "server", "--host", host, "--port", str(port)],
                cwd=self.workdir,
                env=self._server_env(),
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        finally:
            log.close()
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise AdapterUnavailable(f"letta server exited with {self.proc.returncode}:\n{self.log_tail()}")
            if server_healthy(self.base_url):
                self.startup_seconds = round(time.monotonic() - t0, 1)
                return
            time.sleep(0.5)
        self.stop()
        raise AdapterUnavailable(f"letta server was not healthy after {self.timeout:.0f}s:\n{self.log_tail()}")

    def log_tail(self, n: int = 40) -> str:
        if not self.log_path or not os.path.exists(self.log_path):
            return ""
        with open(self.log_path, errors="replace") as f:
            lines = [ln for ln in f.read().splitlines() if ln.strip()]
        return "\n".join(lines[-n:])

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, AttributeError):
                proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, AttributeError):
                    proc.kill()
                proc.wait(timeout=10)
        if self.workdir and not os.environ.get("BUTTERFLYBENCH_KEEP_LETTA_DIR"):
            shutil.rmtree(self.workdir, ignore_errors=True)
            self.workdir = None


class LettaAdapter(MemoryAdapter):
    name = "letta"
    packages = ("letta-client",)
    required_env: tuple[str, ...] = ("LETTA_API_KEY",)
    default_mode = "cloud"

    def __init__(self, **options):
        super().__init__(**options)
        ingest = options.get("ingest", "messages")
        if ingest != "messages":
            raise ValueError(f"letta ingest must be 'messages', not {ingest!r}")
        self.mode = options.get("mode", self.default_mode)
        if self.mode not in MODES:
            raise ValueError(f"letta mode must be one of {MODES}, not {self.mode!r}")
        self.selfhosted = self.mode == "selfhosted"
        self.top_k = int(options.get("top_k", 5))
        self.native = _bool(options.get("native", False))
        self.include_assistant = _bool(options.get("include_assistant", False))
        self.persona = options.get("persona", DEFAULT_PERSONA)
        self.archival_tools = _bool(options.get("archival_tools", False))
        self.recall = _bool(options.get("recall", self.selfhosted))
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "messages": 0}
        self._client = None
        self._agent_id: str | None = None
        self._server: LettaServerProcess | None = None
        self._embed_server = None

        if not self.selfhosted:
            self.model = options.get("model") or os.environ.get("BUTTERFLYBENCH_LETTA_MODEL") or DEFAULT_MODEL
            self.embedding = options.get("embedding", DEFAULT_EMBEDDING)
            return

        from butterflybench.adapters.selfhosted import PPLX_EMBED_MODEL, openrouter_url, resolve_llm  # noqa: PLC0415

        self.required_env = ()
        self.llm = resolve_llm(options, self.name)
        self.model = options.get("model")  # a server-side handle, used only without llm
        if self.llm:
            self.required_env = ("OPENROUTER_API_KEY",)
        self.base_url = (options.get("base_url") or os.environ.get("LETTA_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.start_server = _bool(options.get("start_server", False))
        self.letta_bin = options.get("letta_bin") or os.environ.get("LETTA_SERVER_BIN") or shutil.which("letta")
        self.pg_uri = options.get("pg_uri") or os.environ.get("LETTA_PG_URI")
        self.migrate = _bool(options.get("migrate", True))
        self.alembic_dir = options.get("alembic_dir") or os.environ.get("LETTA_ALEMBIC_DIR")
        self.server_timeout = float(options.get("server_timeout", 300))
        self.context_window = int(options.get("context_window", DEFAULT_CONTEXT_WINDOW))
        self.temperature = float(options["temperature"]) if options.get("temperature") is not None else None
        self.max_tokens = int(options["max_tokens"]) if options.get("max_tokens") else None
        self.openrouter_base_url = options.get("openrouter_base_url") or openrouter_url()
        self.embedding_model = options.get("embedding_model") or PPLX_EMBED_MODEL
        self.embedding_endpoint = options.get("embedding_endpoint")
        self.embedding_dim = int(options["embedding_dim"]) if options.get("embedding_dim") else None
        if self.embedding_endpoint and not self.embedding_dim:
            raise ValueError("letta embedding_endpoint needs embedding_dim")

    # ---- lifecycle -----------------------------------------------------
    def setup(self) -> None:
        if self.selfhosted:
            self._setup_selfhosted()
            return
        if os.environ.get("LETTA_BASE_URL"):
            self.required_env = ()  # self-hosted servers may run without a key
        super().setup()
        Letta = self._letta_class()
        kwargs = {}
        if os.environ.get("LETTA_API_KEY"):
            kwargs["api_key"] = os.environ["LETTA_API_KEY"]
        if os.environ.get("LETTA_BASE_URL"):
            kwargs["base_url"] = os.environ["LETTA_BASE_URL"]
        self._client = Letta(**kwargs)

    @staticmethod
    def _letta_class():
        try:
            from letta_client import Letta  # noqa: PLC0415
        except ImportError as exc:
            raise AdapterUnavailable(f"letta-client is not installed: {INSTALL_HINT}") from exc
        return Letta

    def _setup_selfhosted(self) -> None:
        super().setup()  # OPENROUTER_API_KEY when llm is set
        if not self.llm and not self.model:
            raise AdapterUnavailable(
                f"{self.name} needs a model: pass llm='openrouter:<slug>' or set BUTTERFLYBENCH_LLM "
                "(or model=<handle> the server already serves)"
            )
        Letta = self._letta_class()
        try:
            if self.start_server and not server_healthy(self.base_url):
                if not self.letta_bin:
                    raise AdapterUnavailable(f"no letta server executable found: {SERVER_INSTALL_HINT}")
                if not self.pg_uri:
                    raise AdapterUnavailable(
                        "a self-hosted Letta server (>=0.12) needs PostgreSQL with pgvector: set LETTA_PG_URI, "
                        "e.g. postgresql://letta:letta@localhost:5432/letta"
                    )
                self._server = LettaServerProcess(self.letta_bin, self.base_url, self.pg_uri, timeout=self.server_timeout)
                self._server.start(migrate=self.migrate, alembic_dir=self.alembic_dir)
            elif not server_healthy(self.base_url):
                raise AdapterUnavailable(
                    f"no Letta server at {self.base_url}: start one, or pass start_server=true "
                    f"(needs {SERVER_INSTALL_HINT} and LETTA_PG_URI)"
                )
            if not self.embedding_endpoint:
                self._start_embed_server()
            # letta-client always sends "Authorization: Bearer <key>", and httpx
            # rejects an empty value; a server without --secure ignores the key.
            kwargs = {"base_url": self.base_url,
                      "api_key": os.environ.get("LETTA_SERVER_PASSWORD") or "butterflybench-local"}
            self._client = Letta(**kwargs)
        except BaseException:
            self.teardown()
            raise

    def versions(self) -> dict[str, str]:
        out = super().versions()
        server = server_version(self.base_url) if self.selfhosted else None
        return {**({"letta": server} if server else {}), **out}

    def describe(self) -> dict:
        out = super().describe()
        if not self.selfhosted:
            out |= {"llm": self.model, "embedding_model": self.embedding}
        return out

    def _start_embed_server(self) -> None:
        try:
            import fastembed  # noqa: F401, PLC0415
        except ImportError as exc:
            raise AdapterUnavailable(
                "fastembed is not installed (it serves Letta's local embeddings): pip install fastembed"
            ) from exc
        from butterflybench import embed_server  # noqa: PLC0415

        fn, dims, model = embed_server.fastembed_fn(self.embedding_model)
        self._embed_server = embed_server.EmbedServer(fn, model_name=model).start()
        self.embedding_endpoint = self._embed_server.base_url
        self.embedding_dim = dims

    def teardown(self) -> None:
        self._client = None
        if self._embed_server is not None:
            self._embed_server.stop()
            self._embed_server = None
        if self._server is not None:
            self._server.stop()
            self._server = None

    # ---- agent config --------------------------------------------------
    def llm_config(self) -> dict:
        """The explicit OpenRouter ``llm_config`` for a self-hosted agent."""
        cfg = {
            "model": self.llm,
            "model_endpoint_type": "openrouter",
            "model_endpoint": self.openrouter_base_url,
            # provider_name "openrouter" makes Letta send OPENROUTER_API_KEY
            "provider_name": "openrouter",
            "provider_category": "base",
            "handle": f"openrouter/{self.llm}",
            "context_window": self.context_window,
        }
        if self.temperature is not None:
            cfg["temperature"] = self.temperature
        if self.max_tokens:
            cfg["max_tokens"] = self.max_tokens
        return cfg

    def embedding_config(self) -> dict:
        return {
            "embedding_endpoint_type": "openai",
            "embedding_endpoint": self.embedding_endpoint,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "embedding_chunk_size": 300,
            "batch_size": 32,
        }

    def _agent_kwargs(self, scenario: Scenario) -> dict:
        kwargs = {
            "name": self.namespace(scenario),
            "memory_blocks": [
                {"label": "human", "value": ""},
                {"label": "persona", "value": self.persona},
            ],
            "tags": ["butterflybench"],
        }
        if self.archival_tools:
            kwargs["tools"] = list(ARCHIVAL_TOOLS)
        if not self.selfhosted:
            kwargs.update(model=self.model, embedding=self.embedding)
            return kwargs
        if self.llm:
            kwargs["llm_config"] = self.llm_config()
        else:
            kwargs["model"] = self.model
        kwargs["embedding_config"] = self.embedding_config()
        return kwargs

    # ---- scenario ------------------------------------------------------
    def diagnostics(self) -> str:
        parts = []
        server = getattr(self, "_server", None)
        if server is not None:
            alive = server.proc is not None and server.proc.poll() is None
            parts.append(f"letta server running: {alive}; healthy: {server_healthy(self.base_url)}")
            parts.append("letta server log (tail):\n" + server.log_tail(80))
        return "\n".join(parts)

    def start_scenario(self, scenario: Scenario) -> None:
        agent = self._client.agents.create(**self._agent_kwargs(scenario))
        self._agent_id = agent.id

    def _send(self, text: str):
        resp = self._client.agents.messages.create(self._agent_id, messages=[{"role": "user", "content": text}])
        self._count(resp)
        return resp

    def _count(self, resp) -> None:
        self.usage["messages"] += 1
        u = getattr(resp, "usage", None)
        if u is None:
            return
        self.usage["prompt_tokens"] += int(getattr(u, "prompt_tokens", 0) or 0)
        self.usage["completion_tokens"] += int(getattr(u, "completion_tokens", 0) or 0)
        self.usage["calls"] += int(getattr(u, "step_count", 0) or 0)

    def ingest_session(self, session: Session) -> None:
        pending_assistant: list[str] = []
        for t in session.turns:
            if t.role != "user":
                if self.include_assistant:
                    pending_assistant.append(t.content)
                continue
            text = f"[{session.date}] {t.content}"
            if pending_assistant:
                prior = " ".join(pending_assistant)
                text = f"[{session.date}] (you said earlier: {prior})\n{text}"
                pending_assistant = []
            self._send(text)

    def _human_block(self) -> list[tuple[str, str]]:
        """Cloud mode: only the "human" block."""
        try:
            block = self._client.agents.blocks.retrieve("human", agent_id=self._agent_id)
        except Exception:  # noqa: BLE001 - a missing block just means no context
            return []
        value = (getattr(block, "value", None) or "").strip()
        return [("human", value)] if value else []

    def _core_blocks(self) -> list[tuple[str, str]]:
        """(label, value) of every core memory block the agent holds, in creation order."""
        out = []
        for block in _page_items(self._client.agents.blocks.list(self._agent_id)):
            label = getattr(block, "label", None) or "block"
            value = (getattr(block, "value", None) or "").strip()
            if not value or (label == "persona" and value == (self.persona or "").strip()):
                continue
            out.append((label, value))
        return out

    def _passages(self, question: str) -> list[str]:
        resp = self._client.agents.passages.search(self._agent_id, query=question, top_k=self.top_k)
        out = []
        for r in getattr(resp, "results", None) or []:
            content = (getattr(r, "content", None) or "").strip()
            if not content:
                continue
            out.append(content)  # creation time is the run date, not the story date, so leave it out
        return out

    def _recent_messages(self, budget: int) -> list[str]:
        """Newest in-context user / assistant messages that fit in ``budget`` characters, oldest first.

        Order comes from the agent's ``message_ids`` (its context window, oldest
        first); the list endpoint's own order differs between server versions.
        """
        if budget <= 0:
            return []
        agent = self._client.agents.retrieve(self._agent_id)
        ids = list(getattr(agent, "message_ids", None) or [])
        position = {mid: i for i, mid in enumerate(ids)}
        page = self._client.agents.messages.list(
            self._agent_id,
            order="desc",
            limit=RECALL_FETCH_LIMIT,
            include_return_message_types=["user_message", "assistant_message"],
        )
        names = {"user_message": "User", "assistant_message": "Assistant"}
        found = []
        for n, m in enumerate(_page_items(page)):
            role = names.get(getattr(m, "message_type", None))
            mid = getattr(m, "id", None)
            if role is None or (position and mid not in position):
                continue
            text = " ".join(_content_text(getattr(m, "content", None)).split())
            if text:
                key = (position[mid], n) if position else (str(getattr(m, "date", "") or ""), n)
                found.append((key, f"- {role}: {text}"))
        found.sort(key=lambda kv: kv[0], reverse=True)  # newest first
        lines: list[str] = []
        used = 0
        for _, line in found:
            if len(line) > RECALL_LINE_CHARS:
                line = line[: RECALL_LINE_CHARS - 3].rstrip() + "..."
            if used + len(line) + 1 > budget:
                break
            lines.append(line)
            used += len(line) + 1
        return lines[::-1]

    def _ask(self, question: str) -> str | None:
        resp = self._send(question)
        answers = []
        for m in getattr(resp, "messages", None) or []:
            if getattr(m, "message_type", None) == "assistant_message":
                text = _content_text(getattr(m, "content", None)).strip()
                if text:
                    answers.append(text)
        return "\n".join(answers) or None

    def retrieve(self, question: str) -> RetrievalResult:
        blocks = self._core_blocks() if self.selfhosted else self._human_block()
        passages = self._passages(question) if self.archival_tools or not self.selfhosted else []
        parts = [f"Core memory ({label} block):\n{value}" for label, value in blocks]
        if passages:
            parts.append("Archival memory:\n" + "\n".join(f"- {p}" for p in passages))
        recent: list[str] = []
        if self.recall:
            header = "Recent conversation (in-context messages):\n"
            used = len("\n\n".join(parts)) + (2 if parts else 0)
            recent = self._recent_messages(MAX_CONTEXT_CHARS - used - len(header))
            if recent:
                parts.append(header + "\n".join(recent))
        items = [value for _, value in blocks] + passages + recent
        native = self._ask(question) if self.native else None  # after context, see docstring
        return RetrievalResult(
            context=_truncate("\n\n".join(parts)),
            items=items,
            native_answer=native,
            meta={
                "agent_id": self._agent_id,
                "blocks": [label for label, _ in blocks],
                "n_passages": len(passages),
                "n_recent": len(recent),
            },
        )

    def end_scenario(self) -> None:
        if self._agent_id is None or self._client is None:
            return
        try:
            self._client.agents.delete(self._agent_id)
        finally:
            self._agent_id = None


class LettaSelfHostedAdapter(LettaAdapter):
    """``letta`` with ``mode="selfhosted"`` preset (see the module docstring)."""

    name = "letta-selfhosted"
    default_mode = "selfhosted"
