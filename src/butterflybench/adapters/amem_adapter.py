"""A-MEM adapter: Agentic Memory (Zettelkasten-style linked notes), in-process.

Verified against A-mem-sys commit ``f303dfc71e07bdc787f4bc135d4cea328ae30e99``
(``https://github.com/WujiangXu/A-mem-sys``, package ``agentic-memory`` 0.0.1),
the library implementation that the A-MEM paper repository
(``WujiangXu/A-mem``, also published as ``WujiangXu/AgenticMemory``) names as
its official one. Install it from git:

    pip install "agentic-memory @ git+https://github.com/WujiangXu/A-mem-sys.git@f303dfc71e07bdc787f4bc135d4cea328ae30e99"

The PyPI project ``agentic-memory`` is an unrelated library (ContextOS) and is
not A-MEM.

A-MEM's own logic runs unchanged: ``AgenticMemorySystem.add_note`` builds each
note (an LLM call extracts keywords, a one-sentence context and tags),
``process_memory`` asks the LLM whether to evolve it against its 5 nearest
neighbours (``strengthen``: add links and new tags to the note;
``update_neighbor``: rewrite the neighbours' context and tags), and every
``evo_threshold`` evolutions ``consolidate_memories`` rebuilds the vector index.
Two components are swapped, because the library hard-codes them:

* LLM: the library's ``openai`` backend (``OpenAIController``) with its client
  replaced by an OpenAI client on OpenRouter's OpenAI-compatible endpoint
  (``OPENROUTER_API_KEY``, model from ``llm="openrouter:<slug>"`` or env
  ``BUTTERFLYBENCH_LLM``; one of them is required). The library's own
  ``openrouter`` backend goes through litellm and turns every failed call into
  an empty answer, which hides failures and token usage. A-MEM asks for
  ``json_schema`` output, so requests tell OpenRouter to route only to
  providers that support it (``provider.require_parameters``).
* Embeddings: A-MEM's ``ChromaRetriever`` builds a sentence-transformers
  embedding function (``all-MiniLM-L6-v2``), which downloads a model. The memory
  system is built with a retriever that has the same methods (the library's
  ``add_document`` / ``search`` / ``delete_document``) on a collection whose
  Chroma embedding function wraps ``LocalEmbedder`` (fastembed,
  ``perplexity-ai/pplx-embed-v1-0.6b``, cosine space as in A-MEM). Every
  retriever the system builds starts from an empty collection, which is what
  both call sites expect (``__init__`` resets the client;
  ``consolidate_memories`` re-adds every note, and Chroma ignores ``add`` for an
  id it already holds).

Isolation: a fresh ``AgenticMemorySystem`` per scenario, with its own on-disk
Chroma store in ``<root>/<namespace>`` (``root`` is a temp dir per run).
``end_scenario`` closes the store and deletes the directory.

Ingest: one ``add_note`` per turn, as in the A-MEM paper's LoCoMo runs. The note
is "[YYYY-MM-DD] Name: text" (the persona's name for the user, "Assistant" for
the assistant) and ``time`` is the session date at noon in A-MEM's
``YYYYMMDDHHMM`` format, so neighbours shown to the evolution prompt carry their
"talk start time".

Retrieve: ``search_agentic(question, k=top_k)`` (vector search plus linked
notes, A-MEM's link-following search; ``search="vector"`` uses plain
``search``). Each hit is rendered from the note as the memory system holds it
now, so context and tags rewritten by evolution show even before the index is
consolidated: "- [date] Name: text (context: ...; tags: a, b)".

Options
    llm              "openrouter:<model slug>" (required unless env BUTTERFLYBENCH_LLM).
    top_k            notes per question, default 10 (``retrieve_k`` of the A-MEM paper's
                     LoCoMo runs; the library's own ``search`` default is 5).
    search           "agentic" (default) or "vector".
    include_assistant  store assistant turns too, default True.
    show_metadata    append context and tags to each line, default True.
    evo_threshold    evolutions between index consolidations, default 100 (A-MEM's).
    require_parameters  OpenRouter provider routing flag for json_schema calls, default True.
    embedding_model  fastembed model, default pplx-embed-v1-0.6b.
    root_dir         storage directory (default: a new temp dir per run).
    keep_data        keep scenario stores and the temp dir (default False).

``usage`` counts LLM calls and tokens (and OpenRouter's reported cost).
A-MEM catches LLM errors and unparseable replies itself and stores the note
without metadata or evolution; ``last_ingest["llm_errors"]`` counts failed
calls and completions that are empty or not JSON, and ``finish_ingest`` raises
when no LLM call of a scenario gave usable output. ``search_agentic`` also
swallows errors (it logs them and returns no hits); ``retrieve`` re-raises
them through the retriever's own search. A-MEM returns notes, not answers, so
``native_answer`` is always None.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import tempfile
import threading
from datetime import datetime

from butterflybench.adapters.base import (
    AdapterUnavailable,
    MemoryAdapter,
    RetrievalResult,
)
from butterflybench.schema import Scenario, Session, Turn

MAX_CONTEXT_CHARS = 4000
AMEM_COMMIT = "f303dfc71e07bdc787f4bc135d4cea328ae30e99"
AMEM_REQUIREMENT = f"agentic-memory @ git+https://github.com/WujiangXu/A-mem-sys.git@{AMEM_COMMIT}"
INSTALL_HINT = f"pip install '{AMEM_REQUIREMENT}' fastembed"
EMBEDDING_FUNCTION_NAME = "butterflybench-local-fastembed"

# The memory system's module global ``ChromaRetriever`` is swapped while the
# system builds a retriever; the lock keeps two builds from interleaving.
_PATCH_LOCK = threading.Lock()


def _truncate(text: str, limit: int = MAX_CONTEXT_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 15].rstrip() + "\n...[truncated]"


def amem_time(date: str) -> str:
    """Session date -> A-MEM's ``YYYYMMDDHHMM`` (noon when only a day is given)."""
    try:
        d = datetime.fromisoformat(date)
    except ValueError:
        return ""
    if len(date) <= 10:
        d = d.replace(hour=12, minute=0)
    return d.strftime("%Y%m%d%H%M")


def _amem_modules():
    """A-MEM and Chroma modules the adapter needs, imported lazily."""
    # litellm (imported by A-MEM) fetches a model price list at import unless told not to.
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import chromadb  # noqa: PLC0415
    from agentic_memory import memory_system  # noqa: PLC0415
    from agentic_memory.retrievers import ChromaRetriever  # noqa: PLC0415
    from chromadb.api.types import EmbeddingFunction  # noqa: PLC0415
    from chromadb.config import Settings  # noqa: PLC0415

    return {
        "chromadb": chromadb,
        "Settings": Settings,
        "EmbeddingFunction": EmbeddingFunction,
        "ChromaRetriever": ChromaRetriever,
        "memory_system": memory_system,
    }


def make_embedding_function(base, embed_fn, model_name: str):
    """A Chroma ``EmbeddingFunction`` subclass around ``embed_fn(list[str]) -> vectors``."""

    class LocalFastEmbedFunction(base):
        def __init__(self):
            self.model_name = model_name

        def __call__(self, input):
            import numpy as np  # noqa: PLC0415

            return [np.asarray(v, dtype=np.float32) for v in embed_fn(list(input))]

        @staticmethod
        def name() -> str:
            return EMBEDDING_FUNCTION_NAME

        def default_space(self):
            return "cosine"

        def supported_spaces(self):
            return ["cosine", "l2", "ip"]

        def get_config(self) -> dict:
            return {"model_name": self.model_name}

        @staticmethod
        def build_from_config(config):
            # Chroma rebuilds the function from the stored collection config on reads.
            if (config or {}).get("model_name") != model_name:
                raise ValueError(f"embedding model {config!r} does not match {model_name!r}")
            return LocalFastEmbedFunction()

        def is_legacy(self) -> bool:
            return False

    return LocalFastEmbedFunction()


def make_retriever_class(base):
    """A subclass of A-MEM's ``ChromaRetriever`` on a given client and embedding function.

    It keeps the library's ``add_document`` / ``search`` / ``delete_document``
    and replaces only the constructor, which in the library opens a shared
    in-memory client and a sentence-transformers model.
    """

    class LocalChromaRetriever(base):
        def __init__(self, client, collection_name: str, embedding_function):
            self.client = client
            self.embedding_function = embedding_function
            with contextlib.suppress(Exception):
                client.delete_collection(collection_name)
            self.collection = client.get_or_create_collection(
                name=collection_name, embedding_function=embedding_function
            )

    return LocalChromaRetriever


def make_memory_system_class(memory_system_module):
    """A subclass of ``AgenticMemorySystem`` whose retrievers come from a factory."""

    base = memory_system_module.AgenticMemorySystem

    @contextlib.contextmanager
    def _retrievers_from(factory):
        with _PATCH_LOCK:
            original = memory_system_module.ChromaRetriever
            memory_system_module.ChromaRetriever = factory
            try:
                yield
            finally:
                memory_system_module.ChromaRetriever = original

    class LocalAgenticMemorySystem(base):
        def __init__(self, *, retriever_factory, llm_client, llm_model: str, evo_threshold: int):
            self._retriever_factory = retriever_factory
            with _retrievers_from(retriever_factory):
                # The "openai" backend only builds an OpenAI client here; it is
                # replaced below before any call.
                super().__init__(
                    model_name="local",
                    llm_backend="openai",
                    llm_model=llm_model,
                    evo_threshold=evo_threshold,
                    api_key="unused",
                )
            self.llm_controller.llm.client = llm_client

        def consolidate_memories(self):
            with _retrievers_from(self._retriever_factory):
                super().consolidate_memories()

    return LocalAgenticMemorySystem


def _unusable_output(response, want_json: bool) -> str:
    """Why A-MEM cannot use a completion's text, or "" when it can."""
    try:
        choice = response.choices[0]
        content = choice.message.content
    except (AttributeError, IndexError, TypeError):
        return "completion has no message"
    if not (content or "").strip():
        return f"empty completion (finish_reason={getattr(choice, 'finish_reason', None)})"
    if want_json:
        try:
            json.loads(content)
        except ValueError:
            return f"completion is not JSON: {content[:120]!r}"
    return ""


class _CountingCompletions:
    def __init__(self, inner, counter, stats, require_parameters: bool):
        self._inner = inner
        self._counter = counter
        self._stats = stats
        self._require_parameters = require_parameters

    def create(self, **kwargs):
        rf = kwargs.get("response_format") or {}
        if self._require_parameters and rf.get("type") == "json_schema":
            # OpenRouter: route only to providers that support response_format.
            extra = dict(kwargs.get("extra_body") or {})
            provider = dict(extra.get("provider") or {})
            provider.setdefault("require_parameters", True)
            extra["provider"] = provider
            kwargs["extra_body"] = extra
        try:
            response = self._inner.create(**kwargs)
        except Exception as exc:
            self._fail(f"{type(exc).__name__}: {exc}")
            raise
        self._counter.record(response)
        problem = _unusable_output(response, rf.get("type") in ("json_schema", "json_object"))
        if problem:
            # A-MEM parses this text itself and, when it cannot, silently keeps the
            # note without metadata or skips the evolution step.
            self._fail(problem)
        else:
            with self._stats["lock"]:
                self._stats["ok"] += 1
        return response

    def _fail(self, message: str) -> None:
        with self._stats["lock"]:
            self._stats["errors"] += 1
            self._stats["last_error"] = message[:300]


class _CountingChat:
    def __init__(self, inner, *args):
        self.completions = _CountingCompletions(inner.completions, *args)


class CountingOpenAI:
    """Wraps a sync ``OpenAI`` client so every chat completion is counted.

    A-MEM's ``OpenAIController`` only uses ``client.chat.completions.create``.
    """

    def __init__(self, inner, counter, stats, require_parameters: bool = True):
        self._inner = inner
        self.chat = _CountingChat(inner.chat, counter, stats, require_parameters)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class AMemAdapter(MemoryAdapter):
    name = "a-mem"
    packages = ("agentic-memory", "chromadb")
    required_env: tuple[str, ...] = ("OPENROUTER_API_KEY",)

    def __init__(self, **options):
        super().__init__(**options)
        from butterflybench.adapters.selfhosted import PPLX_EMBED_MODEL, resolve_llm  # noqa: PLC0415

        self.llm = resolve_llm(options, self.name)
        self.top_k = int(options.get("top_k", 10))
        self.search = options.get("search", "agentic")
        if self.search not in ("agentic", "vector"):
            raise ValueError(f"a-mem search must be 'agentic' or 'vector', not {self.search!r}")
        self.include_assistant = bool(options.get("include_assistant", True))
        self.show_metadata = bool(options.get("show_metadata", True))
        self.evo_threshold = int(options.get("evo_threshold", 100))
        self.require_parameters = bool(options.get("require_parameters", True))
        self.embedding_model = options.get("embedding_model") or PPLX_EMBED_MODEL
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "cost_usd": 0.0}
        self.last_ingest: dict = {}
        self._m: dict | None = None
        self._system_class = None
        self._retriever_class = None
        self._embedding_function = None
        self._llm_client = None
        self._stats = {"ok": 0, "errors": 0, "last_error": "", "lock": threading.Lock()}
        self._root: str | None = None
        self._owns_root = False
        self._ns: str | None = None
        self._persona = "User"
        self._system = None
        self._client = None
        self._scenario_dir: str | None = None

    # ---- plumbing ------------------------------------------------------
    def _openai_client(self):
        """The raw sync ``OpenAI`` client for OpenRouter (tests replace this)."""
        from openai import OpenAI  # noqa: PLC0415

        from butterflybench.adapters.selfhosted import openrouter_url  # noqa: PLC0415

        return OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url=openrouter_url())

    def _embed_fn(self):
        """``list[str] -> list[vector]`` (tests replace this)."""
        try:
            import fastembed  # noqa: F401, PLC0415
        except ImportError as exc:
            raise AdapterUnavailable(f"fastembed is not installed: {INSTALL_HINT}") from exc
        from butterflybench.adapters.selfhosted import LocalEmbedder  # noqa: PLC0415

        return LocalEmbedder(self.embedding_model).embed

    # ---- lifecycle -----------------------------------------------------
    def setup(self) -> None:
        super().setup()
        if not self.llm:
            raise AdapterUnavailable("a-mem needs a model: pass llm='openrouter:<slug>' or set BUTTERFLYBENCH_LLM")
        try:
            m = _amem_modules()
        except ImportError as exc:
            raise AdapterUnavailable(f"A-MEM (A-mem-sys) is not installed: {INSTALL_HINT}") from exc
        from butterflybench.adapters.selfhosted import UsageCounter  # noqa: PLC0415

        self._m = m
        self._embedding_function = make_embedding_function(
            m["EmbeddingFunction"], self._embed_fn(), self.embedding_model
        )
        self._retriever_class = make_retriever_class(m["ChromaRetriever"])
        self._system_class = make_memory_system_class(m["memory_system"])

        counter = UsageCounter.into(self)  # counts straight into self.usage
        self._llm_client = CountingOpenAI(self._openai_client(), counter, self._stats, self.require_parameters)

        root = self.options.get("root_dir")
        if root:
            os.makedirs(root, exist_ok=True)
            self._root = os.path.abspath(root)
        else:
            self._root = tempfile.mkdtemp(prefix="butterflybench_amem_")
            self._owns_root = True

    def teardown(self) -> None:
        self._close_scenario()
        if self._owns_root and self._root and not self.options.get("keep_data", False):
            shutil.rmtree(self._root, ignore_errors=True)

    # ---- per scenario --------------------------------------------------
    def start_scenario(self, scenario: Scenario) -> None:
        if self._m is None:
            raise RuntimeError("AMemAdapter.setup() was not called")
        self._close_scenario()
        self._ns = re.sub(r"[^A-Za-z0-9_-]", "_", self.namespace(scenario))
        self._persona = scenario.persona or "User"
        self._scenario_dir = os.path.join(self._root, self._ns)
        shutil.rmtree(self._scenario_dir, ignore_errors=True)
        m = self._m
        self._client = m["chromadb"].PersistentClient(
            path=self._scenario_dir,
            settings=m["Settings"](allow_reset=True, anonymized_telemetry=False),
        )
        client, ef, retriever_class = self._client, self._embedding_function, self._retriever_class

        def retriever_factory(collection_name="memories", model_name=None):
            return retriever_class(client, collection_name, ef)

        with self._stats["lock"]:
            self._stats.update(ok=0, errors=0, last_error="")
        self._system = self._system_class(
            retriever_factory=retriever_factory,
            llm_client=self._llm_client,
            llm_model=self.llm,
            evo_threshold=self.evo_threshold,
        )
        self.last_ingest = {"notes": 0, "llm_calls": 0, "llm_errors": 0, "evolutions": 0, "links": 0}

    def note_text(self, session: Session, turn: Turn) -> str:
        names = {"user": self._persona, "assistant": "Assistant"}
        return f"[{session.date}] {names.get(turn.role, turn.role)}: {turn.content}"

    def ingest_session(self, session: Session) -> None:
        when = amem_time(session.date) or None
        for turn in session.turns:
            if turn.role == "assistant" and not self.include_assistant:
                continue
            if not turn.content.strip():
                continue
            self._system.add_note(self.note_text(session, turn), time=when)
            self.last_ingest["notes"] += 1
        self._update_stats()

    def _update_stats(self) -> None:
        with self._stats["lock"]:
            ok, errors = self._stats["ok"], self._stats["errors"]
        memories = getattr(self._system, "memories", {}) or {}
        self.last_ingest.update(
            llm_calls=ok + errors,
            llm_errors=errors,
            evolutions=int(getattr(self._system, "evo_cnt", 0) or 0),
            links=sum(len(getattr(n, "links", None) or []) for n in memories.values()),
        )

    def finish_ingest(self) -> None:
        self._update_stats()
        with self._stats["lock"]:
            ok, errors, last = self._stats["ok"], self._stats["errors"], self._stats["last_error"]
        if errors and not ok:
            raise RuntimeError(f"a-mem: all {errors} LLM calls failed during ingest (last error: {last})")

    def _render(self, hit: dict) -> str:
        note = self._system.memories.get(hit.get("id"))
        content = (getattr(note, "content", None) or hit.get("content") or "").strip()
        if not content or not self.show_metadata:
            return content
        context = getattr(note, "context", None) if note is not None else hit.get("context")
        tags = getattr(note, "tags", None) if note is not None else hit.get("tags")
        extras = []
        if isinstance(context, str) and context.strip() and context.strip() != "General":
            extras.append(f"context: {context.strip()}")
        if isinstance(tags, list) and tags:
            extras.append("tags: " + ", ".join(str(t) for t in tags))
        return f"{content} ({'; '.join(extras)})" if extras else content

    def retrieve(self, question: str) -> RetrievalResult:
        if self._system is None or not self._system.memories:
            return RetrievalResult(context="", items=[], meta={"namespace": self._ns, "search": self.search})
        if self.search == "agentic":
            hits = self._system.search_agentic(question, k=self.top_k)
            if not hits:
                # search_agentic logs and swallows every error, returning []; the
                # retriever's own search raises it instead.
                if self._system.retriever.search(question, 1).get("ids", [[]])[0]:
                    raise RuntimeError("a-mem: search_agentic returned nothing although the index has notes")
        else:
            hits = self._system.search(question, k=self.top_k)
        items: list[str] = []
        ids, scores, neighbors = [], [], []
        for hit in hits or []:
            if not isinstance(hit, dict):
                continue
            text = self._render(hit)
            if not text:
                continue
            items.append(text)
            ids.append(hit.get("id"))
            scores.append(hit.get("score"))
            neighbors.append(bool(hit.get("is_neighbor", False)))
        return RetrievalResult(
            context=_truncate("\n".join(f"- {t}" for t in items)),
            items=items,
            meta={"ids": ids, "scores": scores, "is_neighbor": neighbors, "namespace": self._ns,
                  "search": self.search},
        )

    def end_scenario(self) -> None:
        self._close_scenario()

    def _close_scenario(self) -> None:
        self._system = None
        if self._client is not None:
            close = getattr(self._client, "close", None)
            if callable(close):
                with contextlib.suppress(Exception):
                    close()
            self._client = None
        if self._scenario_dir and not self.options.get("keep_data", False):
            shutil.rmtree(self._scenario_dir, ignore_errors=True)
        self._scenario_dir = None
        self._ns = None
