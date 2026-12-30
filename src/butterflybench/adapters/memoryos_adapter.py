"""MemoryOS adapter: BAI-LAB's hierarchical memory system, in-process.

MemoryOS (https://github.com/BAI-LAB/MemoryOS) stores a conversation in three
tiers: a short-term queue of recent QA pairs; mid-term "sessions" of pages
that the short-term overflow is summarised and merged into (LLM continuity
check, meta-summary and topic summary per page); and long-term memory (a user
profile and user / assistant knowledge lists) that an LLM extracts from a
mid-term session once its heat (visits + interaction length + recency)
reaches ``mid_term_heat_threshold``.

Verified against the ``memoryos-pypi`` package of BAI-LAB/MemoryOS at commit
``587ed7755c7aed179965792830ff1b5ad9a6fa92`` (``MEMORYOS_COMMIT``). That
directory has no packaging metadata, so it is not pip-installable: the adapter
loads it from a checkout given by option ``memoryos_src`` or env
``MEMORYOS_SRC`` (the path of the ``memoryos-pypi`` directory), as a private
package ``_butterflybench_memoryos``. Without either, it falls back to
``import memoryos``. The PyPI distributions do not fit: ``memoryos`` /
``MemoryOS`` is MemTensor's MemOS (package ``memos``), an unrelated system, and
BAI-LAB's ``memoryos-pro`` 0.1.0 is older than the repository code and
requires ``numpy==1.24.*`` and ``faiss-gpu``, which have no wheels for Python
3.12+. The runtime dependencies are ``openai``, ``numpy``, ``faiss-cpu`` and
(for the default embedder) ``fastembed``. ``sentence-transformers`` and
``FlagEmbedding`` are not needed: when ``sentence_transformers`` is not
installed, a stub module stands in for it while the package is imported.

* LLM: MemoryOS's own ``OpenAIClient`` with ``openai_base_url`` = OpenRouter,
  ``openai_api_key`` = ``OPENROUTER_API_KEY`` and ``llm_model`` from
  ``llm="openrouter:<slug>"`` (or env ``BUTTERFLYBENCH_LLM``; one is required).
  Its ``OpenAI`` client is wrapped so every chat completion is counted in
  ``usage``. ``OpenAIClient.chat_completion`` swallows API errors and returns an
  error string; the wrapper records failed or empty completions, and
  ``ingest_session`` raises ``RuntimeError`` after a pair whose processing had
  one (option ``strict``, default True).
* Embeddings: ``LocalEmbedder`` (fastembed ``perplexity-ai/pplx-embed-v1-0.6b``,
  1024 dims). MemoryOS calls the module-level ``utils.get_embedding`` (also
  bound by name in ``mid_term`` and ``long_term``); those three names are
  replaced with a function that embeds through ``LocalEmbedder``, so no
  sentence-transformers / BGE model is loaded. The replacement is per process:
  the embedder of the adapter that ran ``setup`` last is the one in use.
* Storage: MemoryOS's JSON files, under ``<temp dir>/<namespace>/``.

Isolation: a fresh ``Memoryos`` instance per scenario, ``user_id`` and
``assistant_id`` = the run namespace, its own data directory (assistant
knowledge is stored per assistant, so it is per scenario too).
``end_scenario`` shuts its thread pool down and deletes the directory.

Ingest: each session's turns are paired into (user, assistant) QA pairs and
passed to ``Memoryos.add_memory`` in order, with ``timestamp`` = session date
at 12:00 plus one minute per pair ("%Y-%m-%d %H:%M:%S", the format MemoryOS
writes). Each turn's text is prefixed with "[YYYY-MM-DD] " (option
``date_prefix``) because MemoryOS's summaries and extractions do not see the
page timestamps. A side with no turn gets the placeholder "(no reply)" /
"(no message)" because MemoryOS drops pairs with an empty side when it moves
them to mid-term memory. ``add_memory`` runs the full pipeline synchronously:
short-term overflow to mid-term, heat-based profile and knowledge extraction.
Timestamps of mid-term sessions, heat recency and knowledge entries come from
the wall clock (MemoryOS sets them itself).

Retrieve: ``retriever.retrieve_context(question, user_id)`` with MemoryOS's own
defaults (5 mid-term sessions searched, ``retrieval_queue_capacity`` = 7 pages,
20 user and 20 assistant knowledge entries), plus the short-term queue and the
raw user profile: the inputs of MemoryOS's own ``get_response`` prompt, in its
order (short-term history, retrieved pages, user profile and user knowledge;
assistant knowledge sits in its system prompt):

    [Recent conversation]      short-term QA pairs, oldest first
    [Retrieved history]        mid-term pages, best first, with chain overview
    [User profile]             profile text, capped at ``profile_chars``
    [User knowledge]           retrieved user knowledge entries
    [Assistant knowledge]      retrieved assistant knowledge entries

The context is capped at 4,000 characters. When the sections do not fit, lines
are dropped from the longest section first (the oldest recent pair, else the
lowest-ranked entry or the last profile line), so every tier keeps a share of
the budget instead of the tail sections being cut off.

MemoryOS reports many failures only by printing (``retrieve_context`` turns a
failed search into an empty list, the long-term update skips itself on an
exception). Those messages are recorded with the LLM failures, so with
``strict`` they raise instead of passing silently.

Options
    llm                          "openrouter:<model slug>" (required unless env BUTTERFLYBENCH_LLM).
    retrieval_queue_capacity     mid-term pages per question, default 7 (MemoryOS's default).
    top_k_knowledge              user and assistant knowledge entries per question, default 20
                                 (``retrieve_context``'s default).
    top_k_sessions               mid-term sessions searched per question, default 5 (MemoryOS's default).
    top_k                        when set, overrides both ``retrieval_queue_capacity`` and ``top_k_knowledge``.
    short_term_capacity          default 10 (MemoryOS's default).
    mid_term_capacity            default 2000.
    long_term_knowledge_capacity default 100.
    mid_term_heat_threshold      default 5.0.
    mid_term_similarity_threshold default 0.6.
    profile_chars                cap on the rendered profile, default 1200.
    date_prefix                  prefix each turn with "[date] ", default True.
    strict                       raise on failed LLM calls and printed library errors, default True.
    min_max_tokens               raise every call's max_tokens to at least this, default 4096
                                 (0 keeps MemoryOS's own limits, as low as 10).
    verbose                      keep MemoryOS's progress prints, default False.
    embedding_model              fastembed model, default pplx-embed-v1-0.6b.
    memoryos_src                 path of the ``memoryos-pypi`` directory (else env MEMORYOS_SRC).
    openrouter_base_url          OpenAI-compatible endpoint, default OpenRouter.
    root_dir                     storage directory (default: a new temp dir per run).
    keep_data                    keep stored files after end_scenario / teardown (default False).

``usage`` counts LLM calls and tokens (and OpenRouter's reported cost).
MemoryOS's retriever returns memory, not answers, so ``native_answer`` is None.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import shutil
import sys
import tempfile
import threading
import types
from datetime import datetime, timedelta

from butterflybench.adapters.base import (
    AdapterUnavailable,
    MemoryAdapter,
    RetrievalResult,
)
from butterflybench.schema import Scenario, Session

MEMORYOS_COMMIT = "587ed7755c7aed179965792830ff1b5ad9a6fa92"
MEMORYOS_REPO = "https://github.com/BAI-LAB/MemoryOS"
PACKAGE_NAME = "_butterflybench_memoryos"
MAX_CONTEXT_CHARS = 4000
TS_FORMAT = "%Y-%m-%d %H:%M:%S"
NO_REPLY = "(no reply)"
NO_MESSAGE = "(no message)"
INSTALL_HINT = (
    "pip install 'butterflybench[memoryos]' (faiss-cpu, openai, numpy, fastembed), then "
    f"git clone {MEMORYOS_REPO} && git -C MemoryOS checkout {MEMORYOS_COMMIT} "
    "and set MEMORYOS_SRC=$PWD/MemoryOS/memoryos-pypi"
)

_load_lock = threading.Lock()
_loaded: dict[str, types.ModuleType] = {}


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 15].rstrip() + "\n...[truncated]"


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _knowledge(entry) -> str:
    """A knowledge entry's text without the list marker MemoryOS keeps from the LLM output."""
    text = entry.get("knowledge", "") if isinstance(entry, dict) else ""
    return _clip(str(text).strip().lstrip("-*• ").strip(), 300)


def _session_start(date: str) -> datetime:
    """Session date -> naive datetime (noon when the date has no time)."""
    try:
        d = datetime.fromisoformat(date)
    except ValueError:
        return datetime(1970, 1, 1, 12)
    if len(date) <= 10:
        d = d.replace(hour=12)
    return d.replace(tzinfo=None)


def qa_pairs(session: Session) -> list[tuple[str, str]]:
    """Group a session's turns into (user, assistant) pairs.

    Consecutive turns with the same role are joined with a newline; a pair
    with no user or no assistant turn gets a placeholder for that side.
    """
    pairs: list[list[str | None]] = []
    for t in session.turns:
        text = (t.content or "").strip()
        if not text:
            continue
        if t.role == "user":
            if pairs and pairs[-1][1] is None and pairs[-1][0] is not None:
                pairs[-1][0] += "\n" + text
            else:
                pairs.append([text, None])
        else:
            if pairs and pairs[-1][1] is not None:
                pairs[-1][1] += "\n" + text
            elif pairs:
                pairs[-1][1] = text
            else:
                pairs.append([None, text])
    return [(u if u is not None else NO_MESSAGE, a if a is not None else NO_REPLY) for u, a in pairs]


class _Section:
    """One titled block of the rendered context."""

    def __init__(self, title: str, lines: list[str], *, bullets: bool = True, drop_oldest: bool = False):
        self.title = title
        self.lines = [ln for ln in lines if ln.strip()]
        self.bullets = bullets
        self.drop_oldest = drop_oldest
        self.dropped = 0

    def render(self) -> str:
        if not self.lines:
            return ""
        body = "\n".join(f"- {ln}" if self.bullets else ln for ln in self.lines)
        return f"[{self.title}]\n{body}"

    def drop_one(self) -> None:
        self.lines.pop(0 if self.drop_oldest else -1)
        self.dropped += 1


def _fit(sections: list[_Section], limit: int) -> str:
    """Render ``sections``, dropping lines from the longest section until the text fits ``limit``."""

    def render() -> str:
        return "\n\n".join(r for r in (sec.render() for sec in sections) if r)

    text = render()
    while len(text) > limit:
        longest = max((sec for sec in sections if sec.lines), key=lambda sec: len(sec.render()))
        longest.drop_one()
        text = render()
    return text


# ---- loading the MemoryOS package ---------------------------------------
def _stub_sentence_transformers() -> types.ModuleType:
    mod = types.ModuleType("sentence_transformers")

    class SentenceTransformer:
        """Placeholder: the adapter replaces MemoryOS's embedding function."""

        def __init__(self, *args, **kwargs):
            raise ImportError("sentence-transformers is not installed (butterflybench embeds with fastembed)")

    mod.SentenceTransformer = SentenceTransformer
    return mod


def load_memoryos(src: str | None = None) -> types.ModuleType:
    """Import MemoryOS's package (``memoryos-pypi``) and return it.

    ``src`` (or env ``MEMORYOS_SRC``) is the ``memoryos-pypi`` directory of a
    BAI-LAB/MemoryOS checkout; without it, ``import memoryos`` is used. The
    returned package has the submodules ``utils``, ``mid_term``, ``long_term``
    and ``memoryos`` loaded. Raises ``AdapterUnavailable`` when it cannot.
    """
    src = src or os.environ.get("MEMORYOS_SRC") or ""
    key = os.path.abspath(src) if src else "memoryos"
    with _load_lock:
        if key in _loaded:
            return _loaded[key]
        for dep, pip_name in (("numpy", "numpy"), ("faiss", "faiss-cpu"), ("openai", "openai")):
            try:
                importlib.import_module(dep)
            except ImportError as exc:
                raise AdapterUnavailable(f"memoryos needs {pip_name}: {INSTALL_HINT}") from exc
        stubbed = False
        if "sentence_transformers" not in sys.modules and importlib.util.find_spec("sentence_transformers") is None:
            sys.modules["sentence_transformers"] = _stub_sentence_transformers()
            stubbed = True
        try:
            if src:
                init = os.path.join(key, "__init__.py")
                if not os.path.isfile(os.path.join(key, "memoryos.py")) or not os.path.isfile(init):
                    raise AdapterUnavailable(
                        f"MEMORYOS_SRC={src!r} is not MemoryOS's memoryos-pypi directory: {INSTALL_HINT}"
                    )
                spec = importlib.util.spec_from_file_location(PACKAGE_NAME, init, submodule_search_locations=[key])
                pkg = importlib.util.module_from_spec(spec)
                sys.modules[PACKAGE_NAME] = pkg
                try:
                    spec.loader.exec_module(pkg)
                except BaseException:
                    for name in [n for n in sys.modules if n == PACKAGE_NAME or n.startswith(PACKAGE_NAME + ".")]:
                        del sys.modules[name]
                    raise
                name = PACKAGE_NAME
            else:
                try:
                    pkg = importlib.import_module("memoryos")
                except ImportError as exc:
                    raise AdapterUnavailable(f"MemoryOS is not available: {INSTALL_HINT}") from exc
                name = "memoryos"
            try:
                for sub in ("utils", "mid_term", "long_term", "memoryos"):
                    setattr(pkg, sub, importlib.import_module(f"{name}.{sub}"))
            except ImportError as exc:
                raise AdapterUnavailable(f"MemoryOS failed to import ({exc}): {INSTALL_HINT}") from exc
            if not hasattr(pkg, "Memoryos") or not hasattr(pkg.utils, "get_embedding"):
                raise AdapterUnavailable(f"the 'memoryos' module found is not BAI-LAB's MemoryOS: {INSTALL_HINT}")
        finally:
            if stubbed:
                sys.modules.pop("sentence_transformers", None)
        _loaded[key] = pkg
        return pkg


# printed by OpenAIClient.chat_completion; the counting client already records these
_REPORTED_BY_CLIENT = "Error calling OpenAI API"


# ---- LLM accounting -------------------------------------------------------
class _CountingCompletions:
    def __init__(self, inner, adapter: MemoryOSAdapter):
        self._inner = inner
        self._adapter = adapter

    def create(self, **kwargs):
        floor = self._adapter.min_max_tokens
        for key in ("max_tokens", "max_completion_tokens"):
            if floor and key in kwargs and (kwargs[key] or 0) < floor:
                # MemoryOS asks for as few as 10 tokens; a model that thinks
                # before answering spends that on reasoning and returns nothing.
                kwargs[key] = floor
        try:
            response = self._inner.create(**kwargs)
        except Exception as exc:
            self._adapter._llm_errors.append(f"{type(exc).__name__}: {exc}")
            raise
        self._adapter._counter.record(response)
        try:
            choice = response.choices[0]
            content = choice.message.content
        except (AttributeError, IndexError, TypeError):
            content, choice = None, None
        if not (content or "").strip():
            reason = getattr(choice, "finish_reason", None)
            self._adapter._llm_errors.append(f"empty completion (finish_reason={reason})")
        return response


class _CountingChat:
    def __init__(self, inner, adapter):
        self.completions = _CountingCompletions(inner.completions, adapter)


class CountingOpenAI:
    """Wraps an ``openai.OpenAI`` so chat completions are counted and failures recorded.

    MemoryOS's ``OpenAIClient`` only uses ``client.chat.completions.create``.
    """

    def __init__(self, inner, adapter):
        self._inner = inner
        self.chat = _CountingChat(inner.chat, adapter)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class MemoryOSAdapter(MemoryAdapter):
    name = "memoryos"
    required_env: tuple[str, ...] = ("OPENROUTER_API_KEY",)

    def __init__(self, **options):
        super().__init__(**options)
        from butterflybench.adapters.selfhosted import (  # noqa: PLC0415
            PPLX_EMBED_MODEL,
            UsageCounter,
            openrouter_url,
            resolve_llm,
        )

        self.llm = resolve_llm(options, self.name)
        self.top_k = int(options["top_k"]) if options.get("top_k") is not None else None
        self.short_term_capacity = int(options.get("short_term_capacity", 10))
        self.mid_term_capacity = int(options.get("mid_term_capacity", 2000))
        self.long_term_knowledge_capacity = int(options.get("long_term_knowledge_capacity", 100))
        self.mid_term_heat_threshold = float(options.get("mid_term_heat_threshold", 5.0))
        self.mid_term_similarity_threshold = float(options.get("mid_term_similarity_threshold", 0.6))
        self.retrieval_queue_capacity = int(options.get("retrieval_queue_capacity") or self.top_k or 7)
        self.top_k_knowledge = int(options.get("top_k_knowledge") or self.top_k or 20)
        self.top_k_sessions = int(options.get("top_k_sessions") or 5)
        self.profile_chars = int(options.get("profile_chars", 1200))
        self.date_prefix = bool(options.get("date_prefix", True))
        self.strict = bool(options.get("strict", True))
        self.min_max_tokens = int(options.get("min_max_tokens", 4096))
        self.verbose = bool(options.get("verbose", False))
        self.embedding_model = options.get("embedding_model") or PPLX_EMBED_MODEL
        self.base_url = options.get("openrouter_base_url") or openrouter_url()
        if min(self.short_term_capacity, self.retrieval_queue_capacity, self.top_k_knowledge,
               self.top_k_sessions, 1 if self.top_k is None else self.top_k) < 1:
            raise ValueError("memoryos capacities and top_k values must be at least 1")
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "cost_usd": 0.0}
        self._counter = UsageCounter.into(self)  # counts straight into self.usage
        self._llm_errors: list[str] = []
        self._pkg = None
        self._embed = None
        self._cache: dict[str, object] = {}
        self._cache_lock = threading.Lock()
        self._root: str | None = None
        self._owns_root = False
        self._ns: str | None = None
        self._memo = None
        self._scenario_dir: str | None = None
        self.last_ingest: dict = {}

    # ---- plumbing ------------------------------------------------------
    def _embed_fn(self):
        """``list[str] -> list[vector]`` (tests replace this)."""
        try:
            import fastembed  # noqa: F401, PLC0415
        except ImportError as exc:
            raise AdapterUnavailable(f"fastembed is not installed: {INSTALL_HINT}") from exc
        from butterflybench.adapters.selfhosted import LocalEmbedder  # noqa: PLC0415

        return LocalEmbedder(self.embedding_model).embed

    def versions(self) -> dict[str, str]:
        """MemoryOS has no release to install, so its version is the git commit."""
        from butterflybench.provenance import git_commit  # noqa: PLC0415

        src = self.options.get("memoryos_src") or os.environ.get("MEMORYOS_SRC")
        commit = git_commit(src) if src else None
        return {"memoryos": f"git.{commit}"} if commit else {}

    def get_embedding(self, text, model_name=None, use_cache=True, **kwargs):
        """Drop-in for ``memoryos.utils.get_embedding``: one float32 vector."""
        import numpy as np  # noqa: PLC0415

        text = str(text)
        with self._cache_lock:
            hit = self._cache.get(text)
        if hit is not None:
            return hit
        vec = np.asarray(self._embed([text])[0], dtype=np.float32)
        with self._cache_lock:
            if len(self._cache) >= 20000:
                self._cache.clear()
            self._cache[text] = vec
        return vec

    def _install_hooks(self, pkg) -> None:
        for mod in (pkg.utils, pkg.mid_term, pkg.long_term):
            mod.get_embedding = self.get_embedding
        prefix = pkg.__name__ + "."
        for name, mod in list(sys.modules.items()):
            if (name == pkg.__name__ or name.startswith(prefix)) and mod is not None:
                mod.print = self._library_print

    def _library_print(self, *args, **kwargs):
        """MemoryOS's ``print``: records its error messages, echoes everything when ``verbose``."""
        text = " ".join(str(a) for a in args).strip()
        if text.startswith("Error") and not text.startswith(_REPORTED_BY_CLIENT):
            self._llm_errors.append(text[:300])
        if self.verbose:
            print(*args, **kwargs)

    # ---- lifecycle -----------------------------------------------------
    def setup(self) -> None:
        super().setup()
        if not self.llm:
            raise AdapterUnavailable("memoryos needs a model: pass llm='openrouter:<slug>' or set BUTTERFLYBENCH_LLM")
        self._pkg = load_memoryos(self.options.get("memoryos_src"))
        self._embed = self._embed_fn()
        self._install_hooks(self._pkg)
        root = self.options.get("root_dir")
        if root:
            os.makedirs(root, exist_ok=True)
            self._root = os.path.abspath(root)
        else:
            self._root = tempfile.mkdtemp(prefix="butterflybench_memoryos_")
            self._owns_root = True

    def teardown(self) -> None:
        self._close_scenario(delete=not self.options.get("keep_data", False))
        if self._owns_root and self._root and not self.options.get("keep_data", False):
            shutil.rmtree(self._root, ignore_errors=True)

    # ---- per scenario --------------------------------------------------
    def start_scenario(self, scenario: Scenario) -> None:
        if self._pkg is None:
            raise RuntimeError("MemoryOSAdapter.setup() was not called")
        self._close_scenario(delete=not self.options.get("keep_data", False))
        self._ns = self.namespace(scenario)
        self._scenario_dir = os.path.join(self._root, self._ns)
        shutil.rmtree(self._scenario_dir, ignore_errors=True)
        with self._cache_lock:
            self._cache.clear()
        memo = self._pkg.Memoryos(
            user_id=self._ns,
            openai_api_key=os.environ["OPENROUTER_API_KEY"],
            data_storage_path=self._scenario_dir,
            openai_base_url=self.base_url,
            assistant_id=self._ns,
            short_term_capacity=self.short_term_capacity,
            mid_term_capacity=self.mid_term_capacity,
            long_term_knowledge_capacity=self.long_term_knowledge_capacity,
            retrieval_queue_capacity=self.retrieval_queue_capacity,
            mid_term_heat_threshold=self.mid_term_heat_threshold,
            mid_term_similarity_threshold=self.mid_term_similarity_threshold,
            llm_model=self.llm,
            embedding_model_name=self.embedding_model,
            embedding_model_kwargs={},
        )
        memo.client.client = CountingOpenAI(memo.client.client, self)
        self._memo = memo
        self.last_ingest = {"pairs": 0}

    def ingest_session(self, session: Session) -> None:
        if self._memo is None:
            raise RuntimeError("start_scenario() was not called")
        prefix = f"[{session.date}] " if self.date_prefix else ""
        start = _session_start(session.date)
        for i, (user, assistant) in enumerate(qa_pairs(session)):
            ts = (start + timedelta(minutes=i)).strftime(TS_FORMAT)
            self._llm_errors.clear()
            self._memo.add_memory(user_input=prefix + user, agent_response=prefix + assistant, timestamp=ts)
            self.last_ingest["pairs"] = self.last_ingest.get("pairs", 0) + 1
            if self.strict and self._llm_errors:
                errors = list(self._llm_errors)
                self._llm_errors.clear()
                raise RuntimeError(
                    f"memoryos: {len(errors)} failure(s) while adding a pair of session {session.id}: "
                    f"{errors[0]} (an empty completion usually means a reasoning model spent its small "
                    "max_tokens budget; raise min_max_tokens or pick a non-reasoning model)"
                )

    def retrieve(self, question: str) -> RetrievalResult:
        if self._memo is None:
            raise RuntimeError("start_scenario() was not called")
        memo = self._memo
        self._llm_errors.clear()
        ctx = memo.retriever.retrieve_context(
            user_query=question,
            user_id=self._ns,
            top_k_sessions=self.top_k_sessions,
            top_k_knowledge=self.top_k_knowledge,
        )
        if self.strict and self._llm_errors:
            errors = list(self._llm_errors)
            self._llm_errors.clear()
            raise RuntimeError(f"memoryos: retrieval failed: {errors[0]}")
        short = memo.short_term_memory.get_all()
        pages = list(ctx.get("retrieved_pages") or [])[: self.retrieval_queue_capacity]
        user_kn = list(ctx.get("retrieved_user_knowledge") or [])[: self.top_k_knowledge]
        asst_kn = list(ctx.get("retrieved_assistant_knowledge") or [])[: self.top_k_knowledge]
        profile = memo.user_long_term_memory.get_raw_user_profile(self._ns)
        profile = "" if not profile or str(profile).strip().lower() == "none" else str(profile).strip()

        def qa_line(p) -> str:
            return f"User: {_clip(p.get('user_input', ''), 400)} | Assistant: {_clip(p.get('agent_response', ''), 400)}"

        profile_lines = [ln.strip() for ln in _truncate(profile, self.profile_chars).splitlines()] if profile else []
        sections = [
            _Section("Recent conversation", [qa_line(p) for p in short], drop_oldest=True),
            _Section(
                "Retrieved history",
                [
                    qa_line(p) + (f" (conversation overview: {_clip(p['meta_info'], 200)})" if p.get("meta_info") else "")
                    for p in pages
                ],
            ),
            _Section("User profile", profile_lines, bullets=False),
            _Section("User knowledge", [_knowledge(k) for k in user_kn]),
            _Section("Assistant knowledge", [_knowledge(k) for k in asst_kn]),
        ]
        context = _fit(sections, MAX_CONTEXT_CHARS)
        items: list[str] = []
        for sec in sections:
            if not sec.lines:
                continue
            if sec.bullets:
                items.extend(sec.lines)
            else:
                items.append("\n".join(sec.lines))
        return RetrievalResult(
            context=context,
            items=items,
            meta={
                "user_id": self._ns,
                "short_term": len(short),
                "mid_term_pages": len(pages),
                "user_knowledge": len(user_kn),
                "assistant_knowledge": len(asst_kn),
                "has_profile": bool(profile),
                "mid_term_sessions": len(memo.mid_term_memory.sessions),
                "lines_dropped": {sec.title: sec.dropped for sec in sections if sec.dropped},
            },
        )

    def _close_scenario(self, delete: bool) -> None:
        memo, self._memo = self._memo, None
        if memo is not None:
            try:
                memo.client.shutdown()
            except Exception:  # noqa: BLE001
                pass
        if delete and self._scenario_dir:
            shutil.rmtree(self._scenario_dir, ignore_errors=True)
        self._scenario_dir = None
        self._ns = None

    def end_scenario(self) -> None:
        self._close_scenario(delete=not self.options.get("keep_data", False))
