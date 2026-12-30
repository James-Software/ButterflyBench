"""Cognee adapter (verified against cognee 1.6.19 to 1.6.21).

Cognee turns text into a knowledge graph. Two ways to run it:

``mode="local"`` (default)
    The library runs in this process with its own SQLite / LanceDB / Kuzu
    stores, which this adapter puts in a fresh temporary directory per run so
    runs never collide. Needs ``LLM_API_KEY`` (graph extraction and graph
    completion call an LLM). ``ENABLE_BACKEND_ACCESS_CONTROL`` is set to
    ``false`` before import when it is not already set, so the single default
    user owns every dataset.

``mode="cloud"``
    Every call goes to a Cognee Cloud (or self-hosted) instance through
    ``cognee.serve(url=..., api_key=...)``. Needs ``COGNEE_API_KEY`` and
    ``COGNEE_SERVICE_URL``. ``serve()`` saves the key to
    ``~/.cognee/cloud_credentials.json``; this adapter puts that file back the
    way it was right after connecting, unless ``persist_credentials=True``.

Options
    api          "v2" (default): ``remember`` / ``recall`` / ``forget``.
                 "v1": legacy ``add`` per session, one ``cognify`` in
                 ``finish_ingest``, ``search``.
    pipeline     "graph" (default) or "chunks". "chunks" adds the text and runs
                 only Cognee's indexing tasks (classify, chunk, embed; no LLM
                 call), then searches ``CHUNKS``. Local mode only, needs no
                 ``LLM_API_KEY``. Experimental.
    query_type   Cognee ``SearchType`` name, default "HYBRID_COMPLETION" ("CHUNKS"
                 when pipeline="chunks"). HYBRID_COMPLETION is the default of
                 ``cognee.search`` and the type ``recall``'s rule-based router
                 picks for any question no rule matches (every ButterflyBench
                 question); it reads document chunks, entities and graph facts.
                 The type is passed explicitly, so the router never runs.
    native       also return Cognee's own LLM answer as ``native_answer``
                 (default False; one completion call per question).
    ingest       "session" (default, one call per session) or "turn".
    top_k        retrieval breadth, default 15 (Cognee's ``recall`` / ``search``
                 default).
    reset        what ``end_scenario`` deletes: "dataset" (default,
                 ``forget(dataset=ns)``), "all" (local only: ``prune_data`` +
                 ``prune_system(metadata=True)``), or "none".
    llm          "openrouter:<model slug>", e.g. "openrouter:openai/gpt-5-mini".
                 Sends Cognee's LLM calls to OpenRouter with ``OPENROUTER_API_KEY``
                 (sets LLM_PROVIDER=custom, LLM_MODEL=openrouter/<slug>,
                 LLM_ENDPOINT=https://openrouter.ai/api/v1). Env
                 BUTTERFLYBENCH_COGNEE_LLM works too.
    root_dir     local storage directory (default: a new temp dir per run).
    keep_data    keep the temp dir after teardown (default False).

Embeddings: in local mode they are always the local fastembed model
``perplexity-ai/pplx-embed-v1-0.6b`` (1024 dims, ~700 MB download on first
use), the same model every self-hosted adapter uses. EMBEDDING_* variables set
before ``setup()`` take precedence. Cognee loads a project ``.env`` at import
with ``override=True``; ``setup()`` puts the LLM and embedding variables back to
the values it chose when that file changed them, and clears Cognee's cached
LLM and embedding settings.

Every text is prefixed with its session date ("[2026-03-14] user: ...") so the
graph can order facts in time; cognify turns dates into Timestamp nodes. No
``session_id`` is ever passed: Cognee's session cache would answer from the raw
conversation and bypass the graph.

Retrieval for ``*_COMPLETION`` types (and TEMPORAL, NATURAL_LANGUAGE,
FEELING_LUCKY) follows Cognee's own agent-memory integration
(``cognee/modules/agent_memory/runtime.py``): ``cognee.search(...,
only_context=True, verbose=True)`` and its ``context_result``, the bare
retrieval context the completion would have answered from. ``recall`` with
``only_context=True`` returns the full templated prompt (question framing
included) instead, which that integration avoids handing to an agent. With
``native=True`` the search runs without ``only_context`` and the same call
returns both ``context_result`` (the reader's context) and ``text_result``
(``native_answer``). For non-completion types (CHUNKS, SUMMARIES, ...) the
retrieved texts from ``recall`` (v2) or ``search`` (v1) are the context.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import shutil
import tempfile
from pathlib import Path

from butterflybench.adapters.base import (
    AdapterUnavailable,
    MemoryAdapter,
    RetrievalResult,
)
from butterflybench.relay import openrouter_url
from butterflybench.schema import Scenario, Session

MAX_CONTEXT_CHARS = 4000
INSTALL_HINT = "pip install 'butterflybench[cognee]'"


def _truncate(text: str, limit: int = MAX_CONTEXT_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 15].rstrip() + "\n...[truncated]"


def _field(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _texts_from_result(entry) -> list[str]:
    """Pull renderable strings out of one recall/search result entry.

    Local ``recall`` returns pydantic entries with ``.text``; remote recall
    returns the same shape as dicts; legacy ``search`` returns ``SearchResult``
    objects whose ``search_result`` may be a string or a list of payloads.
    """
    if entry is None:
        return []
    if isinstance(entry, str):
        return [entry]
    for key in ("text", "content"):
        val = _field(entry, key)
        if isinstance(val, str) and val.strip():
            return [val]
    val = _field(entry, "search_result")
    if val is None and isinstance(entry, (list, tuple)):
        val = list(entry)
    if isinstance(val, str):
        return [val]
    if isinstance(val, (list, tuple)):
        out: list[str] = []
        for v in val:
            out.extend(_texts_from_result(v))
        return out
    if isinstance(val, dict):
        return _texts_from_result(val)
    return []


LOCAL_EMBEDDINGS = {
    "EMBEDDING_PROVIDER": "fastembed",
    "EMBEDDING_MODEL": "perplexity-ai/pplx-embed-v1-0.6b",
    "EMBEDDING_DIMENSIONS": "1024",
}
# Variables whose values setup() chooses; a project .env must not change them.
PINNED_ENV = ("LLM_PROVIDER", "LLM_MODEL", "LLM_ENDPOINT", "LLM_API_KEY", *LOCAL_EMBEDDINGS)


def pin_local_embeddings(environ=os.environ) -> None:
    """Point Cognee's embeddings at the local fastembed model (no key needed).

    Cognee's default embedding provider is OpenAI whenever an LLM key is set.
    EMBEDDING_* variables that are already set take precedence.
    """
    for k, v in LOCAL_EMBEDDINGS.items():
        environ.setdefault(k, v)


def configure_openrouter_env(slug: str, environ=os.environ) -> None:
    """Point Cognee's LLM at OpenRouter (cognee reads these at import).

    Cognee's docs: OpenRouter needs LLM_PROVIDER="custom" and an "openrouter/"
    model prefix, and embeddings must be configured separately, or they fall
    back to OpenAI and fail. They are pinned here to the local fastembed model,
    which needs no key; set EMBEDDING_* yourself to override.
    """
    environ["LLM_PROVIDER"] = "custom"
    environ["LLM_MODEL"] = f"openrouter/{slug}"
    environ["LLM_ENDPOINT"] = openrouter_url(environ)
    environ["LLM_API_KEY"] = environ["OPENROUTER_API_KEY"]
    pin_local_embeddings(environ)


def reassert_env(chosen: dict[str, str | None], environ=os.environ) -> list[str]:
    """Put back variables that changed since ``chosen`` was taken; return their names.

    A name mapped to None was unset and is removed again.
    """
    changed = [k for k, v in chosen.items() if environ.get(k) != v]
    for k in changed:
        if chosen[k] is None:
            environ.pop(k, None)
        else:
            environ[k] = chosen[k]
    return changed


def _context_texts(value) -> list[str]:
    """The strings in a search payload's ``context_result`` (str, list or nested)."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for v in value:
            out.extend(_context_texts(v))
        return out
    return _texts_from_result(value)


class CogneeAdapter(MemoryAdapter):
    name = "cognee"
    packages = ("cognee",)
    required_env: tuple[str, ...] = ("LLM_API_KEY",)

    def __init__(self, **options):
        super().__init__(**options)
        self.mode = options.get("mode", "local")
        if self.mode not in ("local", "cloud"):
            raise ValueError(f"cognee mode must be 'local' or 'cloud', not {self.mode!r}")
        self.pipeline = options.get("pipeline", "graph")
        if self.pipeline not in ("graph", "chunks"):
            raise ValueError(f"cognee pipeline must be 'graph' or 'chunks', not {self.pipeline!r}")
        if self.pipeline == "chunks" and self.mode != "local":
            raise ValueError("pipeline='chunks' runs Cognee's indexing tasks locally; use mode='local'")
        self.api = options.get("api", "v2")
        if self.api not in ("v1", "v2"):
            raise ValueError(f"cognee api must be 'v1' or 'v2', not {self.api!r}")
        default_qt = "CHUNKS" if self.pipeline == "chunks" else "HYBRID_COMPLETION"
        self.query_type_name = str(options.get("query_type", default_qt)).upper()
        self.ingest_mode = options.get("ingest", "session")
        if self.ingest_mode not in ("session", "turn"):
            raise ValueError(f"cognee ingest must be 'session' or 'turn', not {self.ingest_mode!r}")
        self.top_k = int(options.get("top_k", 15))
        self.reset = options.get("reset", "dataset")
        native = options.get("native", False)
        self.native = native if isinstance(native, bool) else str(native).strip().lower() in ("1", "true", "yes", "on")

        self.llm = options.get("llm") or os.environ.get("BUTTERFLYBENCH_COGNEE_LLM") or ""
        if not self.llm and self.pipeline != "chunks" and options.get("mode", "local") == "local":
            self.llm = os.environ.get("BUTTERFLYBENCH_LLM", "")
        if self.llm and not self.llm.startswith("openrouter:"):
            raise ValueError(f"cognee llm must look like 'openrouter:<model slug>', not {self.llm!r}")
        if self.llm and self.mode != "local":
            raise ValueError("cognee llm=openrouter:... applies to mode='local' only")

        if self.mode == "cloud":
            self.required_env = ("COGNEE_API_KEY", "COGNEE_SERVICE_URL")
        elif self.pipeline == "chunks":
            self.required_env = ()
        elif self.llm:
            self.required_env = ("OPENROUTER_API_KEY",)
        else:
            self.required_env = ("LLM_API_KEY",)

        self._cognee = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._root: str | None = None
        self._owns_root = False
        self._ns: str | None = None
        self._pending: list[str] = []  # v1 / chunks: datasets that need processing
        self.env_reasserted: list[str] = []  # variables a project .env changed at import

    # ---- plumbing ------------------------------------------------------
    def _run(self, coro):
        if self._loop is None:
            raise RuntimeError("CogneeAdapter.setup() was not called")
        return self._loop.run_until_complete(coro)

    @property
    def is_completion(self) -> bool:
        return self.query_type_name.endswith("_COMPLETION") or self.query_type_name in (
            "FEELING_LUCKY",
            "TEMPORAL",
            "NATURAL_LANGUAGE",
        )

    def _search_type(self):
        try:
            return self._cognee.SearchType[self.query_type_name]
        except KeyError as exc:
            names = ", ".join(getattr(self._cognee.SearchType, "__members__", {}))
            raise ValueError(f"unknown cognee query_type {self.query_type_name!r}; known: {names}") from exc

    def describe(self) -> dict:
        local = self.mode == "local"
        return {**super().describe(), "embedding_model": os.environ.get("EMBEDDING_MODEL") if local else None}

    # ---- lifecycle -----------------------------------------------------
    def setup(self) -> None:
        super().setup()  # env check against the mode-specific required_env
        if self.mode == "local":
            os.environ.setdefault("ENABLE_BACKEND_ACCESS_CONTROL", "false")
            os.environ.setdefault("TELEMETRY_DISABLED", "1")
            if self.llm:
                configure_openrouter_env(self.llm.split(":", 1)[1])
            else:
                pin_local_embeddings()
        chosen = {k: os.environ.get(k) for k in PINNED_ENV} if self.mode == "local" else {}
        self._track_llm_usage()
        cognee = self._import_cognee()
        self.env_reasserted = reassert_env(chosen)
        if self.env_reasserted:
            self._clear_config_caches()
        self._cognee = cognee
        self._loop = asyncio.new_event_loop()

        if self.mode == "local":
            root = self.options.get("root_dir")
            if root:
                self._root = str(Path(root).resolve())
                Path(self._root).mkdir(parents=True, exist_ok=True)
            else:
                self._root = tempfile.mkdtemp(prefix="butterflybench_cognee_")
                self._owns_root = True
            cfg = getattr(cognee, "config", None)
            if cfg is not None and hasattr(cfg, "data_root_directory"):
                cfg.data_root_directory(os.path.join(self._root, "data"))
            if cfg is not None and hasattr(cfg, "system_root_directory"):
                cfg.system_root_directory(os.path.join(self._root, "system"))
        else:
            self._connect_cloud()

    @staticmethod
    def _import_cognee():
        try:
            import cognee  # noqa: PLC0415
        except ImportError as exc:
            raise AdapterUnavailable(f"cognee is not installed: {INSTALL_HINT}") from exc
        return cognee

    @staticmethod
    def _clear_config_caches() -> None:
        """Drop Cognee's cached LLM / embedding settings so they are read again."""
        for module, getter in (
            ("cognee.infrastructure.llm.config", "get_llm_config"),
            ("cognee.infrastructure.databases.vector.embeddings.config", "get_embedding_config"),
        ):
            try:
                fn = getattr(__import__(module, fromlist=[getter]), getter)
            except (ImportError, AttributeError):
                continue
            clear = getattr(fn, "cache_clear", None)
            if callable(clear):
                clear()

    def _connect_cloud(self) -> None:
        cognee = self._cognee
        serve = getattr(cognee, "serve", None)
        if serve is None:
            raise AdapterUnavailable(
                "this cognee version has no cognee.serve(); upgrade: " + INSTALL_HINT
            )
        cred_path = None
        before: bytes | None = None
        if not self.options.get("persist_credentials", False):
            try:
                from cognee.api.v1.serve.credentials import get_credentials_path  # noqa: PLC0415

                cred_path = Path(get_credentials_path())
            except Exception:  # noqa: BLE001 - layout differs across versions
                cred_path = Path.home() / ".cognee" / "cloud_credentials.json"
            before = cred_path.read_bytes() if cred_path.exists() else None
        try:
            self._run(
                serve(
                    url=os.environ["COGNEE_SERVICE_URL"],
                    api_key=os.environ["COGNEE_API_KEY"],
                )
            )
        finally:
            # serve() writes the key to disk; restore what was there before.
            if cred_path is not None:
                try:
                    if before is None:
                        if cred_path.exists():
                            cred_path.unlink()
                    else:
                        cred_path.write_bytes(before)
                except OSError:
                    pass

    def _track_llm_usage(self) -> None:
        """Count the tokens of Cognee's own LLM calls, which go through litellm."""
        from butterflybench.adapters.selfhosted import count_served  # noqa: PLC0415

        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "cost_usd": 0.0}
        try:
            import litellm  # noqa: PLC0415
        except ImportError:
            return

        def _on_success(kwargs, response, start_time, end_time):  # litellm callback signature
            u = getattr(response, "usage", None) or {}
            get = u.get if isinstance(u, dict) else (lambda k, d=None: getattr(u, k, d))
            self.usage["prompt_tokens"] += int(get("prompt_tokens", 0) or 0)
            self.usage["completion_tokens"] += int(get("completion_tokens", 0) or 0)
            self.usage["calls"] += 1
            count_served(self.llm_served, response)
            cost = (kwargs or {}).get("response_cost")
            if cost:
                self.usage["cost_usd"] = round(self.usage["cost_usd"] + float(cost), 6)

        async def _on_success_async(kwargs, response, start_time, end_time):
            _on_success(kwargs, response, start_time, end_time)

        # litellm fires success_callback for sync calls and _async_success_callback
        # for async ones (checked with litellm's mock responses), so neither double counts.
        self._usage_callbacks = {"success_callback": _on_success, "_async_success_callback": _on_success_async}
        for name, cb in self._usage_callbacks.items():
            cbs = getattr(litellm, name, None)
            if isinstance(cbs, list):
                cbs.append(cb)

    def teardown(self) -> None:
        try:
            import litellm  # noqa: PLC0415

            for name, cb in getattr(self, "_usage_callbacks", {}).items():
                cbs = getattr(litellm, name, None)
                if isinstance(cbs, list) and cb in cbs:
                    cbs.remove(cb)
        except ImportError:
            pass
        if self._loop is not None:
            if self.mode == "cloud" and hasattr(self._cognee, "disconnect"):
                try:
                    self._run(self._cognee.disconnect())
                except Exception:  # noqa: BLE001
                    pass
            self._loop.close()
            self._loop = None
        if self._owns_root and self._root and not self.options.get("keep_data", False):
            shutil.rmtree(self._root, ignore_errors=True)

    # ---- per scenario --------------------------------------------------
    def start_scenario(self, scenario: Scenario) -> None:
        self._ns = self.namespace(scenario)
        self._pending = []

    def _texts_for(self, session: Session) -> list[str]:
        if self.ingest_mode == "turn":
            return [f"[{session.date}] {t.role}: {t.content}" for t in session.turns]
        lines = [f"[{session.date}] {t.role}: {t.content}" for t in session.turns]
        return ["\n".join(lines)]

    def ingest_session(self, session: Session) -> None:
        cognee = self._cognee
        for text in self._texts_for(session):
            if self.api == "v2" and self.pipeline == "graph":
                self._run(cognee.remember(text, dataset_name=self._ns))
            else:
                self._run(cognee.add(text, dataset_name=self._ns))
                if self._ns not in self._pending:
                    self._pending.append(self._ns)

    def finish_ingest(self) -> None:
        if not self._pending:
            return
        cognee = self._cognee
        if self.pipeline == "chunks":
            self._run(self._index_chunks_only())
        else:
            self._run(cognee.cognify(datasets=list(self._pending)))
        self._pending = []

    async def _index_chunks_only(self):
        """Classify, chunk and embed the added text, with no LLM call."""
        cognee = self._cognee
        try:
            from cognee.api.v1.cognify.cognify import get_indexing_tasks  # noqa: PLC0415
        except ImportError as exc:
            raise AdapterUnavailable(
                "pipeline='chunks' needs cognee>=1.6 (get_indexing_tasks); " + INSTALL_HINT
            ) from exc
        tasks = await get_indexing_tasks()
        kwargs = {"tasks": tasks, "dataset": self._ns, "pipeline_name": "butterflybench_chunks"}
        params = inspect.signature(cognee.run_custom_pipeline).parameters
        if "skip_connection_test" in params:
            kwargs["skip_connection_test"] = True  # the connection test calls the LLM
        await cognee.run_custom_pipeline(**kwargs)

    def retrieve(self, question: str) -> RetrievalResult:
        if self.is_completion:
            return self._retrieve_context(question)
        cognee = self._cognee
        qtype = self._search_type()
        if self.api == "v2":
            kwargs = {"query_type": qtype, "datasets": [self._ns], "top_k": self.top_k}
            try:
                if "auto_route" in inspect.signature(cognee.recall).parameters:
                    kwargs["auto_route"] = False
            except (TypeError, ValueError):
                pass
            raw = self._run(cognee.recall(question, **kwargs))
        else:
            raw = self._run(
                cognee.search(
                    question, query_type=qtype, datasets=[self._ns], top_k=self.top_k
                )
            )
        raw = list(raw or [])

        texts: list[str] = []
        markers: list[str] = []
        sources: list[str] = []
        for entry in raw:
            source = _field(entry, "source")
            if source == "system":  # memory-state marker, not data
                markers.append(str(_field(entry, "text", "")))
                continue
            if source:
                sources.append(str(source))
            texts.extend(t.strip() for t in _texts_from_result(entry) if t and t.strip())

        meta = {"query_type": self.query_type_name, "n_results": len(raw), "sources": sources}
        if markers:
            meta["markers"] = markers
        return RetrievalResult(context=_truncate("\n\n".join(texts)), items=texts, meta=meta)

    def _retrieve_context(self, question: str) -> RetrievalResult:
        """Completion types: the retrieved context for the reader, Cognee's answer optionally.

        ``search(..., verbose=True)`` returns one dict per searched dataset with
        ``context_result`` (what the completion reads) and ``text_result`` (the
        completion, absent with ``only_context=True``).
        """
        raw = self._run(
            self._cognee.search(
                question,
                query_type=self._search_type(),
                datasets=[self._ns],
                top_k=self.top_k,
                only_context=not self.native,
                verbose=True,
            )
        )
        raw = raw if isinstance(raw, list) else [raw]

        contexts: list[str] = []
        answers: list[str] = []
        errors: list[str] = []
        for entry in raw:
            if entry is None:
                continue
            if not isinstance(entry, dict):
                raise TypeError(f"cognee search(verbose=True) returned {type(entry).__name__}, expected dict")
            if entry.get("error"):
                errors.append(str(entry["error"]))
            contexts.extend(t.strip() for t in _context_texts(entry.get("context_result")) if t.strip())
            if self.native:
                answers.extend(t.strip() for t in _context_texts(entry.get("text_result")) if t.strip())

        meta = {"query_type": self.query_type_name, "n_results": len(raw), "only_context": not self.native}
        if errors:
            meta["errors"] = errors
        answer = "\n".join(answers).strip()
        return RetrievalResult(
            context=_truncate("\n\n".join(contexts)),
            items=contexts,
            native_answer=answer or None,
            meta=meta,
        )

    def end_scenario(self) -> None:
        cognee = self._cognee
        if self._ns is None or cognee is None:
            return
        try:
            if self.reset == "all" and self.mode == "local":
                self._run(cognee.prune.prune_data())
                self._run(cognee.prune.prune_system(metadata=True))
            elif self.reset != "none":
                self._run(cognee.forget(dataset=self._ns))
        finally:
            self._ns = None
            self._pending = []
