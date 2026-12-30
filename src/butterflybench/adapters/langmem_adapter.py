"""LangMem adapter: LangChain's open-source long-term memory library, in-process.

Verified against langmem 0.0.30 (with langgraph 1.3.6, langchain-core 1.9.7,
langchain-openai 1.8.11, trustcall 0.0.39). langmem 0.0.30 imports ``orjson``
without declaring it, so the install line names it:
``pip install langmem==0.0.30 orjson fastembed``.

* LLM: ``langchain_openai.ChatOpenAI`` pointed at OpenRouter's OpenAI-compatible
  API with ``OPENROUTER_API_KEY`` and the model from ``llm="openrouter:<slug>"``
  (or env ``BUTTERFLYBENCH_LLM``; one of them is required), Chat Completions
  (not the Responses API). No temperature is sent unless the ``temperature``
  option is set, as with LangMem's own ``init_chat_model`` from a model string.
* Embeddings: the local fastembed model Cognee uses,
  ``perplexity-ai/pplx-embed-v1-0.6b`` (1024 dims), wrapped as a LangChain
  ``Embeddings`` for a LangGraph ``InMemoryStore(index={"dims", "embed"})``.
  The index uses LangGraph's default field (the whole stored value). Texts are
  embedded one at a time, each by its first ``MAX_EMBED_TOKENS`` tokens: the
  model's memory use grows with the square of the length, LangMem puts no limit
  on how long a memory gets, and fastembed's own limit for it is 131,072 tokens.
* Memory management: ``langmem.create_memory_store_manager`` with LangMem's
  default ``Memory`` schema (one free-text ``content`` field) and default
  instructions. Per session the manager searches the store for related
  memories (``query_limit`` of them), asks the LLM (through trustcall) to
  insert new memories and patch existing ones, then writes the result back to
  the store. ``enable_deletes`` follows the factory's signature default
  (False, ``extraction.py`` ``create_memory_store_manager``; its docstring
  still says True); ``enable_deletes=true`` also lets it remove outdated
  memories. Updates to an existing memory are patches either way.

Isolation: one store namespace per scenario, ``("butterflybench", <run namespace>)``,
passed to LangMem as ``configurable.langgraph_user_id``. ``end_scenario``
deletes every item in that namespace.

Ingest: one manager call per session. Each turn becomes a role/content message
prefixed with the session date ("[2026-03-14] ...", as in the Mem0 OSS
adapter), so extracted memories can carry when a fact was stated. The store's
own timestamps are wall-clock times and are not shown.

Retrieve: ``store.search(namespace, query=question, limit=top_k)`` (cosine
similarity over the local embeddings); each memory's content is one line.

Options
    llm             "openrouter:<model slug>" (required unless env BUTTERFLYBENCH_LLM).
    top_k           memories returned per question, default 10.
    query_limit     related memories the manager reads per session, default 5
                    (LangMem's default).
    max_steps       extraction rounds per session, default 1 (LangMem's default).
    enable_inserts  allow new memories, default True.
    enable_deletes  allow removing memories, default False (LangMem's default).
    max_tokens      LLM output cap per call (default: the model's own).
    temperature     sampling temperature (default: not sent, the model's own).
    embedding_model fastembed model, default pplx-embed-v1-0.6b.
    date_prefix     prefix each turn with "[date] ", default True.

``usage`` counts LLM calls and tokens (and OpenRouter's reported cost) through
a LangChain callback on the chat model. LangMem returns memories, not answers,
so ``native_answer`` is always None.
"""

from __future__ import annotations

import asyncio
import json
import os

from butterflybench.adapters.base import (
    AdapterUnavailable,
    MemoryAdapter,
    RetrievalResult,
)
from butterflybench.schema import Scenario, Session

MAX_CONTEXT_CHARS = 4000
MAX_EMBED_TOKENS = 4096
LANGMEM_VERSION = "0.0.30"
INSTALL_HINT = f"pip install 'langmem=={LANGMEM_VERSION}' orjson fastembed"
NAMESPACE_ROOT = "butterflybench"


def _truncate(text: str, limit: int = MAX_CONTEXT_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 15].rstrip() + "\n...[truncated]"


def _langmem_classes():
    """LangMem / LangChain / LangGraph objects the adapter needs, imported lazily."""
    from langchain_core.callbacks import BaseCallbackHandler  # noqa: PLC0415
    from langchain_core.embeddings import Embeddings  # noqa: PLC0415
    from langchain_openai import ChatOpenAI  # noqa: PLC0415
    from langgraph.store.memory import InMemoryStore  # noqa: PLC0415
    from langmem import create_memory_store_manager  # noqa: PLC0415

    return {
        "BaseCallbackHandler": BaseCallbackHandler,
        "Embeddings": Embeddings,
        "ChatOpenAI": ChatOpenAI,
        "InMemoryStore": InMemoryStore,
        "create_memory_store_manager": create_memory_store_manager,
    }


def bounded_embed_fn(embedder, max_tokens: int = MAX_EMBED_TOKENS):
    """``embedder.embed`` with one text per call, each cut to ``max_tokens``."""
    embedder._load().model.tokenizer.enable_truncation(max_length=max_tokens)
    return lambda texts: [vector for text in texts for vector in embedder.embed([text])]


def make_embeddings(base, embed_fn):
    """A LangChain ``Embeddings`` subclass around ``embed_fn(list[str]) -> vectors``."""

    class LocalEmbeddings(base):
        def embed_documents(self, texts):
            return embed_fn(list(texts))

        def embed_query(self, text):
            return embed_fn([text])[0]

    return LocalEmbeddings()


def make_usage_handler(base, counter):
    """A LangChain callback handler that records each chat completion in ``counter``.

    ``ChatOpenAI`` puts the raw ``usage`` object (OpenRouter's ``cost``
    included) in ``llm_output["token_usage"]``; when that is missing the
    messages' ``usage_metadata`` is summed instead.
    """

    class UsageHandler(base):
        run_inline = True

        def on_llm_end(self, response, **kwargs):
            token_usage = (getattr(response, "llm_output", None) or {}).get("token_usage")
            if isinstance(token_usage, dict) and token_usage:
                counter.record({"usage": token_usage})
                return
            prompt = completion = 0
            for gens in getattr(response, "generations", None) or []:
                for gen in gens:
                    meta = getattr(getattr(gen, "message", None), "usage_metadata", None) or {}
                    prompt += int(meta.get("input_tokens", 0) or 0)
                    completion += int(meta.get("output_tokens", 0) or 0)
            counter.record({"usage": {"prompt_tokens": prompt, "completion_tokens": completion}})

    return UsageHandler()


def memory_text(value) -> str:
    """One line of text for a stored LangMem value ``{"kind": ..., "content": ...}``."""
    content = value.get("content", value) if isinstance(value, dict) else value
    if isinstance(content, dict):
        if set(content) == {"content"}:
            content = content["content"]
        else:
            content = json.dumps(content, ensure_ascii=False, sort_keys=True)
    return " ".join(str(content or "").split())


class LangMemAdapter(MemoryAdapter):
    name = "langmem"
    packages = ("langmem", "langgraph")
    required_env: tuple[str, ...] = ("OPENROUTER_API_KEY",)

    def __init__(self, **options):
        super().__init__(**options)
        from butterflybench.adapters.selfhosted import PPLX_EMBED_MODEL, resolve_llm  # noqa: PLC0415

        self.llm = resolve_llm(options, self.name)
        self.top_k = int(options.get("top_k", 10))
        self.query_limit = int(options.get("query_limit", 5))
        self.max_steps = int(options.get("max_steps", 1))
        self.enable_inserts = bool(options.get("enable_inserts", True))
        self.enable_deletes = bool(options.get("enable_deletes", False))
        self.max_tokens = int(options["max_tokens"]) if options.get("max_tokens") else None
        self.temperature = float(options["temperature"]) if options.get("temperature") is not None else None
        self.embedding_model = options.get("embedding_model") or PPLX_EMBED_MODEL
        self.date_prefix = bool(options.get("date_prefix", True))
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "cost_usd": 0.0}
        self._lm = None
        self._store = None
        self._manager = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ns: tuple[str, ...] | None = None
        self.last_ingest: dict = {}

    # ---- plumbing ------------------------------------------------------
    def _llm_base_url(self) -> str:
        """OpenAI-compatible endpoint for the chat model (tests replace this)."""
        from butterflybench.adapters.selfhosted import openrouter_url  # noqa: PLC0415

        return openrouter_url()

    def _embed_fn(self):
        """``list[str] -> list[vector]`` (tests replace this)."""
        try:
            import fastembed  # noqa: F401, PLC0415
        except ImportError as exc:
            raise AdapterUnavailable(f"fastembed is not installed: {INSTALL_HINT}") from exc
        from butterflybench.adapters.selfhosted import LocalEmbedder  # noqa: PLC0415

        return bounded_embed_fn(LocalEmbedder(self.embedding_model))

    def _embedding_dims(self) -> int:
        from butterflybench.adapters.selfhosted import embedding_dims  # noqa: PLC0415

        return embedding_dims(self.embedding_model)

    def _run(self, coro):
        if self._loop is None:
            raise RuntimeError("LangMemAdapter.setup() was not called")
        return self._loop.run_until_complete(coro)

    def _config(self) -> dict:
        return {"configurable": {"langgraph_user_id": self._ns[1]}}

    def chat_model_kwargs(self) -> dict:
        """Keyword arguments for ``ChatOpenAI`` (public so tests can check them)."""
        kwargs = {
            "model": self.llm,
            "base_url": self._llm_base_url(),
            "api_key": os.environ["OPENROUTER_API_KEY"],
            "use_responses_api": False,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.max_tokens:
            kwargs["max_tokens"] = self.max_tokens
        return kwargs

    # ---- lifecycle -----------------------------------------------------
    def setup(self) -> None:
        super().setup()
        if not self.llm:
            raise AdapterUnavailable("langmem needs a model: pass llm='openrouter:<slug>' or set BUTTERFLYBENCH_LLM")
        try:
            lm = _langmem_classes()
        except ImportError as exc:
            raise AdapterUnavailable(f"langmem is not installed: {INSTALL_HINT}") from exc
        self._lm = lm
        embed_fn = self._embed_fn()
        from butterflybench.adapters.selfhosted import UsageCounter  # noqa: PLC0415

        counter = UsageCounter.into(self)  # counts straight into self.usage
        model = lm["ChatOpenAI"](
            **self.chat_model_kwargs(),
            callbacks=[make_usage_handler(lm["BaseCallbackHandler"], counter)],
        )
        self._store = lm["InMemoryStore"](
            index={"dims": self._embedding_dims(), "embed": make_embeddings(lm["Embeddings"], embed_fn)}
        )
        self._manager = lm["create_memory_store_manager"](
            model,
            enable_inserts=self.enable_inserts,
            enable_deletes=self.enable_deletes,
            query_limit=self.query_limit,
            namespace=(NAMESPACE_ROOT, "{langgraph_user_id}"),
            store=self._store,
        )
        self._loop = asyncio.new_event_loop()

    def teardown(self) -> None:
        if self._loop is not None:
            try:
                self._run(self._loop.shutdown_default_executor())  # embedder threads
            except Exception:  # noqa: BLE001
                pass
            self._loop.close()
            self._loop = None
        self._manager = None
        self._store = None

    # ---- per scenario --------------------------------------------------
    def start_scenario(self, scenario: Scenario) -> None:
        # LangGraph namespace labels cannot contain ".".
        self._ns = (NAMESPACE_ROOT, self.namespace(scenario).replace(".", "_"))
        self.last_ingest = {"sessions": 0, "puts": 0}

    def session_messages(self, session: Session) -> list[dict]:
        prefix = f"[{session.date}] " if self.date_prefix else ""
        return [{"role": t.role, "content": prefix + t.content} for t in session.turns]

    def ingest_session(self, session: Session) -> None:
        messages = self.session_messages(session)
        if not messages:
            return
        puts = self._run(
            self._manager.ainvoke({"messages": messages, "max_steps": self.max_steps}, config=self._config())
        )
        self.last_ingest["sessions"] += 1
        self.last_ingest["puts"] += len(puts or [])

    def retrieve(self, question: str) -> RetrievalResult:
        hits = self._store.search(self._ns, query=question, limit=self.top_k)
        items: list[str] = []
        scores = []
        keys = []
        for h in hits:
            text = memory_text(h.value)
            if not text:
                continue
            items.append(text)
            scores.append(h.score)
            keys.append(h.key)
        return RetrievalResult(
            context=_truncate("\n".join(f"- {t}" for t in items)),
            items=items,
            meta={"scores": scores, "keys": keys, "namespace": list(self._ns)},
        )

    def end_scenario(self) -> None:
        if self._ns is None or self._store is None:
            return
        try:
            while True:
                batch = self._store.search(self._ns, limit=1000)
                if not batch:
                    break
                for item in batch:
                    self._store.delete(item.namespace, item.key)
        finally:
            self._ns = None
