"""Graphiti adapter: Zep's open-source temporal knowledge-graph engine, in-process.

Verified against graphiti-core 1.0.1 with its embedded ``relate`` graph store
(``pip install 'graphiti-core[relate]==1.0.1'``, Python 3.11+). Graphiti 1.0
dropped the Kuzu driver; ``RelateDriver`` is its embedded replacement and needs
no database service. The graph lives in ``<temp dir>/graph.relate``.

* LLM: ``OpenAIGenericClient`` (Graphiti's client for OpenAI-compatible
  endpoints) pointed at OpenRouter with ``OPENROUTER_API_KEY`` and the model from
  ``llm="openrouter:<slug>"`` (or env ``BUTTERFLYBENCH_LLM``; one of them is
  required). It asks for ``json_schema`` output (the default) and tells
  OpenRouter to route only to providers that enforce it, because with
  ``json_object`` output some models echo the schema instead of filling it;
  ``structured_output="json_object"`` puts the schema in the prompt instead,
  for models no provider serves with ``json_schema``. Graphiti 1.0 takes
  the LLM as an ``LLMRuntime`` with one model for every prompt.
* Embeddings: the local fastembed model Cognee uses,
  ``perplexity-ai/pplx-embed-v1-0.6b`` (1024 dims, Graphiti's default
  ``EMBEDDING_DIM``), wrapped as a Graphiti ``EmbedderClient``.
* Reranking: none that calls a model. Search uses Graphiti's default hybrid
  search (BM25 + cosine) with RRF fusion; a no-op cross-encoder is passed
  so Graphiti does not build its OpenAI reranker.

Isolation: one Graphiti ``group_id`` per scenario (the run namespace).
``end_scenario`` deletes the group's nodes (``clear_data(driver, [group_id])``).

Ingest: one ``add_episode`` per session (``EpisodeType.message``), the body is
the session's turns as "Name: text" lines (the persona's name for the user,
"Assistant" for the assistant), ``reference_time`` = session date at noon UTC,
so the validity dates Graphiti derives follow the story's timeline.

Retrieve: ``graphiti.search(question, group_ids=[ns], scope=["edges", "nodes"],
limit=top_k, sim_min_score=...)`` returns facts and entities, the two parts of
Graphiti's own context (``search_results_to_context_string``). A fact links two
entities; what concerns only one ("I'm vegan now") can only be in that entity's
summary. Facts come first, rendered like the Zep adapter: "(valid from D)", or
"(valid D1 to D2) [no longer true]" for edges Graphiti invalidated. Then
"name: summary" for each entity that has a summary.

Options
    llm               "openrouter:<model slug>" (required unless env BUTTERFLYBENCH_LLM).
    top_k             facts, and entities, per question, default 10 of each.
    scope             what to search, comma-separated: "edges,nodes" (default) or one
                      of them.
    sim_min_score     lowest cosine similarity a vector match may have, default 0:
                      the ``top_k`` best matches are returned, as in the other
                      adapters. Graphiti's own default is 0.6, which with this
                      embedding model drops most matches. It applies to questions
                      only; ingestion keeps Graphiti's own settings.
    include_invalid   keep invalidated edges, marked (default True).
    structured_output "json_schema" (default) or "json_object".
    max_tokens        LLM output cap per call, default Graphiti's 16384.
    max_coroutines    Graphiti concurrency cap, default 4 (Graphiti's own default is
                      20; its README advises a lower value when the provider
                      returns 429s). It limits parallel calls only.
    embedding_model   fastembed model, default pplx-embed-v1-0.6b.
    root_dir          storage directory (default: a new temp dir per run).
    keep_data         keep the temp dir after teardown (default False).

``usage`` counts LLM calls and tokens (and OpenRouter's reported cost).
Graphiti returns facts, not answers, so ``native_answer`` is always None.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone

from butterflybench.adapters.base import (
    AdapterUnavailable,
    MemoryAdapter,
    RetrievalResult,
)
from butterflybench.schema import Scenario, Session

MAX_CONTEXT_CHARS = 4000
INSTALL_HINT = "pip install 'graphiti-core[relate]==1.0.1' fastembed"


def _truncate(text: str, limit: int = MAX_CONTEXT_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 15].rstrip() + "\n...[truncated]"


def _date(value) -> str:
    if not value:
        return ""
    if isinstance(value, datetime):
        return value.date().isoformat()
    return str(value)[:10]


def _reference_time(date: str) -> datetime:
    d = datetime.fromisoformat(date)
    if d.tzinfo is None:
        d = d.replace(hour=12, tzinfo=timezone.utc) if len(date) <= 10 else d.replace(tzinfo=timezone.utc)
    return d


class _CountingCompletions:
    def __init__(self, inner, counter):
        self._inner = inner
        self._counter = counter

    async def create(self, **kwargs):
        rf = kwargs.get("response_format") or {}
        if rf.get("type") == "json_schema":
            # OpenRouter: route only to providers that enforce the schema.
            extra = dict(kwargs.get("extra_body") or {})
            provider = dict(extra.get("provider") or {})
            provider.setdefault("require_parameters", True)
            extra["provider"] = provider
            kwargs["extra_body"] = extra
        response = await self._inner.create(**kwargs)
        self._counter.record(response)
        return response


class _CountingChat:
    def __init__(self, inner, counter):
        self.completions = _CountingCompletions(inner.completions, counter)


class CountingOpenAI:
    """Wraps an ``AsyncOpenAI`` so every chat completion is counted.

    ``OpenAIGenericClient`` only uses ``client.chat.completions.create``.
    """

    def __init__(self, inner, counter):
        self._inner = inner
        self.chat = _CountingChat(inner.chat, counter)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _graphiti_classes():
    """Graphiti classes the adapter needs, imported lazily."""
    from graphiti_core import Graphiti  # noqa: PLC0415
    from graphiti_core.cross_encoder.client import CrossEncoderClient  # noqa: PLC0415
    from graphiti_core.driver.relate_driver import RelateDriver  # noqa: PLC0415
    from graphiti_core.embedder.client import EmbedderClient  # noqa: PLC0415
    from graphiti_core.llm_client import LLMRuntime, LLMTransport  # noqa: PLC0415
    from graphiti_core.llm_client.config import LLMConfig  # noqa: PLC0415
    from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient  # noqa: PLC0415
    from graphiti_core.nodes import EpisodeType  # noqa: PLC0415
    from graphiti_core.utils.maintenance.graph_data_operations import clear_data  # noqa: PLC0415

    class SchemaEchoTolerantClient(OpenAIGenericClient):
        """Some models answer a JSON-schema prompt with the schema's shape,
        wrapping the real object in {"properties": {...}}. Unwrap it."""

        async def _generate_response(self, *args, **kwargs):
            return unwrap_schema_echo(await super()._generate_response(*args, **kwargs))

    return {
        "Graphiti": Graphiti,
        "CrossEncoderClient": CrossEncoderClient,
        "RelateDriver": RelateDriver,
        "EmbedderClient": EmbedderClient,
        "LLMRuntime": LLMRuntime,
        "LLMTransport": LLMTransport,
        "LLMConfig": LLMConfig,
        "OpenAIGenericClient": SchemaEchoTolerantClient,
        "EpisodeType": EpisodeType,
        "clear_data": clear_data,
    }


_SCHEMA_KEYS = {"properties", "required", "type", "title", "description", "$defs", "additionalProperties"}


def unwrap_schema_echo(data):
    """{"properties": {"a": 1}, "type": "object"} -> {"a": 1}; anything else unchanged."""
    if isinstance(data, dict) and isinstance(data.get("properties"), dict) and set(data) <= _SCHEMA_KEYS:
        return data["properties"]
    return data


def make_embedder_client(base, embed_fn):
    """A Graphiti ``EmbedderClient`` subclass around ``embed_fn(list[str]) -> vectors``."""

    class LocalEmbedderClient(base):
        async def create(self, input_data):
            if isinstance(input_data, str):
                texts = [input_data]
            elif isinstance(input_data, list) and input_data and all(isinstance(x, str) for x in input_data):
                texts = input_data[:1]  # OpenAIEmbedder also returns the first vector
            else:
                raise TypeError("LocalEmbedderClient embeds text only")
            return (await asyncio.to_thread(embed_fn, texts))[0]

        async def create_batch(self, input_data_list):
            return await asyncio.to_thread(embed_fn, list(input_data_list))

    return LocalEmbedderClient()


def make_noop_cross_encoder(base):
    """A cross-encoder that keeps the order it is given (never calls a model)."""

    class NoRerank(base):
        async def rank(self, query, passages):
            n = len(passages)
            return [(p, 1.0 - i / max(n, 1)) for i, p in enumerate(passages)]

    return NoRerank()


class GraphitiAdapter(MemoryAdapter):
    name = "graphiti"
    packages = ("graphiti-core",)
    required_env: tuple[str, ...] = ("OPENROUTER_API_KEY",)

    def __init__(self, **options):
        super().__init__(**options)
        from butterflybench.adapters.selfhosted import PPLX_EMBED_MODEL, resolve_llm  # noqa: PLC0415

        self.llm = resolve_llm(options, self.name)
        self.top_k = int(options.get("top_k", 10))
        self.scope = [x.strip() for x in str(options.get("scope", "edges,nodes")).split(",")]
        if not self.scope or set(self.scope) - {"edges", "nodes"}:
            raise ValueError(f"graphiti scope must be 'edges', 'nodes' or both, not {options.get('scope')!r}")
        self.sim_min_score = float(options.get("sim_min_score", 0.0))
        self.include_invalid = bool(options.get("include_invalid", True))
        self.structured_output = options.get("structured_output", "json_schema")
        if self.structured_output not in ("json_object", "json_schema"):
            raise ValueError(
                f"graphiti structured_output must be 'json_object' or 'json_schema', not {self.structured_output!r}"
            )
        self.max_tokens = int(options["max_tokens"]) if options.get("max_tokens") else None
        self.max_coroutines = int(options.get("max_coroutines", 4))
        self.embedding_model = options.get("embedding_model") or PPLX_EMBED_MODEL
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "cost_usd": 0.0}
        self._g = None
        self._graphiti = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._root: str | None = None
        self._owns_root = False
        self._ns: str | None = None
        self._persona = "User"
        self.last_ingest: dict = {}

    # ---- plumbing ------------------------------------------------------
    def _run(self, coro):
        if self._loop is None:
            raise RuntimeError("GraphitiAdapter.setup() was not called")
        return self._loop.run_until_complete(coro)

    def _openai_client(self):
        """The raw ``AsyncOpenAI`` for OpenRouter (tests replace this)."""
        from openai import AsyncOpenAI  # noqa: PLC0415

        from butterflybench.adapters.selfhosted import openrouter_url  # noqa: PLC0415

        return AsyncOpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url=openrouter_url())

    def _embed_fn(self):
        """``list[str] -> list[vector]`` (tests replace this)."""
        from butterflybench.adapters.selfhosted import LocalEmbedder  # noqa: PLC0415

        return LocalEmbedder(self.embedding_model).embed

    # ---- lifecycle -----------------------------------------------------
    def setup(self) -> None:
        super().setup()
        if not self.llm:
            raise AdapterUnavailable(
                "graphiti needs a model: pass llm='openrouter:<slug>' or set BUTTERFLYBENCH_LLM"
            )
        os.environ.setdefault("GRAPHITI_TELEMETRY_ENABLED", "false")
        try:
            import fastembed  # noqa: F401, PLC0415
        except ImportError as exc:
            raise AdapterUnavailable(f"fastembed is not installed: {INSTALL_HINT}") from exc
        from butterflybench.adapters.selfhosted import UsageCounter, embedding_dims  # noqa: PLC0415

        # Graphiti reads EMBEDDING_DIM at import (its default is 1024, pplx-embed's size).
        os.environ.setdefault("EMBEDDING_DIM", str(embedding_dims(self.embedding_model)))
        try:
            g = _graphiti_classes()
        except ImportError as exc:
            raise AdapterUnavailable(f"graphiti-core is not installed: {INSTALL_HINT}") from exc
        self._g = g

        root = self.options.get("root_dir")
        if root:
            os.makedirs(root, exist_ok=True)
            self._root = os.path.abspath(root)
        else:
            self._root = tempfile.mkdtemp(prefix="butterflybench_graphiti_")
            self._owns_root = True

        counter = UsageCounter.into(self)  # counts straight into self.usage
        client = CountingOpenAI(self._openai_client(), counter)
        from butterflybench.adapters.selfhosted import openrouter_url  # noqa: PLC0415

        config = g["LLMConfig"](
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url=openrouter_url(),
            model=self.llm,
            small_model=self.llm,
        )
        kwargs = {"config": config, "client": client, "structured_output_mode": self.structured_output}
        if self.max_tokens:
            kwargs["max_tokens"] = self.max_tokens
        llm_client = g["OpenAIGenericClient"](**kwargs)
        model_kwargs = {"max_tokens": self.max_tokens} if self.max_tokens else {}
        runtime = g["LLMRuntime"](model=g["LLMTransport"](llm_client).model(self.llm, **model_kwargs))

        self._loop = asyncio.new_event_loop()
        driver = g["RelateDriver"](os.path.join(self._root, "graph.relate"))
        self._graphiti = g["Graphiti"](
            graph_driver=driver,
            embedder=make_embedder_client(g["EmbedderClient"], self._embed_fn()),
            cross_encoder=make_noop_cross_encoder(g["CrossEncoderClient"]),
            llm_runtime=runtime,
            max_coroutines=self.max_coroutines,
        )
        self._run(self._graphiti.build_indices_and_constraints())

    def teardown(self) -> None:
        if self._loop is not None:
            if self._graphiti is not None:
                try:
                    self._run(self._graphiti.close())
                except Exception:  # noqa: BLE001
                    pass
            try:
                self._run(self._loop.shutdown_default_executor())  # embedder threads
            except Exception:  # noqa: BLE001
                pass
            self._loop.close()
            self._loop = None
        self._graphiti = None
        if self._owns_root and self._root and not self.options.get("keep_data", False):
            shutil.rmtree(self._root, ignore_errors=True)

    # ---- per scenario --------------------------------------------------
    def start_scenario(self, scenario: Scenario) -> None:
        # Graphiti group ids allow only ASCII letters, digits, "-" and "_".
        self._ns = re.sub(r"[^A-Za-z0-9_-]", "_", self.namespace(scenario))
        self._persona = scenario.persona or "User"
        self.last_ingest = {"episodes": 0, "nodes": 0, "edges": 0}

    def episode_body(self, session: Session) -> str:
        names = {"user": self._persona, "assistant": "Assistant"}
        return "\n".join(f"{names.get(t.role, t.role)}: {t.content}" for t in session.turns)

    def ingest_session(self, session: Session) -> None:
        if not session.turns:
            return
        res = self._run(
            self._graphiti.add_episode(
                name=f"{self._ns}_{session.id}",
                episode_body=self.episode_body(session),
                source_description=f"chat session on {session.date}",
                reference_time=_reference_time(session.date),
                source=self._g["EpisodeType"].message,
                group_id=self._ns,
            )
        )
        self.last_ingest["episodes"] += 1
        self.last_ingest["nodes"] += len(getattr(res, "nodes", None) or [])
        self.last_ingest["edges"] += len(getattr(res, "edges", None) or [])

    def retrieve(self, question: str) -> RetrievalResult:
        results = self._run(self._graphiti.search(
            question, group_ids=[self._ns], scope=self.scope, limit=self.top_k, sim_min_score=self.sim_min_score))
        edges = list(getattr(results, "edges", None) or [])[: self.top_k]
        items: list[str] = []
        skipped = 0
        for e in edges:
            fact = (getattr(e, "fact", None) or "").strip()
            if not fact:
                continue
            invalid_at = getattr(e, "invalid_at", None)
            # expired_at is the wall-clock time Graphiti superseded the edge, not a
            # story date, so only invalid_at is shown as the end date.
            ended = invalid_at or getattr(e, "expired_at", None)
            if ended and not self.include_invalid:
                skipped += 1
                continue
            start = _date(getattr(e, "valid_at", None))
            if ended:
                span = f" (valid {start or '?'} to {_date(invalid_at) or '?'}) [no longer true]"
            elif start:
                span = f" (valid from {start})"
            else:
                span = ""
            items.append(fact + span)
        nodes = list(getattr(results, "nodes", None) or [])[: self.top_k]
        for n in nodes:
            summary = " ".join((getattr(n, "summary", None) or "").split())
            if summary:
                items.append(f"{n.name}: {summary}")
        return RetrievalResult(
            context=_truncate("\n".join(f"- {i}" for i in items)),
            items=items,
            meta={"n_edges": len(edges), "n_nodes": len(nodes), "skipped_invalid": skipped, "group_id": self._ns},
        )

    def end_scenario(self) -> None:
        if self._ns is None or self._graphiti is None:
            return
        try:
            self._run(self._g["clear_data"](self._graphiti.driver, group_ids=[self._ns]))
        finally:
            self._ns = None
