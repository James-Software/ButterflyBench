"""Mem0 adapters (verified against mem0ai 2.2.1).

``mem0`` (``mode="hosted"``, the default) uses the Mem0 Platform through
``MemoryClient`` and needs ``MEM0_API_KEY``.

``mem0-oss`` (same as ``mem0`` with ``mode="oss"``) runs the open-source
``mem0.Memory`` in this process, built with ``Memory.from_config``:

* LLM: Mem0's ``openai`` provider. With ``llm="openrouter:<slug>"`` (or env
  ``BUTTERFLYBENCH_LLM``) it calls OpenRouter with ``OPENROUTER_API_KEY`` (Mem0's
  OpenAI provider switches to OpenRouter by itself whenever that variable is
  set). Without ``llm`` it uses Mem0's default OpenAI model and
  ``OPENAI_API_KEY``.
* Embeddings: Mem0's ``fastembed`` provider with the local model Cognee uses,
  ``perplexity-ai/pplx-embed-v1-0.6b`` (1024 dims, no key; option
  ``embedding_model`` to change it).
* Vector store: local on-disk Qdrant, and the history SQLite file, both in a
  fresh temp dir per run. Telemetry is off (``MEM0_TELEMETRY=False``).

Isolation: each scenario gets its own Mem0 ``user_id`` (the run namespace).
Writes pass ``user_id=ns``; reads pass ``filters={"user_id": ns}`` because the
search / get_all calls reject a top-level ``user_id``. ``end_scenario`` calls
``delete_all(user_id=ns)``.

Ingest sends one ``add`` per session with the session's turns as
role/content messages (``infer=True``: one LLM call extracts the facts).

* Hosted: the session date goes in as ``timestamp`` (Unix seconds). ``add`` is
  processed in the background: ``finish_ingest`` polls ``get_all`` until the
  memory count stops changing for ``settle_polls`` polls in a row, or
  ``settle_seconds`` pass (default 60).
* OSS: ``Memory.add`` rejects ``timestamp`` (Platform only) and is
  synchronous. Each turn is prefixed with its date ("[2026-03-14] ...", as in
  the Cognee adapter) so the extractor sees when it was said, and the session
  date (noon UTC) is passed as the ``created_at`` metadata, which Mem0 keeps as
  the memory's creation time. OSS 2.x extraction is add-only: it never updates
  or deletes an older memory, so old and new facts both stay searchable.
  Mem0's extraction prompt also carries an "Observation Date" for resolving
  relative dates; OSS ``add`` has no parameter for it, so it is the day of the
  run, and the date prefix is the only place the session date appears.

Retrieval is ``search(question, filters={"user_id": ns}, top_k=top_k)`` with
Mem0's defaults otherwise (no reranker), except the similarity cutoff in oss
mode, see ``threshold``. OSS search is hybrid:
vector similarity plus BM25 (Qdrant's ``Qdrant/bm25`` sparse model through
fastembed) and an entity boost (spaCy ``en_core_web_sm``, from
``mem0ai[nlp]``). Mem0 drops BM25 or the entity boost with only a log warning
when a model cannot load; ``setup()`` checks both and raises unless
``require_hybrid_search=False``.

Options
    mode            "hosted" (default for ``mem0``) or "oss".
    top_k           memories returned per question, default 10 (hosted) or
                    20 (oss, ``Memory.search``'s default).
    threshold       lowest vector similarity a memory may have (oss only), default 0:
                    the ``top_k`` best matches are returned, as in the other
                    adapters. Mem0's own default is 0.1, which with this embedding
                    model drops memories that belong to the question.
    settle_seconds  max wait for background processing, default 60 (hosted).
    poll_interval   seconds between polls, default 3 (hosted).
    settle_polls    stable polls needed, default 2 (hosted).
    use_timestamps  pass session dates as ``timestamp`` (hosted) or
                    ``created_at`` metadata (oss), default True.
    host            Mem0 API host (hosted mode only).
    llm             "openrouter:<model slug>" (oss only).
    embedding_model fastembed model (oss only), default pplx-embed-v1-0.6b.
    date_prefix     prefix each turn with "[date] " (oss only), default True.
    max_tokens      LLM output cap (oss only), Mem0's default 2000.
    require_hybrid_search  fail setup when BM25 or spaCy cannot load (oss only),
                    default True.
    root_dir        storage directory (oss only; default: new temp dir per run).
    keep_data       keep the temp dir after teardown (default False).

``usage`` counts the OSS LLM calls and tokens (and OpenRouter's reported cost).
Mem0 returns memories, not answers, so ``native_answer`` is always None.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from datetime import datetime, timezone

from butterflybench.adapters.base import (
    AdapterUnavailable,
    MemoryAdapter,
    RetrievalResult,
)
from butterflybench.schema import Scenario, Session

MAX_CONTEXT_CHARS = 4000
INSTALL_HINT = "pip install 'butterflybench[mem0]'"
OSS_INSTALL_HINT = "pip install 'mem0ai[nlp]==2.2.1' fastembed"


def _truncate(text: str, limit: int = MAX_CONTEXT_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 15].rstrip() + "\n...[truncated]"


def _results(resp) -> list:
    if resp is None:
        return []
    if isinstance(resp, list):
        return resp
    if isinstance(resp, dict):
        for key in ("results", "memories"):
            if isinstance(resp.get(key), list):
                return resp[key]
    return []


def _count(resp) -> int:
    if isinstance(resp, dict) and isinstance(resp.get("count"), int):
        return resp["count"]
    return len(_results(resp))


def _date_to_unix(date: str) -> int | None:
    try:
        d = datetime.fromisoformat(date)
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(hour=12, tzinfo=timezone.utc) if len(date) <= 10 else d.replace(tzinfo=timezone.utc)
    return int(d.timestamp())


def _short_date(value) -> str:
    if not value:
        return ""
    return str(value)[:10]


class Mem0Adapter(MemoryAdapter):
    name = "mem0"
    packages = ("mem0ai",)
    required_env: tuple[str, ...] = ("MEM0_API_KEY",)
    default_mode = "hosted"

    def __init__(self, **options):
        super().__init__(**options)
        self.mode = options.get("mode", self.default_mode)
        if self.mode not in ("hosted", "oss"):
            raise ValueError(f"mem0 mode must be 'hosted' or 'oss', not {self.mode!r}")
        self.llm = ""
        if self.mode == "oss":
            from butterflybench.adapters.selfhosted import PPLX_EMBED_MODEL, resolve_llm  # noqa: PLC0415

            self.llm = resolve_llm(options, self.name)
            self.embedding_model = options.get("embedding_model") or PPLX_EMBED_MODEL
            self.required_env = ("OPENROUTER_API_KEY",) if self.llm else ("OPENAI_API_KEY",)
        else:
            if options.get("llm"):
                raise ValueError("mem0 llm=openrouter:... applies to mode='oss' (use the mem0-oss adapter)")
            self.required_env = ("MEM0_API_KEY",)
        self.top_k = int(options.get("top_k", 20 if self.mode == "oss" else 10))
        self.threshold = float(options.get("threshold", 0.0))
        self.require_hybrid_search = bool(options.get("require_hybrid_search", True))
        self.search_features: dict = {}
        self.settle_seconds = float(options.get("settle_seconds", 60))
        self.poll_interval = float(options.get("poll_interval", 3))
        self.settle_polls = int(options.get("settle_polls", 2))
        self.use_timestamps = bool(options.get("use_timestamps", True))
        self.date_prefix = bool(options.get("date_prefix", True))
        # LLM usage is only visible in-process (OSS); the Platform bills it server-side.
        self.usage = (
            {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "cost_usd": 0.0} if self.mode == "oss" else None
        )
        self._client = None
        self._ns: str | None = None
        self._added = 0
        self._root: str | None = None
        self._owns_root = False
        self._sleep = time.sleep  # swapped out in tests
        self._clock = time.monotonic

    def setup(self) -> None:
        super().setup()
        os.environ.setdefault("MEM0_TELEMETRY", "False")
        if self.mode == "oss":
            self._setup_oss()
            return
        try:
            from mem0 import MemoryClient  # noqa: PLC0415
        except ImportError as exc:
            raise AdapterUnavailable(f"mem0ai is not installed: {INSTALL_HINT}") from exc
        kwargs = {"api_key": os.environ["MEM0_API_KEY"]}
        if self.options.get("host"):
            kwargs["host"] = self.options["host"]
        self._client = MemoryClient(**kwargs)

    # ---- OSS -----------------------------------------------------------
    def _make_root(self) -> str:
        root = self.options.get("root_dir")
        if root:
            os.makedirs(root, exist_ok=True)
            return os.path.abspath(root)
        self._owns_root = True
        return tempfile.mkdtemp(prefix="butterflybench_mem0_")

    def oss_config(self, root: str) -> dict:
        """The ``Memory.from_config`` dict (public so tests can check it)."""
        from butterflybench.adapters.selfhosted import (  # noqa: PLC0415
            UsageCounter,
            embedding_dims,
            openrouter_url,
        )

        counter = UsageCounter.into(self)  # counts straight into self.usage

        def _on_response(llm, response, params):  # mem0's response_callback signature
            counter.record(response)

        llm_cfg: dict = {"response_callback": _on_response}
        if self.llm:
            llm_cfg.update(
                model=self.llm,
                api_key=os.environ["OPENROUTER_API_KEY"],
                openrouter_base_url=openrouter_url(),
            )
        if self.options.get("max_tokens"):
            llm_cfg["max_tokens"] = int(self.options["max_tokens"])
        dims = embedding_dims(self.embedding_model)
        return {
            "llm": {"provider": "openai", "config": llm_cfg},
            "embedder": {
                "provider": "fastembed",
                "config": {"model": self.embedding_model, "embedding_dims": dims},
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": "butterflybench",
                    "embedding_model_dims": dims,
                    "path": os.path.join(root, "qdrant"),
                    "on_disk": True,
                },
            },
            "history_db_path": os.path.join(root, "history.db"),
        }

    def _setup_oss(self) -> None:
        if not self.llm and os.environ.get("OPENROUTER_API_KEY"):
            # Mem0's OpenAI provider sends every call to OpenRouter whenever this
            # variable is set, where its default model name ("gpt-5-mini") is not valid.
            raise AdapterUnavailable(
                "mem0-oss: OPENROUTER_API_KEY is set, so pick the model with "
                "llm='openrouter:<slug>' or BUTTERFLYBENCH_LLM (or unset OPENROUTER_API_KEY to use OpenAI)"
            )
        try:
            import fastembed  # noqa: F401, PLC0415
        except ImportError as exc:
            raise AdapterUnavailable(f"fastembed is not installed: {OSS_INSTALL_HINT}") from exc
        from butterflybench.adapters.selfhosted import PPLX_EMBED_MODEL, register_pplx_embed  # noqa: PLC0415

        if self.embedding_model == PPLX_EMBED_MODEL:
            register_pplx_embed()  # before mem0 builds its fastembed TextEmbedding
        self._root = self._make_root()
        os.environ.setdefault("MEM0_DIR", os.path.join(self._root, "mem0_home"))
        try:
            from mem0 import Memory  # noqa: PLC0415
        except ImportError as exc:
            raise AdapterUnavailable(f"mem0ai is not installed: {OSS_INSTALL_HINT}") from exc
        self._client = Memory.from_config(self.oss_config(self._root))
        self.search_features = self._hybrid_search_features()
        missing = [k for k, ok in self.search_features.items() if ok is False]
        if missing and self.require_hybrid_search:
            self.teardown()
            raise AdapterUnavailable(
                f"mem0-oss: {', '.join(missing)} unavailable, so Mem0 search would run without it. "
                "BM25 needs fastembed's Qdrant/bm25 model (downloaded on first use); the entity boost "
                "needs spaCy and en_core_web_sm (pip install 'mem0ai[nlp]'; python -m spacy download "
                "en_core_web_sm). Pass require_hybrid_search=False to run without them."
            )

    def _hybrid_search_features(self) -> dict:
        """Which of Mem0's hybrid-search signals loaded: True, False, or None (unknown)."""
        features: dict = {"bm25": None, "spacy": None}
        store = getattr(self._client, "vector_store", None)
        get_encoder = getattr(store, "_get_bm25_encoder", None)
        if callable(get_encoder):
            features["bm25"] = bool(getattr(store, "_has_bm25_slot", False)) and get_encoder() is not None
        try:
            from mem0.utils import spacy_models  # noqa: PLC0415
        except ImportError:
            return features
        features["spacy"] = spacy_models.get_nlp_full() is not None and spacy_models.get_nlp_lemma() is not None
        return features

    def teardown(self) -> None:
        if self.mode == "oss" and self._client is not None:
            close = getattr(self._client, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass
            self._client = None
        if self._owns_root and self._root and not self.options.get("keep_data", False):
            shutil.rmtree(self._root, ignore_errors=True)

    def start_scenario(self, scenario: Scenario) -> None:
        self._ns = self.namespace(scenario)
        self._added = 0

    def ingest_session(self, session: Session) -> None:
        prefix = f"[{session.date}] " if (self.mode == "oss" and self.date_prefix) else ""
        messages = [{"role": t.role, "content": prefix + t.content} for t in session.turns]
        if not messages:
            return
        metadata = {"session_id": session.id, "session_date": session.date}
        kwargs = {"user_id": self._ns, "metadata": metadata}
        ts = _date_to_unix(session.date) if self.use_timestamps else None
        if ts is not None:
            if self.mode == "hosted":
                kwargs["timestamp"] = ts
            else:
                # OSS add() rejects ``timestamp``; a ``created_at`` in metadata
                # becomes the memory's creation time instead of "now".
                metadata["created_at"] = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
        if self.mode == "oss":
            kwargs["infer"] = True
        self._client.add(messages, **kwargs)
        self._added += 1

    def _get_all(self):
        if self.mode == "hosted":
            return self._client.get_all(filters={"user_id": self._ns}, page_size=1000)
        return self._client.get_all(filters={"user_id": self._ns}, top_k=1000)

    def finish_ingest(self) -> None:
        if self.mode != "hosted" or not self._added:
            return  # OSS add is synchronous
        deadline = self._clock() + self.settle_seconds
        last = -1
        stable = 0
        while True:
            n = _count(self._get_all())
            if n == last and n > 0:
                stable += 1
                if stable >= self.settle_polls:
                    return
            else:
                stable = 0
            last = n
            if self._clock() >= deadline:
                return
            self._sleep(self.poll_interval)

    def retrieve(self, question: str) -> RetrievalResult:
        cutoff = {"threshold": self.threshold} if self.mode == "oss" else {}
        resp = self._client.search(question, filters={"user_id": self._ns}, top_k=self.top_k, **cutoff)
        items: list[str] = []
        lines: list[str] = []
        scores = []
        for m in _results(resp):
            if not isinstance(m, dict):
                continue
            text = (m.get("memory") or m.get("text") or "").strip()
            if not text:
                continue
            created = _short_date(m.get("created_at"))
            updated = _short_date(m.get("updated_at"))
            stamp = ""
            if created and updated and updated != created:
                stamp = f" (created {created}, updated {updated})"
            elif created:
                stamp = f" (created {created})"
            items.append(text + stamp)
            lines.append(f"- {text}{stamp}")
            scores.append(m.get("score"))
        return RetrievalResult(
            context=_truncate("\n".join(lines)),
            items=items,
            meta={"scores": scores, "user_id": self._ns, "mode": self.mode,
                  **({"search_features": self.search_features} if self.mode == "oss" else {})},
        )

    def end_scenario(self) -> None:
        if self._ns is None or self._client is None:
            return
        try:
            self._client.delete_all(user_id=self._ns)
        finally:
            self._ns = None
            self._added = 0


class Mem0OSSAdapter(Mem0Adapter):
    """Open-source Mem0 in-process (``mem0-oss``): ``Mem0Adapter`` with ``mode="oss"``."""

    name = "mem0-oss"
    default_mode = "oss"
    required_env: tuple[str, ...] = ("OPENAI_API_KEY",)
