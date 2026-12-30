"""Zep adapter (verified against zep-cloud 4.2.0).

Zep builds a temporal knowledge graph per user. Each fact is an *edge* with
``valid_at`` / ``invalid_at`` dates, and Zep marks a fact invalid when a later
message contradicts it, which is exactly what ButterflyBench measures.

Isolation: one Zep user per scenario (``user_id`` = run namespace,
``first_name`` = the scenario persona) and one thread per session (or one per
scenario with ``thread_per_session=False``). ``end_scenario`` deletes the user,
which deletes its threads and graph. Needs ``ZEP_API_KEY``.

Ingest: each turn becomes an ``AddMessage`` with the session date as
``reference_time`` (ISO 8601, noon UTC), so Zep's validity dates follow the
story's timeline rather than the time of the run. ``add_messages`` returns a
background task; ``finish_ingest`` polls ``task.get`` until every task has
``succeeded`` / ``partial`` / ``failed`` or ``task_timeout`` passes.

Options
    context_mode       "edges" (default): ``graph.search_edges`` on the user's
                       graph, rendered as fact lines with validity dates.
                       "thread": ``thread.get_context`` of the latest thread
                       (Zep's own context block).
    include_invalid    keep edges whose ``invalid_at`` / ``expired_at`` is set,
                       marked "[no longer true]" (default True, so the reader sees what changed
                       and when; False skips them).
    top_k              edges per question, default 10.
    thread_per_session one Zep thread per session (default True).
    batch_size         messages per ``add_messages`` call, default 30.
    task_timeout       seconds to wait for processing, default 300.
    poll_interval      seconds between task polls, default 2.
    reranker           optional ``search_edges`` reranker name.

Zep returns facts, not answers, so ``native_answer`` is always None.
"""

from __future__ import annotations

import os
import time

from butterflybench.adapters.base import (
    AdapterUnavailable,
    MemoryAdapter,
    RetrievalResult,
)
from butterflybench.schema import Scenario, Session

MAX_CONTEXT_CHARS = 4000
INSTALL_HINT = "pip install 'butterflybench[zep]'"
TASK_DONE = {"succeeded", "partial", "failed", "completed", "cancelled"}


def _truncate(text: str, limit: int = MAX_CONTEXT_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 15].rstrip() + "\n...[truncated]"


def _date(value) -> str:
    return str(value)[:10] if value else ""


class ZepAdapter(MemoryAdapter):
    name = "zep"
    packages = ("zep-cloud",)
    required_env: tuple[str, ...] = ("ZEP_API_KEY",)

    def __init__(self, **options):
        super().__init__(**options)
        self.context_mode = options.get("context_mode", "edges")
        if self.context_mode not in ("edges", "thread"):
            raise ValueError(f"zep context_mode must be 'edges' or 'thread', not {self.context_mode!r}")
        self.include_invalid = bool(options.get("include_invalid", True))
        self.top_k = int(options.get("top_k", 10))
        self.thread_per_session = bool(options.get("thread_per_session", True))
        self.batch_size = max(1, int(options.get("batch_size", 30)))
        self.task_timeout = float(options.get("task_timeout", 300))
        self.poll_interval = float(options.get("poll_interval", 2))
        self._client = None
        self._AddMessage = None
        self._persona = "User"
        self._user_uuid: str | None = None
        self._graph_uuid: str | None = None
        self._thread_uuid: str | None = None
        self._tasks: list[str] = []
        self._sleep = time.sleep
        self._clock = time.monotonic

    def setup(self) -> None:
        super().setup()
        try:
            from zep_cloud import AddMessage  # noqa: PLC0415
            from zep_cloud.client import Zep  # noqa: PLC0415
        except ImportError as exc:
            raise AdapterUnavailable(f"zep-cloud is not installed: {INSTALL_HINT}") from exc
        self._AddMessage = AddMessage
        self._client = Zep(api_key=os.environ["ZEP_API_KEY"])

    # ---- per scenario --------------------------------------------------
    def start_scenario(self, scenario: Scenario) -> None:
        ns = self.namespace(scenario)
        self._persona = scenario.persona or "User"
        user = self._client.user.create(user_id=ns, first_name=self._persona)
        self._user_uuid = user.uuid_
        self._graph_uuid = getattr(user, "graph_uuid", None) or user.uuid_
        self._thread_uuid = None
        self._tasks = []
        if not self.thread_per_session:
            self._thread_uuid = self._new_thread()

    def _new_thread(self) -> str:
        thread = self._client.thread.create(user_uuid=self._user_uuid)
        return thread.uuid_

    def ingest_session(self, session: Session) -> None:
        if self.thread_per_session:
            self._thread_uuid = self._new_thread()
        ref_time = f"{session.date}T12:00:00Z" if len(session.date) == 10 else session.date
        msgs = []
        for t in session.turns:
            name = self._persona if t.role == "user" else "assistant"
            msgs.append(
                self._AddMessage(role=t.role, name=name, content=t.content, reference_time=ref_time)
            )
        for i in range(0, len(msgs), self.batch_size):
            res = self._client.thread.add_messages(
                self._thread_uuid, messages=msgs[i : i + self.batch_size]
            )
            task = getattr(res, "task", None)
            task_uuid = getattr(task, "uuid_", None) if task is not None else None
            if task_uuid:
                status = getattr(task, "status", None)
                if status not in TASK_DONE:
                    self._tasks.append(task_uuid)

    def finish_ingest(self) -> None:
        deadline = self._clock() + self.task_timeout
        pending = list(self._tasks)
        failed = []
        while pending:
            still = []
            for uuid in pending:
                task = self._client.task.get(uuid)
                status = getattr(task, "status", None)
                if status in TASK_DONE:
                    if status == "failed":
                        failed.append(uuid)
                else:
                    still.append(uuid)
            pending = still
            if not pending or self._clock() >= deadline:
                break
            self._sleep(self.poll_interval)
        self._tasks = []
        self.last_ingest = {"pending_after_timeout": pending, "failed": failed}

    def retrieve(self, question: str) -> RetrievalResult:
        if self.context_mode == "thread":
            ctx = self._client.thread.get_context(self._thread_uuid)
            text = (getattr(ctx, "context", None) or "").strip()
            return RetrievalResult(
                context=_truncate(text), items=[text] if text else [], meta={"mode": "thread"}
            )

        kwargs = {"query": question, "page_size": self.top_k}
        if self.options.get("reranker"):
            kwargs["reranker"] = self.options["reranker"]
        page = self._client.graph.search_edges(self._graph_uuid, **kwargs)
        edges = getattr(page, "items", None)
        if edges is None:
            edges = list(page or [])
        edges = list(edges or [])[: self.top_k]

        items: list[str] = []
        skipped = 0
        for e in edges:
            fact = (getattr(e, "fact", None) or "").strip()
            if not fact:
                continue
            ended = getattr(e, "invalid_at", None) or getattr(e, "expired_at", None)
            if ended and not self.include_invalid:
                skipped += 1
                continue
            start = _date(getattr(e, "valid_at", None))
            if ended:
                span = f" (valid {start or '?'} to {_date(ended)}) [no longer true]"
            elif start:
                span = f" (valid from {start})"
            else:
                span = ""
            items.append(fact + span)
        return RetrievalResult(
            context=_truncate("\n".join(f"- {i}" for i in items)),
            items=items,
            meta={"mode": "edges", "n_edges": len(edges), "skipped_invalid": skipped},
        )

    def end_scenario(self) -> None:
        if self._user_uuid is None or self._client is None:
            return
        try:
            self._client.user.delete(self._user_uuid)
        finally:
            self._user_uuid = self._graph_uuid = self._thread_uuid = None
            self._tasks = []
