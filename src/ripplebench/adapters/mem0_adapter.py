"""Mem0 adapter (verified against mem0ai 2.2.1).

``mode="hosted"`` (default) uses the Mem0 Platform through ``MemoryClient`` and
needs ``MEM0_API_KEY``. ``mode="oss"`` uses the open-source ``mem0.Memory``
in-process with its default config, which needs ``OPENAI_API_KEY``.

Isolation: each scenario gets its own Mem0 ``user_id`` (the run namespace).
Writes pass ``user_id=ns``; reads pass ``filters={"user_id": ns}`` because the
v3 search / get_all endpoints reject a top-level ``user_id``. ``end_scenario``
calls ``delete_all(user_id=ns)``.

Ingest sends one ``add`` per session with the session's turns as
role/content messages and the session date as ``timestamp`` (Unix seconds), so
Mem0 can order facts in time. Hosted ``add`` is processed in the background:
``finish_ingest`` polls ``get_all`` until the memory count stops changing for
``settle_polls`` polls in a row, or ``settle_seconds`` pass (default 60).

Options
    mode            "hosted" (default) or "oss".
    top_k           memories returned per question, default 10.
    settle_seconds  max wait for background processing, default 60.
    poll_interval   seconds between polls, default 3.
    settle_polls    stable polls needed, default 2.
    use_timestamps  pass session dates as ``timestamp``, default True.
    host            Mem0 API host (hosted mode only).

Mem0 returns memories, not answers, so ``native_answer`` is always None.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone

from ripplebench.adapters.base import (
    AdapterUnavailable,
    MemoryAdapter,
    RetrievalResult,
)
from ripplebench.schema import Scenario, Session

MAX_CONTEXT_CHARS = 4000
INSTALL_HINT = "pip install 'ripplebench[mem0]'"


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
    required_env: tuple[str, ...] = ("MEM0_API_KEY",)

    def __init__(self, **options):
        super().__init__(**options)
        self.mode = options.get("mode", "hosted")
        if self.mode not in ("hosted", "oss"):
            raise ValueError(f"mem0 mode must be 'hosted' or 'oss', not {self.mode!r}")
        self.required_env = ("MEM0_API_KEY",) if self.mode == "hosted" else ("OPENAI_API_KEY",)
        self.top_k = int(options.get("top_k", 10))
        self.settle_seconds = float(options.get("settle_seconds", 60))
        self.poll_interval = float(options.get("poll_interval", 3))
        self.settle_polls = int(options.get("settle_polls", 2))
        self.use_timestamps = bool(options.get("use_timestamps", True))
        self._client = None
        self._ns: str | None = None
        self._added = 0
        self._sleep = time.sleep  # swapped out in tests
        self._clock = time.monotonic

    def setup(self) -> None:
        super().setup()
        os.environ.setdefault("MEM0_TELEMETRY", "False")
        try:
            if self.mode == "hosted":
                from mem0 import MemoryClient  # noqa: PLC0415
            else:
                from mem0 import Memory  # noqa: PLC0415
        except ImportError as exc:
            raise AdapterUnavailable(f"mem0ai is not installed: {INSTALL_HINT}") from exc
        if self.mode == "hosted":
            kwargs = {"api_key": os.environ["MEM0_API_KEY"]}
            if self.options.get("host"):
                kwargs["host"] = self.options["host"]
            self._client = MemoryClient(**kwargs)
        else:
            self._client = Memory()

    def start_scenario(self, scenario: Scenario) -> None:
        self._ns = self.namespace(scenario)
        self._added = 0

    def ingest_session(self, session: Session) -> None:
        messages = [{"role": t.role, "content": t.content} for t in session.turns]
        if not messages:
            return
        kwargs = {"user_id": self._ns, "metadata": {"session_id": session.id, "session_date": session.date}}
        ts = _date_to_unix(session.date) if self.use_timestamps else None
        if ts is not None:
            kwargs["timestamp"] = ts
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
        resp = self._client.search(question, filters={"user_id": self._ns}, top_k=self.top_k)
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
            meta={"scores": scores, "user_id": self._ns},
        )

    def end_scenario(self) -> None:
        if self._ns is None or self._client is None:
            return
        try:
            self._client.delete_all(user_id=self._ns)
        finally:
            self._ns = None
            self._added = 0
