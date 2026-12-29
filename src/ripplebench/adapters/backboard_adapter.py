"""Backboard adapter (written against backboard-sdk 1.5.19 and docs.backboard.io).

Backboard is a hosted API for many LLMs with its own long-term memory. Memories
belong to an *assistant* and are shared by its *threads*. A message sent with
``memory_pro="Auto"`` makes Backboard extract facts from it, compare them with
what it holds, and add, update or delete memories. That happens in the
background: the reply names an operation to wait for.

Isolation: one assistant per scenario. ``end_scenario`` resets its memories and
deletes it, which deletes its threads. Needs ``BACKBOARD_API_KEY``.

Spending limit: with ``BACKBOARD_MIN_BALANCE`` set, no story starts once the
account holds less than that many dollars, and the run stops as it does when the
credits are gone. Every job on the account sees the same balance, so it also
holds for parallel ones. Stories already started are finished.

Ingest: each session is a new thread, and each user turn is one message with the
session date in front (Backboard's FAQ recommends temporal markers), as an app
built on Backboard would send it. Backboard's assistant writes its own replies,
so the scripted ones are not sent. The adapter waits for each memory operation
before it sends the next message, so updates arrive in order.

Search: each question is a message in a new thread with ``memory_pro="Readonly"``,
which returns ``retrieved_memories`` without saving anything. That is the only
way to reach Memory Pro's retrieval; ``/memories/search`` is a plain semantic
search. The assistant's own reply becomes ``native_answer``.

Options
    memory          "pro" (default) or "lite" (``memory`` instead of ``memory_pro``).
    llm             model that writes the replies, "openrouter:<slug>" (default: the
                    benchmark's model, on the benchmark's host). Which model extracts
                    the memories is Backboard's choice and isn't documented.
    include_assistant  prefix a user turn with the scripted assistant turn before it
                    (default False).
    track_balance   count cost as the drop in the account's balance (default False).
                    Right only when nothing else uses the account at the time.
    operation_timeout  seconds to wait for a memory operation, default 300.
    poll_interval   seconds between status checks, default 1.
    request_timeout seconds per request, default 180.
"""

from __future__ import annotations

import asyncio
import os
import time

from ripplebench.adapters.base import AdapterUnavailable, MemoryAdapter, OutOfCredits, RetrievalResult
from ripplebench.relay import MEMORY_HOST, MEMORY_MODEL
from ripplebench.schema import Scenario, Session

MAX_CONTEXT_CHARS = 4000
INSTALL_HINT = "pip install 'ripplebench[backboard]'"
MODES = {"pro": "memory_pro", "lite": "memory"}
TRIES = 5


def _truncate(text: str, limit: int = MAX_CONTEXT_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 15].rstrip() + "\n...[truncated]"


def _flag(value) -> bool:
    return value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes")


class BackboardAdapter(MemoryAdapter):
    name = "backboard"
    packages = ("backboard-sdk",)
    required_env: tuple[str, ...] = ("BACKBOARD_API_KEY",)

    def __init__(self, **options):
        super().__init__(**options)
        self.memory = options.get("memory", "pro")
        if self.memory not in MODES:
            raise ValueError(f"backboard memory must be 'pro' or 'lite', not {self.memory!r}")
        llm = options.get("llm") or f"openrouter:{MEMORY_MODEL}"
        provider, _, model = llm.partition(":")
        if not model:
            raise ValueError(f"backboard llm must look like 'provider:model', not {llm!r}")
        self.llm = llm
        self._reply_model = {"llm_provider": provider, "model_name": model}
        if model == MEMORY_MODEL:
            self._reply_model["openrouter"] = {"providers": [MEMORY_HOST], "allow_fallbacks": False}
        self.include_assistant = _flag(options.get("include_assistant", False))
        self.track_balance = _flag(options.get("track_balance", False))
        self.operation_timeout = float(options.get("operation_timeout", 300))
        self.poll_interval = float(options.get("poll_interval", 1))
        self.request_timeout = int(options.get("request_timeout", 180))
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
        if self.track_balance:
            self.usage["cost_usd"] = 0.0
        self._client = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._assistant_id = None
        self._balance_before: float | None = None
        self.min_balance = float(os.environ.get("BACKBOARD_MIN_BALANCE") or 0)
        self._sleep = time.sleep
        self._clock = time.monotonic

    # ---- lifecycle -----------------------------------------------------
    def setup(self) -> None:
        super().setup()
        try:
            from backboard import BackboardClient  # noqa: PLC0415
        except ImportError as exc:
            raise AdapterUnavailable(f"backboard-sdk is not installed: {INSTALL_HINT}") from exc
        self._loop = asyncio.new_event_loop()
        self._client = BackboardClient(api_key=os.environ["BACKBOARD_API_KEY"], timeout=self.request_timeout)

    def teardown(self) -> None:
        if self._loop is not None:
            if self._client is not None:
                self._loop.run_until_complete(self._client.aclose())
            self._loop.close()
            self._loop = self._client = None

    def _call(self, make):
        """Run ``make()``'s coroutine. The SDK doesn't retry, so refused and
        failed requests are sent again here. A timeout is not, because the
        message may have arrived."""
        for attempt in range(1, TRIES + 1):
            try:
                return self._loop.run_until_complete(make())
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                if status == 402:
                    raise OutOfCredits("Backboard has no credits left") from exc
                if status is None or (status != 429 and status < 500) or attempt == TRIES:
                    raise
                self._sleep(2.0**attempt)

    # ---- per scenario --------------------------------------------------
    def start_scenario(self, scenario: Scenario) -> None:
        balance = self._balance() if self.track_balance or self.min_balance else None
        if self.min_balance and balance < self.min_balance:
            raise OutOfCredits(f"Backboard's balance is ${balance:.2f}, under the ${self.min_balance:.2f} it has to keep")
        self._balance_before = balance if self.track_balance else None
        name = self.namespace(scenario)
        self._assistant_id = self._call(lambda: self._client.create_assistant(name=name)).assistant_id

    def _send(self, text: str, mode: str, thread_id=None) -> dict:
        """One message; returns the reply's fields once its memory is saved."""
        kwargs = {MODES[self.memory]: mode, **self._reply_model}
        if thread_id is not None:
            kwargs["thread_id"] = thread_id
        response = self._call(lambda: self._client.send_message(text, assistant_id=self._assistant_id, **kwargs))
        reply = (response.messages or [{}])[-1]
        if reply.get("status") in ("FAILED", "CANCELLED"):
            raise RuntimeError(f"Backboard's reply {reply['status'].lower()}: {str(reply.get('content'))[:300]}")
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += int(reply.get("input_tokens") or 0)
        self.usage["completion_tokens"] += int(reply.get("output_tokens") or 0)
        if reply.get("model_name"):
            host = reply.get("upstream_provider") or reply.get("model_provider")
            served = f"{reply['model_name']} ({host})" if host else reply["model_name"]
            self.llm_served[served] = self.llm_served.get(served, 0) + 1
        if mode == "Auto" and reply.get("memory_operation_id"):
            self._wait(reply["memory_operation_id"])
        return reply

    def _wait(self, operation_id: str) -> None:
        deadline = self._clock() + self.operation_timeout
        while True:
            status = self._call(lambda: self._client.get_memory_operation_status(operation_id)).status.upper()
            if status == "COMPLETED":
                return
            if status == "ERROR" or self._clock() >= deadline:
                raise RuntimeError(f"Backboard's memory operation {operation_id} ended as {status}")
            self._sleep(self.poll_interval)

    def ingest_session(self, session: Session) -> None:
        thread_id, said_before = None, []
        for t in session.turns:
            if t.role != "user":
                said_before.append(t.content)
                continue
            text = f"[{session.date}] {t.content}"
            if self.include_assistant and said_before:
                text = f"[{session.date}] (you said earlier: {' '.join(said_before)})\n{text}"
            said_before = []
            thread_id = self._send(text, "Auto", thread_id).get("thread_id")

    def retrieve(self, question: str) -> RetrievalResult:
        reply = self._send(question, "Readonly")
        found = reply.get("retrieved_memories") or []
        items = [str(m.get("memory") or m.get("content") or m.get("text") or "").strip() for m in found]
        if found and not any(items):
            raise RuntimeError(f"no text in Backboard's retrieved memories, only {sorted(found[0])}")
        items = [i for i in items if i]
        return RetrievalResult(context=_truncate("\n".join(f"- {i}" for i in items)), items=items,
                               native_answer=reply.get("content"), meta={"n_memories": len(items)})

    def end_scenario(self) -> None:
        if self._assistant_id is None or self._client is None:
            return
        assistant_id, self._assistant_id = self._assistant_id, None
        try:
            self._call(lambda: self._client.reset_memories(assistant_id))
        finally:
            self._call(lambda: self._client.delete_assistant(assistant_id))
        if self._balance_before is not None:
            self.usage["cost_usd"] = round(self.usage["cost_usd"] + self._balance_before - self._balance(), 6)

    def _balance(self) -> float:
        # The SDK has no method for it.
        response = self._call(lambda: self._client._make_request("GET", "/billing/balance"))
        return float(response.json()["balance_usd"])
