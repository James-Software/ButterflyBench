"""Letta adapter (verified against letta-client 1.12.1).

Letta (formerly MemGPT) runs a stateful agent that edits its own memory: an
in-context "human" block plus an archival store it writes to with tools. The
benchmark therefore lets the agent manage memory itself: every user turn is
sent to the agent as a message, and the agent decides what to keep.

Isolation: one agent per scenario (named after the run namespace, tagged
``ripplebench``), deleted in ``end_scenario``. Needs ``LETTA_API_KEY`` for Letta
Cloud; set ``LETTA_BASE_URL`` to use a self-hosted server (the key is then
optional).

Ingest (``ingest="messages"``, the only mode): each user turn is sent as
``[YYYY-MM-DD] <text>`` so the agent knows when it was said. Assistant turns
from the scenario are not sent (the agent writes its own replies) unless
``include_assistant=True``, which sends them as extra context in the user
message. Ingest is synchronous, so ``finish_ingest`` does nothing.

Retrieval: ``context`` = the current "human" block + the top archival
passages for the question (``agents.passages.search``).

Native answers (``native=True``, default False): the question is then sent to
the agent and its ``assistant_message`` becomes ``native_answer``. Asking a
question is itself a message, so it changes the agent's state (the question
joins its history, and the agent may even edit memory in response). The
adapter collects the context *before* asking, so a probe's context is never
shaped by its own question, but later probes in the same scenario can see
earlier questions. Keep that in mind when comparing native scores.

Options
    model             LLM handle; option > env ``RIPPLEBENCH_LETTA_MODEL`` >
                      "openai/gpt-4.1-mini".
    embedding         embedding handle, default "openai/text-embedding-3-small".
    top_k             archival passages per question, default 5.
    native            ask the agent for an answer too (default False).
    include_assistant also pass the scenario's assistant turns (default False).
    persona           persona block text.
"""

from __future__ import annotations

import os

from ripplebench.adapters.base import (
    AdapterUnavailable,
    MemoryAdapter,
    RetrievalResult,
)
from ripplebench.schema import Scenario, Session

MAX_CONTEXT_CHARS = 4000
INSTALL_HINT = "pip install 'ripplebench[letta]'"
DEFAULT_MODEL = "openai/gpt-4.1-mini"
DEFAULT_EMBEDDING = "openai/text-embedding-3-small"
DEFAULT_PERSONA = "You are a helpful assistant that remembers facts about the user."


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


class LettaAdapter(MemoryAdapter):
    name = "letta"
    required_env: tuple[str, ...] = ("LETTA_API_KEY",)

    def __init__(self, **options):
        super().__init__(**options)
        ingest = options.get("ingest", "messages")
        if ingest != "messages":
            raise ValueError(f"letta ingest must be 'messages', not {ingest!r}")
        self.model = options.get("model") or os.environ.get("RIPPLEBENCH_LETTA_MODEL") or DEFAULT_MODEL
        self.embedding = options.get("embedding", DEFAULT_EMBEDDING)
        self.top_k = int(options.get("top_k", 5))
        self.native = bool(options.get("native", False))
        self.include_assistant = bool(options.get("include_assistant", False))
        self.persona = options.get("persona", DEFAULT_PERSONA)
        self._client = None
        self._agent_id: str | None = None

    def setup(self) -> None:
        if os.environ.get("LETTA_BASE_URL"):
            self.required_env = ()  # self-hosted servers may run without a key
        super().setup()
        try:
            from letta_client import Letta  # noqa: PLC0415
        except ImportError as exc:
            raise AdapterUnavailable(f"letta-client is not installed: {INSTALL_HINT}") from exc
        kwargs = {}
        if os.environ.get("LETTA_API_KEY"):
            kwargs["api_key"] = os.environ["LETTA_API_KEY"]
        if os.environ.get("LETTA_BASE_URL"):
            kwargs["base_url"] = os.environ["LETTA_BASE_URL"]
        self._client = Letta(**kwargs)

    def start_scenario(self, scenario: Scenario) -> None:
        agent = self._client.agents.create(
            name=self.namespace(scenario),
            model=self.model,
            embedding=self.embedding,
            memory_blocks=[
                {"label": "human", "value": ""},
                {"label": "persona", "value": self.persona},
            ],
            tags=["ripplebench"],
        )
        self._agent_id = agent.id

    def _send(self, text: str):
        return self._client.agents.messages.create(
            self._agent_id, messages=[{"role": "user", "content": text}]
        )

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

    def _human_block(self) -> str:
        try:
            block = self._client.agents.blocks.retrieve("human", agent_id=self._agent_id)
        except Exception:  # noqa: BLE001 - a missing block just means no context
            return ""
        return (getattr(block, "value", None) or "").strip()

    def _passages(self, question: str) -> list[str]:
        resp = self._client.agents.passages.search(self._agent_id, query=question, top_k=self.top_k)
        out = []
        for r in getattr(resp, "results", None) or []:
            content = (getattr(r, "content", None) or "").strip()
            if not content:
                continue
            ts = getattr(r, "timestamp", None)
            out.append(f"{content} (saved {str(ts)[:10]})" if ts else content)
        return out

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
        human = self._human_block()
        passages = self._passages(question)
        parts = []
        if human:
            parts.append("Core memory (human block):\n" + human)
        if passages:
            parts.append("Archival memory:\n" + "\n".join(f"- {p}" for p in passages))
        items = ([human] if human else []) + passages
        native = self._ask(question) if self.native else None  # after context, see docstring
        return RetrievalResult(
            context=_truncate("\n\n".join(parts)),
            items=items,
            native_answer=native,
            meta={"agent_id": self._agent_id, "n_passages": len(passages)},
        )

    def end_scenario(self) -> None:
        if self._agent_id is None or self._client is None:
            return
        try:
            self._client.agents.delete(self._agent_id)
        finally:
            self._agent_id = None
