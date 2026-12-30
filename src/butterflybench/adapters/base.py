"""The adapter interface every memory system implements.

The runner drives an adapter like this, once per scenario:

    adapter.start_scenario(scenario)        # fresh, isolated namespace
    for session in scenario.sessions:
        adapter.ingest_session(session)     # in chronological order
    adapter.finish_ingest()                 # wait for async processing
    for probe in scenario.probes:
        result = adapter.retrieve(probe.question)
    adapter.end_scenario()                  # delete what was stored

``setup()`` and ``teardown()`` run once per benchmark run.

Adapters return *retrieved memory*, not a final answer, so that one fixed
reader model can answer for every system. An adapter may also fill
``native_answer`` when the product answers questions itself (Cognee graph
completion, Letta agents); the runner can score that instead with
``--answer-mode native``.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from butterflybench.schema import Scenario, Session


class AdapterUnavailable(RuntimeError):
    """Raised when an adapter's package or credentials are missing."""


class OutOfCredits(RuntimeError):
    """Raised when a product's account can't pay for more calls. The run stops
    and keeps its finished scenarios."""


@dataclass
class RetrievalResult:
    # Text the reader sees. Adapters should keep it under ~4,000 characters.
    context: str
    # The individual memories, when the system returns discrete items.
    items: list[str] = field(default_factory=list)
    # The product's own answer, when it produces one.
    native_answer: str | None = None
    # Anything useful for debugging (scores, ids, raw types).
    meta: dict = field(default_factory=dict)


class MemoryAdapter(ABC):
    # True for methods defined as "give the reader the whole conversation";
    # they cannot run when the conversation is longer than the memory budget.
    needs_full_history: bool = False

    #: Short name used on the command line and the leaderboard.
    name: str = "base"
    #: Environment variables that must be set for a real run.
    required_env: tuple[str, ...] = ()
    #: The Python distributions that are the product (or its client).
    packages: tuple[str, ...] = ()

    def __init__(self, **options):
        self.options = options
        #: Which models answered the product's own LLM calls, as "model (host)" -> calls.
        self.llm_served: dict[str, int] = {}

    # ---- lifecycle -----------------------------------------------------
    def setup(self) -> None:
        missing = [v for v in self.required_env if not os.environ.get(v)]
        if missing:
            raise AdapterUnavailable(
                f"{self.name} needs these environment variables: {', '.join(missing)}"
            )

    def teardown(self) -> None:
        pass

    @abstractmethod
    def start_scenario(self, scenario: Scenario) -> None: ...

    @abstractmethod
    def ingest_session(self, session: Session) -> None: ...

    def finish_ingest(self) -> None:
        pass

    @abstractmethod
    def retrieve(self, question: str) -> RetrievalResult: ...

    def end_scenario(self) -> None:
        pass

    def diagnostics(self) -> str:
        """Extra text for errors.log when a scenario fails (e.g. a server's log tail)."""
        return ""

    # ---- provenance ----------------------------------------------------
    def versions(self) -> dict[str, str]:
        """Version of everything that makes up the product. Read after ``setup()``."""
        from butterflybench.provenance import installed  # noqa: PLC0415

        return installed(*self.packages)

    def describe(self) -> dict:
        """What ran, for the run's ``provenance``."""
        return {
            "versions": self.versions(),
            "llm": getattr(self, "llm", None) or None,
            "llm_served": dict(self.llm_served),
            "embedding_model": getattr(self, "embedding_model", None),
        }

    # ---- helpers -------------------------------------------------------
    @staticmethod
    def session_text(session: Session) -> str:
        """Plain-text rendering of a session that most products accept."""
        return session.transcript()

    def namespace(self, scenario: Scenario) -> str:
        """A unique, product-safe id for one scenario in one run."""
        run = self.options.get("run_id", "rb")
        return f"{run}_{scenario.id}".replace("-", "_").lower()
