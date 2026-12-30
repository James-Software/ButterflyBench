"""Plain search by meaning: the sessions closest to the question, word for word.

No LLM and no product. Every session is one passage, embedded with the local
model that the self-hosted products use (``LocalEmbedder``), and a question gets
the closest ones that fit in ``MAX_CONTEXT_CHARS``, the limit every adapter has.
A product that beats it does so by more than searching the conversation.
"""

from __future__ import annotations

from butterflybench.adapters.base import MemoryAdapter, RetrievalResult
from butterflybench.adapters.baselines import MAX_CONTEXT_CHARS
from butterflybench.adapters.selfhosted import PPLX_EMBED_MODEL, LocalEmbedder
from butterflybench.schema import Scenario, Session


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    size = (sum(x * x for x in a) * sum(y * y for y in b)) ** 0.5
    return dot / size if size else 0.0


class VectorAdapter(MemoryAdapter):
    name = "vector"
    packages = ("fastembed",)

    def __init__(self, embedder=None, **options):
        super().__init__(**options)
        self._embedder = embedder

    def setup(self) -> None:
        super().setup()
        if self._embedder is None:
            self._embedder = LocalEmbedder()

    def describe(self) -> dict:
        return {**super().describe(), "embedding_model": PPLX_EMBED_MODEL}

    def start_scenario(self, scenario: Scenario) -> None:
        self.passages: list[str] = []
        self.vectors: list[list[float]] = []

    def ingest_session(self, session: Session) -> None:
        text = "\n".join(f"[{session.date}] {t.role}: {t.content}" for t in session.turns)
        self.passages.append(text)
        self.vectors += self._embedder.embed([text])

    def retrieve(self, question: str) -> RetrievalResult:
        """The closest sessions that fit, in the order they happened."""
        (query,) = self._embedder.embed([question])
        near = sorted(range(len(self.passages)), key=lambda i: (-_cosine(query, self.vectors[i]), i))
        kept, used = [], 0
        for i in near:
            used += len(self.passages[i]) + 1
            if used > MAX_CONTEXT_CHARS:
                break
            kept.append(i)
        items = [self.passages[i] for i in sorted(kept)]
        return RetrievalResult(context="\n".join(items), items=items)
