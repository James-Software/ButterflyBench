"""Baselines that need no product, key or network.

null          retrieves nothing; shows what a reader guesses from priors
full-context  the whole conversation; an upper bound on what is knowable,
              and a test of whether the reader itself handles changes
recency       the most recent turns
bm25          lexical search over individual turns, best matches first

``recency`` and ``bm25`` return as many turns as fit in ``MAX_CONTEXT_CHARS``,
the limit the product adapters also have, so a product that beats them does so
with no more text. The ``top_k`` option sets a fixed number of turns instead.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from butterflybench.adapters.base import MemoryAdapter, RetrievalResult
from butterflybench.schema import Scenario, Session

MAX_CONTEXT_CHARS = 4000

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an the and or but if of to in on at for with my me i you your is am are was were be been "
    "it this that so do does did what which who how when where can could should would now just".split()
)


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class _TurnStore(MemoryAdapter):
    """Keeps every turn as a dated memory line."""

    def start_scenario(self, scenario: Scenario) -> None:
        self.lines: list[str] = []

    def ingest_session(self, session: Session) -> None:
        for t in session.turns:
            self.lines.append(f"[{session.date}] {t.role}: {t.content}")

    def _select(self, ranked: list[int]) -> list[str]:
        """The first turns of ``ranked`` that fit, in chronological order so
        dates read naturally."""
        top_k = self.options.get("top_k")
        if top_k is not None:
            return [self.lines[i] for i in sorted(ranked[: int(top_k)])]
        kept, used = [], 0
        for i in ranked:
            used += len(self.lines[i]) + 1
            if used > MAX_CONTEXT_CHARS:
                break
            kept.append(i)
        return [self.lines[i] for i in sorted(kept)]


class NullAdapter(MemoryAdapter):
    name = "null"

    def start_scenario(self, scenario):
        pass

    def ingest_session(self, session):
        pass

    def retrieve(self, question):
        return RetrievalResult(context="")


class FullContextAdapter(_TurnStore):
    name = "full-context"
    needs_full_history = True

    def retrieve(self, question):
        return RetrievalResult(context="\n".join(self.lines), items=list(self.lines))


class RecencyAdapter(_TurnStore):
    name = "recency"

    def retrieve(self, question):
        items = self._select(list(range(len(self.lines)))[::-1])
        return RetrievalResult(context="\n".join(items), items=items)


class BM25Adapter(_TurnStore):
    name = "bm25"

    def finish_ingest(self) -> None:
        self.docs = [_tokens(line) for line in self.lines]
        self.df: Counter = Counter()
        for d in self.docs:
            self.df.update(set(d))
        self.avgdl = sum(map(len, self.docs)) / max(1, len(self.docs))

    def retrieve(self, question):
        k1, b = 1.5, 0.75
        n = len(self.docs)
        q = _tokens(question)
        scored = []
        for i, d in enumerate(self.docs):
            tf = Counter(d)
            s = 0.0
            for term in q:
                if term not in tf:
                    continue
                idf = math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))
                s += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(d) / self.avgdl))
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        items = self._select([i for _, i in scored])
        return RetrievalResult(context="\n".join(items), items=items, meta={"scores": [s for s, _ in scored[: len(items)]]})
