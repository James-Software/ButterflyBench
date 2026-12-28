"""Baselines that need no product, key or network.

null          retrieves nothing; shows what a reader guesses from priors
full-context  the whole conversation; an upper bound on what is knowable,
              and a test of whether the reader itself handles changes
recency       the last k turns only
bm25          lexical search over individual turns, top k
"""

from __future__ import annotations

import math
import re
from collections import Counter

from ripplebench.adapters.base import MemoryAdapter, RetrievalResult
from ripplebench.schema import Scenario, Session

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
        k = int(self.options.get("top_k", 8))
        items = self.lines[-k:]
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
        k = int(self.options.get("top_k", 8))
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
        top = sorted(scored, key=lambda x: (-x[0], x[1]))[:k]
        # Present in chronological order so dates read naturally.
        items = [self.lines[i] for _, i in sorted(top, key=lambda x: x[1])]
        return RetrievalResult(context="\n".join(items), items=items, meta={"scores": [s for s, _ in top]})
