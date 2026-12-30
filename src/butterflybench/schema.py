"""Data model for ButterflyBench scenarios.

A scenario is a short life story told over several chat sessions. Early
sessions establish facts (some of them *dependent* facts, such as a time zone
that follows from a city). A later session changes a root fact. Probes then
ask about the root fact, about facts that should ripple from the change, and
about facts that should stay the same.

Everything here is stdlib only so the core package installs with no
dependencies.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

# Version of the dataset. Scores are only comparable within one version.
SCHEMA_VERSION = "0.3"
DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data" / f"butterflybench-v{SCHEMA_VERSION}"

ROLES = ("user", "assistant")
# "other" sessions, in the long split only, are about someone the user knows who
# goes through the same kind of change.
SESSION_KINDS = ("background", "filler", "update", "other")

# What a probe tests.
#   direct       the changed root fact itself (hop 0)
#   ripple       a dependent fact whose new value follows from the change plus
#                common world knowledge (hop >= 1)
#   invalidated  a dependent fact the user stated before the change that is no
#                longer true, and whose new value was never given; the right
#                answer is "unknown", the wrong one is the stale value
#   stable       a fact unrelated to the change that must survive it
PROBE_KINDS = ("direct", "ripple", "invalidated", "stable")

# How the change was expressed.
#   explicit     "I moved from Boston to Seattle."
#   implicit     "Finally signed the lease on my place in Capitol Hill!"
#   reversal     a change that is later taken back
#   chain        two changes in a row; only the last one counts
UPDATE_STYLES = ("explicit", "implicit", "reversal", "chain")


@dataclass
class Turn:
    role: str
    content: str


@dataclass
class Session:
    id: str
    date: str  # ISO date, e.g. "2026-03-14"
    kind: str  # one of SESSION_KINDS
    turns: list[Turn]

    def transcript(self) -> str:
        lines = [f"[{self.date}]"]
        lines += [f"{t.role}: {t.content}" for t in self.turns]
        return "\n".join(lines)


@dataclass
class Probe:
    id: str
    question: str
    kind: str  # one of PROBE_KINDS
    hop: int
    # Accepted answers. Any alias matching counts. Empty for "invalidated".
    answers: list[str] = field(default_factory=list)
    # Values that were true before the change. Asserting one is a stale answer.
    stale: list[str] = field(default_factory=list)
    # True when the right answer is "unknown" (the memory cannot know it).
    expects_unknown: bool = False
    # Strings that a good retrieval should surface for this question
    # (any one counts), and strings that show stale context was retrieved.
    evidence: list[str] = field(default_factory=list)
    stale_evidence: list[str] = field(default_factory=list)
    # Dependency path from the root fact, e.g. ["home.city", "home.timezone"].
    path: list[str] = field(default_factory=list)
    note: str = ""
    # For forced-choice questions: every option the question names, gold
    # included. Used to correct accuracy for guessing (1 / len(options)).
    options: list[str] = field(default_factory=list)


@dataclass
class Scenario:
    id: str
    domain: str
    update_style: str
    persona: str  # first name of the user in the story
    ask_date: str  # date the probes are asked, ISO
    sessions: list[Session]
    probes: list[Probe]
    schema_version: str = SCHEMA_VERSION
    tags: list[str] = field(default_factory=list)
    source: str = "generated"  # "generated" or "handwritten"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        sessions = [
            Session(
                id=s["id"],
                date=s["date"],
                kind=s["kind"],
                turns=[Turn(**t) for t in s["turns"]],
            )
            for s in d["sessions"]
        ]
        probes = [Probe(**p) for p in d["probes"]]
        return cls(
            id=d["id"],
            domain=d["domain"],
            update_style=d["update_style"],
            persona=d["persona"],
            ask_date=d["ask_date"],
            sessions=sessions,
            probes=probes,
            schema_version=d.get("schema_version", SCHEMA_VERSION),
            tags=list(d.get("tags", [])),
            source=d.get("source", "generated"),
        )

    def transcript(self) -> str:
        return "\n\n".join(s.transcript() for s in self.sessions)


SPLITS = ("dev", "test", "handwritten", "mini", "long", "tiebreak")


def load_scenarios(path: str | Path) -> list[Scenario]:
    """Load scenarios from a .jsonl file, or every split of a dataset directory.

    For a directory this loads dev, test and handwritten. ``mini`` (a subset
    of dev) and ``long`` (test scenarios with more filler) are left out, so no
    scenario is loaded twice, and so is ``tiebreak``, which has its own ranking.
    """
    p = Path(path)
    if not p.is_dir():
        return list(iter_scenarios(p))
    out: list[Scenario] = []
    for name in ("dev", "test", "handwritten"):
        f = p / f"{name}.jsonl"
        if f.exists():
            out.extend(iter_scenarios(f))
    return out


def load_split(dataset_dir: str | Path, split: str) -> list[Scenario]:
    """Load one named split: dev, test, handwritten, mini, long, tiebreak, or all."""
    if split == "all":
        return load_scenarios(dataset_dir)
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose from {SPLITS + ('all',)}")
    return list(iter_scenarios(Path(dataset_dir) / f"{split}.jsonl"))


def iter_scenarios(path: str | Path) -> Iterator[Scenario]:
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield Scenario.from_dict(json.loads(line))
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}:{line_no}: bad scenario: {exc}") from exc


def fingerprint(scenarios: Iterable[Scenario]) -> str:
    """SHA-256 of a split's stories, so a run can say exactly which ones it used."""
    h = hashlib.sha256()
    for s in scenarios:
        h.update(json.dumps(s.to_dict(), ensure_ascii=False, sort_keys=True).encode("utf-8") + b"\n")
    return h.hexdigest()


def dump_scenarios(scenarios: Iterable[Scenario], path: str | Path) -> int:
    n = 0
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for s in scenarios:
            fh.write(json.dumps(s.to_dict(), ensure_ascii=False, sort_keys=False) + "\n")
            n += 1
    return n
