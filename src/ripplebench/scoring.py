"""Scoring: turn one answer into an outcome, and many outcomes into metrics.

Answer outcomes (per probe):
    correct   names a current answer and no stale value
              (for "invalidated" probes: says it doesn't know, with no stale value)
    stale     names a stale value and no current answer
    mixed     names both (hedging between old and new)
    abstain   says it doesn't know when the answer was knowable
    wrong     anything else

Context flags (per probe, no reader needed):
    evidence_hit  retrieved context contains any evidence string
    stale_hit     retrieved context contains any stale_evidence string

Headline number:
    RippleScore = mean(direct accuracy, ripple accuracy, stability accuracy)
    where "ripple accuracy" pools ripple and invalidated probes (everything
    that should have changed because of the update but was not stated in it).
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from ripplebench.matching import contains_any, normalize
from ripplebench.schema import Probe

OUTCOMES = ("correct", "stale", "mixed", "abstain", "wrong")

_UNKNOWN = re.compile(
    r"\b(unknown|i don ?t know|not sure|no information|not (?:been )?(?:mentioned|stated|specified|given|told)"
    r"|don ?t have (?:that|any|enough)|can ?t tell|cannot tell|no record|not in (?:my )?memory)\b"
)


def says_unknown(answer: str) -> bool:
    return bool(_UNKNOWN.search(normalize(answer)))


def score_answer(probe: Probe, answer: str | None) -> str:
    answer = answer or ""
    gold = contains_any(answer, probe.answers)
    stale = contains_any(answer, probe.stale)
    unknown = says_unknown(answer)

    if probe.expects_unknown:
        if stale:
            return "mixed" if unknown else "stale"
        return "correct" if unknown else "wrong"

    if gold and stale:
        return "mixed"
    if gold:
        return "correct"
    if stale:
        return "stale"
    if unknown or not answer.strip():
        return "abstain"
    return "wrong"


def context_flags(probe: Probe, context: str) -> dict:
    return {
        "evidence_hit": bool(contains_any(context, probe.evidence)),
        "stale_hit": bool(contains_any(context, probe.stale_evidence)),
    }


# --------------------------------------------------------------------------
# Aggregation over records written by the runner.


@dataclass
class Bucket:
    n: int = 0
    correct: int = 0
    stale: int = 0
    evidence: int = 0
    stale_ctx: int = 0
    n_ctx_stale: int = 0  # probes that have stale_evidence at all

    def add(self, rec: dict) -> None:
        self.n += 1
        if rec.get("outcome") == "correct":
            self.correct += 1
        if rec.get("outcome") in ("stale", "mixed"):
            self.stale += 1
        if rec.get("evidence_hit"):
            self.evidence += 1
        if rec.get("has_stale_evidence"):
            self.n_ctx_stale += 1
            if rec.get("stale_hit"):
                self.stale_ctx += 1

    def as_dict(self, answered: bool) -> dict:
        d = {"n": self.n}
        if answered:
            d["accuracy"] = _ratio(self.correct, self.n)
            d["stale_rate"] = _ratio(self.stale, self.n)
        d["evidence_recall"] = _ratio(self.evidence, self.n)
        d["stale_contamination"] = _ratio(self.stale_ctx, self.n_ctx_stale)
        return d


def _ratio(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def _family(rec: dict) -> str:
    """direct / ripple / stable: the three parts of RippleScore."""
    kind = rec["kind"]
    if kind in ("ripple", "invalidated"):
        return "ripple"
    return kind


def ripple_score(records: list[dict]) -> float | None:
    fam: dict[str, list[int]] = defaultdict(list)
    for r in records:
        fam[_family(r)].append(1 if r.get("outcome") == "correct" else 0)
    parts = [sum(v) / len(v) for k, v in fam.items() if k in ("direct", "ripple", "stable") and v]
    if len(parts) < 3:
        return None
    return round(sum(parts) / 3, 4)


def bootstrap_ci(records: list[dict], iters: int = 1000, seed: int = 0) -> tuple[float, float] | None:
    """95% interval for RippleScore, resampling whole scenarios."""
    by_scn: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_scn[r["scenario_id"]].append(r)
    ids = sorted(by_scn)
    if len(ids) < 2:
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(iters):
        sample: list[dict] = []
        for _ in ids:
            sample.extend(by_scn[rng.choice(ids)])
        v = ripple_score(sample)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    vals.sort()
    return (round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals)) - 1], 4))


def summarize(records: Iterable[dict], answered: bool = True) -> dict:
    records = list(records)
    groups: dict[str, dict[str, Bucket]] = {
        "kind": defaultdict(Bucket),
        "hop": defaultdict(Bucket),
        "family": defaultdict(Bucket),
        "domain": defaultdict(Bucket),
        "update_style": defaultdict(Bucket),
    }
    total = Bucket()
    for r in records:
        total.add(r)
        groups["kind"][r["kind"]].add(r)
        groups["hop"][str(r["hop"])].add(r)
        groups["family"][_family(r)].add(r)
        groups["domain"][r["domain"]].add(r)
        groups["update_style"][r["update_style"]].add(r)

    out: dict = {
        "n_probes": len(records),
        "n_scenarios": len({r["scenario_id"] for r in records}),
        "overall": total.as_dict(answered),
    }
    if answered:
        out["ripple_score"] = ripple_score(records)
        out["ripple_score_ci95"] = bootstrap_ci(records)
        fam = {k: b.as_dict(True).get("accuracy") for k, b in groups["family"].items()}
        if fam.get("direct") is not None and fam.get("ripple") is not None:
            # How much worse a system does on knock-on facts than on the fact it was told.
            out["ripple_gap"] = round(fam["direct"] - fam["ripple"], 4)
        outcomes: dict[str, int] = defaultdict(int)
        for r in records:
            outcomes[r.get("outcome", "none")] += 1
        out["outcomes"] = dict(sorted(outcomes.items()))
        hop_b: dict[int, Bucket] = defaultdict(Bucket)
        for r in records:
            if r["kind"] == "ripple":
                hop_b[r["hop"]].add(r)
        out["ripple_by_hop"] = {str(h): b.as_dict(True)["accuracy"] for h, b in sorted(hop_b.items())}
    for name, g in groups.items():
        out[f"by_{name}"] = {k: b.as_dict(answered) for k, b in sorted(g.items())}
    return out
