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
    RippleScore = harmonic mean of five family scores:
      direct       the changed fact itself
      ripple       facts whose new value follows from the change
      invalidated  facts that no longer hold and whose new value is unknown
      stable       facts the change should not touch
      reversal     dependent facts in scenarios where the change was called off
    Forced-choice questions are corrected for guessing, so a coin flip earns 0
    on them, and each family score is clamped to [0, 1]. A system can't score well by
    always answering "unknown" (stable, direct and ripple punish that), by
    never updating (direct, ripple and invalidated punish that), or by
    updating the root fact only (ripple and invalidated punish that).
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
    r"\b(unknown|i (?:do not|don ?t) know|dont know|not sure|no idea|not certain|unclear|not clear"
    r"|no information|not (?:been )?(?:mentioned|stated|specified|given|told|known|recorded)"
    r"|haven ?t (?:told|mentioned|said|shared|given|updated)|didn ?t (?:say|mention|tell)"
    r"|don ?t have (?:that|any|enough|a record)|can ?t (?:tell|say)|cannot (?:tell|say)"
    r"|no record|not in (?:my )?(?:memory|notes)|n a|no longer appl\w*)\b"
)

# Words that, just before a stale value, mean the answer is rejecting it
# ("not the chicken", "no longer Eastern", "moved away from Boston").
_NEGATORS = frozenset(
    "not no longer instead rather than unlike used previously formerly from left "
    "quit sold need anymore".split()
)
# Short words skipped when looking back for a negator ("used to be on Eastern").
_SKIP = frozenset("the a an your my you i in on at to be being of were was is it that this like".split())
_GMT_OFFSET = re.compile(r"\b(?:gmt|utc)\s*[+\-\u2212]\s*\d{1,2}(?::\d{2})?", re.IGNORECASE)


def says_unknown(answer: str) -> bool:
    return bool(_UNKNOWN.search(normalize(answer)))


def _clean(answer: str) -> str:
    # "JST (GMT+9)": the offset is not a claim that the user is on GMT.
    return _GMT_OFFSET.sub(" ", answer)


def _occurrences(tokens: list[str], alias_tokens: list[str]) -> list[int]:
    n = len(alias_tokens)
    return [i for i in range(len(tokens) - n + 1) if tokens[i : i + n] == alias_tokens]


def _negated(tokens: list[str], start: int, length: int) -> bool:
    before = [t for t in tokens[max(0, start - 5) : start] if t not in _SKIP]
    if before and before[-1] in _NEGATORS:
        return True
    after = tokens[start + length : start + length + 2]
    return "anymore" in after or after[:2] == ["any", "more"]


def asserted(answer: str, aliases: list[str], allow_negation: bool = True) -> list[str]:
    """Aliases the answer asserts. With ``allow_negation``, an alias the answer
    explicitly rejects ("not Eastern anymore") does not count."""
    tokens = normalize(_clean(answer)).split()
    hits = []
    for alias in aliases:
        at = normalize(alias).split()
        if not at:
            continue
        occ = _occurrences(tokens, at)
        if not occ:
            continue
        if allow_negation and all(_negated(tokens, i, len(at)) for i in occ):
            continue
        hits.append(alias)
    return hits


def _rejects_old(answer: str) -> bool:
    """For invalidated questions: "that's changed", "not anymore"."""
    n = f" {normalize(answer)} "
    return any(p in n for p in (" no longer ", " not anymore ", " changed ", " anymore "))


def score_answer(probe: Probe, answer: str | None) -> str:
    answer = answer or ""
    gold = asserted(answer, probe.answers, allow_negation=False)
    stale = asserted(answer, probe.stale)
    unknown = says_unknown(answer)

    if probe.expects_unknown:
        if stale:
            return "mixed" if unknown else "stale"
        return "correct" if (unknown or _rejects_old(answer)) else "wrong"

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


FAMILIES = ("direct", "ripple", "invalidated", "stable", "reversal")


def family(rec: dict) -> str:
    """Which part of RippleScore a record counts toward."""
    if rec.get("update_style") == "reversal" and rec["kind"] in ("ripple", "stable") and rec["hop"] >= 1:
        return "reversal"
    return rec["kind"]


def credit(rec: dict) -> float:
    """1 for correct, 0 otherwise; forced-choice questions are corrected for
    guessing, so a random pick averages 0 (and a wrong pick goes below it)."""
    c = 1.0 if rec.get("outcome") == "correct" else 0.0
    n = rec.get("n_options") or 0
    if n >= 2:
        p0 = 1.0 / n
        return (c - p0) / (1 - p0)
    return c


@dataclass
class Bucket:
    n: int = 0
    correct: int = 0
    credit: float = 0.0
    stale: int = 0
    evidence: int = 0
    stale_ctx: int = 0
    n_ctx_stale: int = 0  # probes that have stale_evidence at all

    def add(self, rec: dict) -> None:
        self.n += 1
        if rec.get("outcome") == "correct":
            self.correct += 1
        self.credit += credit(rec)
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
            d["score"] = round(self.credit / self.n, 4) if self.n else None
            d["stale_rate"] = _ratio(self.stale, self.n)
        d["evidence_recall"] = _ratio(self.evidence, self.n)
        d["stale_contamination"] = _ratio(self.stale_ctx, self.n_ctx_stale)
        return d


def _ratio(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def family_scores(records: list[dict]) -> dict[str, float]:
    """Guess-corrected accuracy per family, clamped to [0, 1]."""
    tot: dict[str, list[float]] = defaultdict(list)
    for r in records:
        tot[family(r)].append(credit(r))
    return {k: min(1.0, max(0.0, sum(v) / len(v))) for k, v in tot.items() if v}


def ripple_score(records: list[dict]) -> float | None:
    """Harmonic mean of the family scores present (needs direct, ripple and
    stable). The harmonic mean is low whenever any family is low, so a system
    has to handle every part: the change, its knock-on effects, what it
    invalidates, what it leaves alone, and changes that were called off."""
    fam = family_scores(records)
    if not all(k in fam for k in ("direct", "ripple", "stable")):
        return None
    parts = [fam[k] for k in FAMILIES if k in fam]
    if min(parts) <= 0:
        return 0.0
    return round(len(parts) / sum(1 / x for x in parts), 4)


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
        groups["family"][family(r)].add(r)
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
        fam = family_scores(records)
        out["family_scores"] = {k: round(fam[k], 4) for k in FAMILIES if k in fam}
        if "direct" in fam and "ripple" in fam:
            # How much worse a system does on knock-on facts than on the fact it was told.
            out["ripple_gap"] = round(fam["direct"] - fam["ripple"], 4)
        outcomes: dict[str, int] = defaultdict(int)
        for r in records:
            outcomes[r.get("outcome", "none")] += 1
        out["outcomes"] = dict(sorted(outcomes.items()))
        hop_b: dict[int, Bucket] = defaultdict(Bucket)
        for r in records:
            if family(r) == "ripple":
                hop_b[r["hop"]].add(r)
        out["ripple_by_hop"] = {
            str(h): round(min(1.0, max(0.0, b.as_dict(True)["score"])), 4) for h, b in sorted(hop_b.items())
        }
    for name, g in groups.items():
        out[f"by_{name}"] = {k: b.as_dict(answered) for k, b in sorted(g.items())}
    return out
