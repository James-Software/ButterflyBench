"""Scoring: turn one answer into an outcome, and many outcomes into metrics.

Answer outcomes (per probe):
    correct   names a current answer and no stale value
              (for "invalidated" probes: says it doesn't know, with no stale value)
    stale     names a stale value and no current answer
    mixed     names both (hedging between old and new)
    abstain   says it doesn't know when the answer was knowable
    wrong     anything else the model said
    blank     no answer came back at all (a reader failure, not a memory failure)

Context flags (per probe, no reader needed):
    evidence_hit  retrieved context contains any evidence string
    stale_hit     retrieved context contains any stale_evidence string

Headline number:
    ButterflyScore = plain mean of five family scores:
      direct       the changed fact itself
      ripple       facts whose new value follows from the change
      invalidated  facts that no longer hold and whose new value is unknown
      stable       facts the change should not touch
      reversal     dependent facts in scenarios where the change was called off
    Forced-choice questions are corrected for guessing: a wrong pick costs what a
    lucky pick earns, so a coin flip averages 0, and saying "unknown" scores 0.
    Each family score is clamped to [0, 1]. Fixed answering rules have known
    scores (``butterflybench floors``): a memory that recalls everything it is told
    and works out nothing scores 60.

Intervals resample whole scenarios within each update style, so every resample
keeps the design's mix and every family is always present.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from butterflybench.matching import contains_any, normalize
from butterflybench.schema import Probe

OUTCOMES = ("correct", "stale", "mixed", "abstain", "wrong", "blank")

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
    if not answer.strip():
        return "blank"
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
    if unknown:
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
    """Which part of ButterflyScore a record counts toward."""
    if rec.get("update_style") == "reversal" and rec["kind"] in ("ripple", "stable") and rec["hop"] >= 1:
        return "reversal"
    return rec["kind"]


def credit(rec: dict) -> float:
    """1 for correct, 0 otherwise. On a forced choice between n options a wrong
    pick costs 1 / (n - 1), so a random pick averages 0. Declining to pick
    ("unknown") is not a guess, so it costs nothing."""
    outcome = rec.get("outcome")
    if outcome == "correct":
        return 1.0
    n = rec.get("n_options") or 0
    if n >= 2 and outcome not in ("abstain", "blank"):
        return -1.0 / (n - 1)
    return 0.0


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


def _clamp(x: float) -> float:
    return min(1.0, max(0.0, x))


def _ratio(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def family_scores(records: list[dict]) -> dict[str, float]:
    """Guess-corrected accuracy per family, clamped to [0, 1]."""
    tot: dict[str, list[float]] = defaultdict(list)
    for r in records:
        tot[family(r)].append(credit(r))
    return {k: _clamp(sum(v) / len(v)) for k, v in tot.items() if v}


def butterfly_score(records: list[dict]) -> float | None:
    """Mean of the five family scores, or None when a family has no questions
    (a mean over fewer families is not comparable)."""
    fam = family_scores(records)
    if any(k not in fam for k in FAMILIES):
        return None
    return round(sum(fam[k] for k in FAMILIES) / len(FAMILIES), 4)


# --------------------------------------------------------------------------
# Intervals. Questions in one scenario are correlated, so scenarios are the unit.
# A system that was run several times scores the mean of its runs, and every
# resample also redraws the runs, so the interval covers how much the
# system varies from one run to the next as well as which scenarios were asked.

BOOTSTRAP_ITERS = 2000
Runs = list  # one run's records, or a list with the records of each run


class ScenarioTotals:
    """Credit and question count per scenario and family, for fast resampling."""

    def __init__(self, records: list[dict]):
        self.totals: dict[str, list[list[float]]] = {}
        self.style: dict[str, str] = {}
        for r in records:
            sid = r["scenario_id"]
            self.style[sid] = r.get("update_style") or ""
            row = self.totals.setdefault(sid, [[0.0, 0] for _ in FAMILIES])
            cell = row[FAMILIES.index(family(r))]
            cell[0] += credit(r)
            cell[1] += 1

    def score(self, ids: Iterable[str]) -> float | None:
        got, n = [0.0] * len(FAMILIES), [0] * len(FAMILIES)
        for sid in ids:
            for i, (c, k) in enumerate(self.totals[sid]):
                got[i] += c
                n[i] += k
        if not all(n):
            return None
        return sum(_clamp(g / k) for g, k in zip(got, n)) / len(FAMILIES)

    def resamples(self, iters: int, seed: int) -> Iterable[list[str]]:
        """Draw scenarios with replacement, keeping the count of each update style."""
        strata: dict[str, list[str]] = defaultdict(list)
        for sid in sorted(self.style):
            strata[self.style[sid]].append(sid)
        rng = random.Random(seed)
        for _ in range(iters):
            yield [x for group in strata.values() for x in rng.choices(group, k=len(group))]


def _totals(runs: Runs) -> list[ScenarioTotals]:
    runs = [runs] if runs and isinstance(runs[0], dict) else runs
    return [ScenarioTotals(r) for r in runs]


def _score(runs: list[ScenarioTotals], ids: list[str]) -> float | None:
    """ButterflyScore over ``ids``, as the mean of the runs' scores."""
    scores = [run.score(ids) for run in runs]
    return None if None in scores else sum(scores) / len(scores)


def _redraw(runs: list[ScenarioTotals], rng: random.Random) -> list[ScenarioTotals]:
    return runs if len(runs) == 1 else rng.choices(runs, k=len(runs))


def _interval(vals: list[float]) -> tuple[float, float]:
    vals = sorted(vals)
    return round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals)) - 1], 4)


def bootstrap_ci(runs: Runs, iters: int = BOOTSTRAP_ITERS, seed: int = 0) -> tuple[float, float] | None:
    """95% interval for ButterflyScore, resampling whole scenarios (and runs, when
    there are several of the same scenarios)."""
    ts = _totals(runs)
    if not ts or len(ts[0].totals) < 2:
        return None
    rng = random.Random(f"runs/{seed}")
    vals = [v for v in (_score(_redraw(ts, rng), ids) for ids in ts[0].resamples(iters, seed)) if v is not None]
    return _interval(vals) if vals else None


def paired_difference(a: Runs, b: Runs, iters: int = BOOTSTRAP_ITERS, seed: int = 0) -> dict | None:
    """ButterflyScore of ``a`` minus ``b`` on the scenarios both answered, with a 95%
    interval. Both see the same resampled scenarios, so scenario difficulty
    cancels out and the interval is tighter than comparing two separate ones.
    Each side can be one run or several; the runs of each are redrawn on their own."""
    ta, tb = _totals(a), _totals(b)
    if not ta or not tb:
        return None
    shared = set.intersection(*(set(t.totals) for t in ta + tb))
    if len(shared) < 2:
        return None
    ta[0].style = {k: v for k, v in ta[0].style.items() if k in shared}
    point = [_score(ts, sorted(shared)) for ts in (ta, tb)]
    if None in point:
        return None
    rng = random.Random(f"runs/{seed}")
    vals = []
    for ids in ta[0].resamples(iters, seed):
        x, y = _score(_redraw(ta, rng), ids), _score(_redraw(tb, rng), ids)
        if x is not None and y is not None:
            vals.append(x - y)
    if not vals:
        return None
    lo, hi = _interval(vals)
    return {"difference": round(point[0] - point[1], 4), "ci95": [lo, hi], "n_scenarios": len(shared),
            "separable": lo > 0 or hi < 0}


def _median(xs: list[float]) -> float | None:
    xs = sorted(xs)
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


def effort(records: list[dict]) -> dict:
    """How much text a system hands back, and how long it takes."""
    ingest = {r["scenario_id"]: r["ingest_s"] for r in records if r.get("ingest_s") is not None}
    seen = [min(r["context_chars"], r.get("budget_chars") or r["context_chars"])
            for r in records if r.get("context_chars") is not None]
    share = [min(r["context_chars"], r.get("budget_chars") or r["context_chars"]) / r["history_chars"]
             for r in records if r.get("history_chars") and r.get("context_chars") is not None]
    search = [r["retrieve_s"] for r in records if r.get("retrieve_s") is not None]
    out = {
        "context_tokens_median": None if not seen else round(_median(seen) / 4),
        "context_share_median": None if not share else round(_median(share), 4),
        "search_s_median": None if not search else round(_median(search), 3),
        "ingest_s_median": None if not ingest else round(_median(list(ingest.values())), 1),
    }
    return {k: v for k, v in out.items() if v is not None}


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
        out["butterfly_score"] = butterfly_score(records)
        out["butterfly_score_ci95"] = bootstrap_ci(records)
        fam = family_scores(records)
        out["family_scores"] = {k: round(fam[k], 4) for k in FAMILIES if k in fam}
        if "direct" in fam and "ripple" in fam:
            # How much worse a system does on knock-on facts than on the fact it was told.
            out["ripple_gap"] = round(fam["direct"] - fam["ripple"], 4)
        outcomes: dict[str, int] = defaultdict(int)
        for r in records:
            outcomes[r.get("outcome", "none")] += 1
        out["outcomes"] = dict(sorted(outcomes.items()))
        out["blank_answers"] = outcomes.get("blank", 0)
        hop_b: dict[int, Bucket] = defaultdict(Bucket)
        for r in records:
            if family(r) == "ripple":
                hop_b[r["hop"]].add(r)
        out["ripple_by_hop"] = {
            str(h): round(_clamp(b.as_dict(True)["score"]), 4) for h, b in sorted(hop_b.items())
        }
    out["effort"] = effort(records)
    for name, g in groups.items():
        out[f"by_{name}"] = {k: b.as_dict(answered) for k, b in sorted(g.items())}
    return out
