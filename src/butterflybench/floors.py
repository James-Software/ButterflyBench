"""Scores of trivial answering strategies, as reference floors.

Each strategy answers from the probe's own labels instead of from memory, so
it shows what a system could score by following a fixed rule. A real system
should beat every row; ButterflyScore is designed so that none of these does well.
"""

from __future__ import annotations

from typing import Callable

from butterflybench.schema import Probe, Scenario
from butterflybench.scoring import butterfly_score, family_scores, score_answer

Strategy = Callable[[Scenario, Probe], str]


def _first(xs: list[str], default: str = "UNKNOWN") -> str:
    return xs[0] if xs else default


def always_unknown(scn: Scenario, p: Probe) -> str:
    return "UNKNOWN"


def never_update(scn: Scenario, p: Probe) -> str:
    """Answers with what was true before any change."""
    if scn.update_style == "reversal":
        return _first(p.answers)  # the change was called off, so old values are right
    return _first(p.stale, _first(p.answers))


def root_only(scn: Scenario, p: Probe) -> str:
    """Updates the fact it was told about and nothing that depends on it."""
    if p.kind in ("direct", "stable") or scn.update_style == "reversal":
        return _first(p.answers)
    return _first(p.stale)


def cautious(scn: Scenario, p: Probe) -> str:
    """Updates the root, keeps stable facts, and says UNKNOWN to every dependent
    fact unless it can guess between named options."""
    if p.kind in ("direct", "stable"):
        return _first(p.answers)
    if p.options:
        return p.options[-1]  # option order is balanced, so this is a coin flip
    return "UNKNOWN"


def oracle(scn: Scenario, p: Probe) -> str:
    return "UNKNOWN" if p.expects_unknown else _first(p.answers)


STRATEGIES: dict[str, Strategy] = {
    "always-unknown": always_unknown,
    "never-update": never_update,
    "root-only": root_only,
    "cautious-guesser": cautious,
    "oracle (sanity check)": oracle,
}


def records_for(scenarios: list[Scenario], strategy: Strategy) -> list[dict]:
    out = []
    for scn in scenarios:
        for p in scn.probes:
            out.append(
                {
                    "scenario_id": scn.id,
                    "kind": p.kind,
                    "hop": p.hop,
                    "domain": scn.domain,
                    "update_style": scn.update_style,
                    "n_options": len(p.options),
                    "outcome": score_answer(p, strategy(scn, p)),
                }
            )
    return out


def rule_scores(scenarios: list[Scenario]) -> dict[str, dict]:
    """ButterflyScore and family scores of every fixed rule."""
    out = {}
    for name, fn in STRATEGIES.items():
        recs = records_for(scenarios, fn)
        out[name] = {"score": butterfly_score(recs), "families": {k: round(v, 4) for k, v in family_scores(recs).items()}}
    return out


def floors(scenarios: list[Scenario]) -> dict[str, float | None]:
    return {name: butterfly_score(records_for(scenarios, fn)) for name, fn in STRATEGIES.items()}
