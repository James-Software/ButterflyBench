"""Build LEADERBOARD.md from saved run summaries."""

from __future__ import annotations

import json
from pathlib import Path


def _pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}"


def label(s: dict) -> str:
    """System name plus any non-default adapter options, so variants are distinct."""
    opts = s.get("adapter_options") or {}
    if not opts:
        return s["system"]
    return f"{s['system']} ({', '.join(f'{k}={v}' for k, v in sorted(opts.items()))})"


BASELINES = {"null", "recency", "bm25", "full-context"}
HOSTED = {"mem0", "zep", "letta"}


def kind(s: dict) -> str:
    """baseline, self-hosted (open source, run on the benchmark machine) or hosted (vendor API)."""
    system = s["system"]
    if system in BASELINES:
        return "baseline"
    if system in HOSTED or (s.get("adapter_options") or {}).get("mode") == "cloud":
        return "hosted"
    return "self-hosted"


def collect(results_dir: str | Path) -> list[dict]:
    out = []
    for f in sorted(Path(results_dir).glob("*/summary.json")):
        s = json.loads(f.read_text())
        s.setdefault("run_id", f.parent.name)
        out.append(s)
    return out


INTRO = (
    "RippleScore is the harmonic mean of five family scores: the changed fact itself (direct), "
    "facts whose new value follows from it (ripple), facts it makes unknown (invalidated), facts "
    "it should leave alone (stable), and dependent facts when a change is called off (reversal). "
    "Forced-choice questions are corrected for guessing, so a coin flip scores 0 on them. The "
    "harmonic mean is low whenever any family is low, so a system has to handle all five. "
    "Stale is the share of answers that repeat an out-of-date value (lower is better)."
)


def render(summaries: list[dict], floors: dict[str, float | None] | None = None) -> str:
    answered = [s for s in summaries if s.get("answer_mode") in ("reader", "native")]
    context_only = [s for s in summaries if s.get("answer_mode") == "context"]
    lines = ["# RippleBench leaderboard", "", INTRO, ""]
    if answered:
        lines += [
            "| System | Type | Split | Answered by | RippleScore (95% CI) | Direct | Ripple hop 1 | Ripple hop 2 | "
            "Invalidated | Stable | Reversal | Stale | Questions |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for s in sorted(answered, key=lambda s: -(s.get("ripple_score") or 0)):
            fam = s.get("family_scores", {})
            ci = s.get("ripple_score_ci95")
            ci_txt = f" ({_pct(ci[0])}–{_pct(ci[1])})" if ci else ""
            hop = _ripple_by_hop(s)
            who = s.get("reader") if s.get("answer_mode") == "reader" else "system itself"
            lines.append(
                f"| {label(s)} | {kind(s)} | {s['split']} | {who} | **{_pct(s.get('ripple_score'))}**{ci_txt} | "
                f"{_pct(fam.get('direct'))} | {_pct(hop.get(1))} | {_pct(hop.get(2))} | "
                f"{_pct(fam.get('invalidated'))} | {_pct(fam.get('stable'))} | {_pct(fam.get('reversal'))} | "
                f"{_pct(s['overall'].get('stale_rate'))} | {s['n_probes']} |"
            )
        lines += ["", "Family scores are guess-corrected and clamped to 0–100.", ""]
    if floors:
        lines += [
            "## Reference floors",
            "",
            "What fixed answering rules score on the full dataset, using the question labels instead of "
            "memory. Every real system should beat these.",
            "",
            "| Rule | RippleScore |",
            "|---|---|",
        ]
        lines += [f"| {name} | {_pct(v)} |" for name, v in floors.items()]
        lines.append("")
    if context_only:
        lines += [
            "## Retrieval only (no reader)",
            "",
            "Evidence recall: retrieved memory contains the current fact a question depends on. "
            "Stale contamination: retrieved memory contains an out-of-date fact (lower is better).",
            "",
            "| System | Type | Split | Evidence recall | Stale contamination | Questions |",
            "|---|---|---|---|---|---|",
        ]
        for s in sorted(context_only, key=lambda s: -(s["overall"].get("evidence_recall") or 0)):
            o = s["overall"]
            lines.append(
                f"| {label(s)} | {kind(s)} | {s['split']} | {_pct(o.get('evidence_recall'))} | "
                f"{_pct(o.get('stale_contamination'))} | {s['n_probes']} |"
            )
        lines.append("")
    if not summaries:
        lines.append("No runs yet.")
    return "\n".join(lines) + "\n"


def _ripple_by_hop(s: dict) -> dict[int, float | None]:
    # by_hop mixes kinds; ripple-only hop accuracies are stored by the runner
    # under "ripple_by_hop" when available, else fall back to by_hop.
    rb = s.get("ripple_by_hop")
    if rb:
        return {int(k): (None if v is None else min(1.0, max(0.0, v))) for k, v in rb.items()}
    return {int(k): v.get("accuracy") for k, v in s.get("by_hop", {}).items() if k != "0"}
