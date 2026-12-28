"""Build LEADERBOARD.md from saved run summaries."""

from __future__ import annotations

import json
from pathlib import Path


def _pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}"


def collect(results_dir: str | Path) -> list[dict]:
    out = []
    for f in sorted(Path(results_dir).glob("*/summary.json")):
        s = json.loads(f.read_text())
        s.setdefault("run_id", f.parent.name)
        out.append(s)
    return out


def render(summaries: list[dict]) -> str:
    answered = [s for s in summaries if s.get("answer_mode") in ("reader", "native")]
    context_only = [s for s in summaries if s.get("answer_mode") == "context"]
    lines = ["# RippleBench leaderboard", ""]
    lines += [
        "RippleScore is the mean of three accuracies: the changed fact itself (direct), "
        "facts that should change because of it (ripple, pooling derived and invalidated "
        "facts), and facts that should not change (stable). Stale is the share of answers "
        "that repeat an out-of-date value. Higher is better except for Stale.",
        "",
    ]
    if answered:
        lines += [
            "| System | Split | Answered by | RippleScore (95% CI) | Direct | Ripple hop 1 | Ripple hop 2 | Invalidated | Stable | Stale | Probes |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for s in sorted(answered, key=lambda s: -(s.get("ripple_score") or 0)):
            kind = s.get("by_kind", {})
            ci = s.get("ripple_score_ci95")
            ci_txt = f" ({_pct(ci[0])}–{_pct(ci[1])})" if ci else ""
            ripple_by_hop = _ripple_by_hop(s)
            who = s.get("reader") if s.get("answer_mode") == "reader" else "system itself"
            lines.append(
                f"| {s['system']} | {s['split']} | {who} | **{_pct(s.get('ripple_score'))}**{ci_txt} | "
                f"{_pct(kind.get('direct', {}).get('accuracy'))} | {_pct(ripple_by_hop.get(1))} | "
                f"{_pct(ripple_by_hop.get(2))} | {_pct(kind.get('invalidated', {}).get('accuracy'))} | "
                f"{_pct(kind.get('stable', {}).get('accuracy'))} | {_pct(s['overall'].get('stale_rate'))} | "
                f"{s['n_probes']} |"
            )
        lines.append("")
    if context_only:
        lines += [
            "## Retrieval only (no reader)",
            "",
            "Evidence recall: retrieved memory contains the current fact a question depends on. "
            "Stale contamination: retrieved memory contains an out-of-date fact (lower is better).",
            "",
            "| System | Split | Evidence recall | Stale contamination | Probes |",
            "|---|---|---|---|---|",
        ]
        for s in sorted(context_only, key=lambda s: -(s["overall"].get("evidence_recall") or 0)):
            o = s["overall"]
            lines.append(
                f"| {s['system']} | {s['split']} | {_pct(o.get('evidence_recall'))} | "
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
        return {int(k): v for k, v in rb.items()}
    return {int(k): v.get("accuracy") for k, v in s.get("by_hop", {}).items() if k != "0"}
