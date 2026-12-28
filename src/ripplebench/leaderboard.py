"""Build LEADERBOARD.md from saved run summaries."""

from __future__ import annotations

import json
from pathlib import Path


def _pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}"


DISPLAY_NAMES = {
    "null": "No memory", "full-context": "Full conversation", "recency": "Recent turns",
    "bm25": "Keyword search (BM25)", "cognee": "Cognee", "mem0": "Mem0", "mem0-oss": "Mem0",
    "zep": "Zep", "graphiti": "Graphiti", "letta": "Letta", "letta-selfhosted": "Letta",
    "langmem": "LangMem", "a-mem": "A-MEM", "memoryos": "MemoryOS",
}
# Options that don't change which system variant ran (the model shows in its own column).
_HIDDEN_OPTIONS = {"llm", "run_id", "start_server"}


def display_name(system: str) -> str:
    return DISPLAY_NAMES.get(system, system)


def label(s: dict) -> str:
    """Display name plus any variant-defining adapter options."""
    opts = {k: v for k, v in (s.get("adapter_options") or {}).items() if k not in _HIDDEN_OPTIONS}
    name = display_name(s["system"])
    if not opts:
        return name
    return f"{name} ({', '.join(f'{k}={v}' for k, v in sorted(opts.items()))})"


BASELINES = {"null", "recency", "bm25", "full-context"}
CEILINGS = {"full-context"}
HOSTED = {"mem0", "zep", "letta"}


def category(s: dict) -> str:
    """"method" for generic approaches (no memory, recency, keyword search, full
    conversation); "branded" for named memory products."""
    return "method" if s["system"] in BASELINES else "branded"


def is_ceiling(s: dict) -> bool:
    """Full conversation is the reference ceiling, not a ranked entry."""
    return s["system"] in CEILINGS


def kind(s: dict) -> str:
    """method, self-hosted (open source, run on the benchmark machine) or hosted (vendor API)."""
    system = s["system"]
    if system in BASELINES:
        return "method"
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


_HEAD = (
    "| System | Type | Split | Answered by | RippleScore (95% CI) | Direct | Ripple hop 1 | Ripple hop 2 | "
    "Invalidated | Stable | Reversal | Stale | Questions |"
)
_RULE = "|---|---|---|---|---|---|---|---|---|---|---|---|---|"


def _row(s: dict) -> str:
    fam = s.get("family_scores", {})
    ci = s.get("ripple_score_ci95")
    ci_txt = f" ({_pct(ci[0])}–{_pct(ci[1])})" if ci else ""
    hop = _ripple_by_hop(s)
    who = s.get("reader") if s.get("answer_mode") == "reader" else "system itself"
    score = "can't run" if s.get("cannot_run") else f"**{_pct(s.get('ripple_score'))}**{ci_txt}"
    return (
        f"| {label(s)} | {kind(s)} | {s['split']} | {who} | {score} | "
        f"{_pct(fam.get('direct'))} | {_pct(hop.get(1))} | {_pct(hop.get(2))} | "
        f"{_pct(fam.get('invalidated'))} | {_pct(fam.get('stable'))} | {_pct(fam.get('reversal'))} | "
        f"{_pct(s['overall'].get('stale_rate'))} | {s['n_probes']} |"
    )


def _ranked(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda s: (s["split"], -(s.get("ripple_score") or 0)))


def render(summaries: list[dict], floors: dict[str, float | None] | None = None) -> str:
    answered = [s for s in summaries if s.get("answer_mode") in ("reader", "native")]
    context_only = [s for s in summaries if s.get("answer_mode") == "context"]
    lines = ["# RippleBench leaderboard", "", INTRO, ""]
    ceilings = [s for s in answered if is_ceiling(s)]
    branded = [s for s in answered if category(s) == "branded"]
    methods = [s for s in answered if category(s) == "method" and not is_ceiling(s)]
    if ceilings:
        lines += [
            "**Ceiling.** Full conversation gives the reader every message, so it shows how close a memory "
            "system gets to remembering everything. It is a reference line, not a ranked entry.",
            "",
            _HEAD,
            _RULE,
        ]
        lines += [_row(s) for s in _ranked(ceilings)]
        lines.append("")
    if branded:
        lines += ["## Memory systems", "", _HEAD, _RULE]
        lines += [_row(s) for s in _ranked(branded)]
        lines.append("")
    if methods:
        lines += ["## Plain methods", "", _HEAD, _RULE]
        lines += [_row(s) for s in _ranked(methods)]
        lines.append("")
    if answered:
        lines += ["Family scores are guess-corrected and clamped to 0–100.", ""]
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
        for s in sorted(context_only, key=lambda s: (s["split"], -(s["overall"].get("evidence_recall") or 0))):
            o = s["overall"]
            if s.get("cannot_run"):
                lines.append(f"| {label(s)} | {kind(s)} | {s['split']} | can't run | can't run | {s['n_probes']} |")
                continue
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
