"""What a product's own LLM calls used on the stories it finished.

A run that stops partway drops the story it was in, but its total still holds
the calls made for that story. ``measure`` leaves them out. It reads a run's
parts (its shards), in every workflow run the parts were carried on in, and
splits each part into stretches: what one process added to the part. A stretch
counts when the process ended by itself with every story finished at the first
try, so everything it used belongs to a finished story.
"""

from __future__ import annotations

import json
from pathlib import Path

from butterflybench.runner import PROGRESS, RECORDS, load_records
from butterflybench.schema import DEFAULT_DATA, load_split

COUNTS = ("calls", "prompt_tokens", "completion_tokens", "reasoning_tokens", "cost_usd")


def _stories(folder: Path) -> set[str]:
    return {r["scenario_id"] for r in load_records(folder / RECORDS)}


def _state(folder: Path) -> dict:
    """What one part had finished and used when a process ended."""
    counts, summary = folder / PROGRESS, folder / "summary.json"
    errors = folder / "errors.log"
    ended = json.loads(summary.read_text()) if summary.exists() else None
    return {
        "stories": _stories(folder),
        "used": (json.loads(counts.read_text()).get("adapter_usage") or {}) if counts.exists() else {},
        "complete": ended is not None and not ended.get("stopped") and not ended.get("errors"),
        "error_log": errors.stat().st_size if errors.exists() else 0,
    }


def _minus(a: dict, b: dict) -> dict:
    return {k: round(a[k] - (b.get(k) or 0), 6) for k in COUNTS if a.get(k) is not None}


def _plus(dicts: list[dict]) -> dict:
    return {k: round(sum(d[k] for d in dicts), 6) for k in COUNTS if dicts and all(k in d for d in dicts)}


def measure(run_dir: str | Path, folders: list[str | Path], data: str | Path = DEFAULT_DATA) -> dict | None:
    """Usage over the stories of ``run_dir`` whose cost is known exactly, with
    the number of stories and sessions it covers. None when there are none.

    ``folders`` hold the run's parts as ``gh run download`` saves them, one
    folder per workflow run, the first one first."""
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    last: dict[Path, dict] = {}
    counted: set[str] = set()
    stretches = []
    for folder in map(Path, folders):
        parts = sorted(f.parent for f in folder.rglob("run.json"))
        if not parts:
            raise ValueError(f"{folder} holds no parts of a run")
        for part in parts:
            now, before = _state(part), last.get(part.relative_to(folder))
            # A part that had finished nothing starts from zero when it is carried on.
            if before is None or not before["stories"]:
                before = {"stories": set(), "used": {}, "error_log": before["error_log"] if before else 0}
            new = now["stories"] - before["stories"]
            if new and now["complete"] and now["error_log"] <= before["error_log"]:
                stretches.append(_minus(now["used"], before["used"]))
                counted |= new
            last[part.relative_to(folder)] = now

    total = _plus([_minus(s["used"], {}) for s in last.values()])
    if set().union(*(s["stories"] for s in last.values())) != _stories(run_dir) or total != _minus(summary.get("adapter_usage") or {}, {}):
        raise ValueError(f"these are not the parts of {summary['run_id']}: their stories or usage don't add up to it")
    if not counted:
        return None
    sessions = {s.id: len(s.sessions) for s in load_split(data, summary["split"])}
    return {"n_scenarios": len(counted), "n_sessions": sum(sessions[i] for i in counted), **_plus(stretches)}
