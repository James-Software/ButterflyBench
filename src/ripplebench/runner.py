"""Run one memory system over a set of scenarios and write results.

Output layout (one directory per run):

    results/<run_id>/run.json        configuration and versions
    results/<run_id>/records.jsonl   one line per probe
    results/<run_id>/summary.json    metrics from ripplebench.scoring

Runs resume: scenarios already in records.jsonl are skipped, so a run that
was cut off (rate limits, a closed laptop) can be started again with the
same --run-id.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ripplebench import __version__
from ripplebench.adapters import MemoryAdapter
from ripplebench.readers import Reader
from ripplebench.schema import Scenario
from ripplebench.scoring import context_flags, score_answer, summarize

ANSWER_MODES = ("reader", "native", "context")
CONTEXT_CHARS_SAVED = 2000
CHARS_PER_TOKEN = 4
# Default memory budget (tokens) for splits whose histories are longer than it.
DEFAULT_CONTEXT_BUDGETS = {"long": 1500}


@dataclass
class RunConfig:
    system: str
    split: str
    answer_mode: str = "reader"  # reader | native | context
    reader: str = "none"
    run_id: str = ""
    adapter_options: dict = field(default_factory=dict)
    limit: int | None = None
    notes: str = ""
    context_budget: int | None = None  # tokens of memory the reader may see


def history_tokens(scn: Scenario) -> int:
    """Rough token count of a scenario's whole conversation (chars / 4)."""
    return sum(len(s.transcript()) for s in scn.sessions) // CHARS_PER_TOKEN


def fit_to_budget(context: str, budget_tokens: int) -> tuple[str, bool]:
    """Cut ``context`` to the budget at a line boundary, keeping its order
    (adapters return the most relevant memory first)."""
    limit = budget_tokens * CHARS_PER_TOKEN
    if len(context) <= limit:
        return context, False
    kept, used = [], 0
    for line in context.split("\n"):
        if used + len(line) + 1 > limit:
            break
        kept.append(line)
        used += len(line) + 1
    return "\n".join(kept), True


def _cannot_run_status(over: int, total: int, budget) -> str:
    return (f"can't run: {over} of {total} conversations are longer than the "
            f"{budget or 0:,}-token memory budget, and this method needs the whole conversation")


def cannot_run_summary(config: RunConfig, scenarios: list[Scenario], over: int) -> dict:
    budget = config.context_budget
    summary = {
        "system": config.system,
        "split": config.split,
        "answer_mode": config.answer_mode,
        "reader": config.reader if config.answer_mode == "reader" else None,
        "run_id": config.run_id,
        "ripple_score": None,
        "family_scores": {},
        "overall": {},
        "n_probes": sum(len(s.probes) for s in scenarios),
        "n_scenarios": len(scenarios),
        "context_budget": budget,
        "cannot_run": True,
        "can_run": False,
        "n_over_budget": over,
        "status": _cannot_run_status(over, len(scenarios), budget),
        "errors": 0,
        "adapter_options": config.adapter_options,
    }
    return tag_summary(summary)


def tag_summary(summary: dict) -> dict:
    """Add the fields the leaderboard and site group by: category (method or
    branded), deployment (method, self-hosted or hosted) and is_ceiling."""
    from ripplebench.leaderboard import category, display_name, is_ceiling, kind

    if "system" in summary:
        summary["name"] = display_name(summary["system"])
        summary["category"] = category(summary)
        summary["deployment"] = kind(summary)
        summary["ceiling"] = summary["is_ceiling"] = is_ceiling(summary)
    return summary


def default_run_id(system: str, split: str) -> str:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{system}-{split}-{stamp}"


def _done_scenarios(path: Path) -> set[str]:
    done: set[str] = set()
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    done.add(json.loads(line)["scenario_id"])
    return done


def _load_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run_benchmark(
    adapter: MemoryAdapter,
    scenarios: list[Scenario],
    config: RunConfig,
    reader: Reader | None = None,
    out_dir: str | Path = "results",
    log: Callable[[str], None] = print,
) -> dict:
    if config.answer_mode not in ANSWER_MODES:
        raise ValueError(f"answer_mode must be one of {ANSWER_MODES}")
    if config.answer_mode == "reader" and reader is None:
        raise ValueError("answer_mode 'reader' needs a reader; use answer_mode 'context' to skip answering")

    run_dir = Path(out_dir) / config.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if config.context_budget and getattr(adapter, "needs_full_history", False):
        over = sum(history_tokens(s) > config.context_budget for s in scenarios)
        if over:
            summary = cannot_run_summary(config, scenarios, over)
            log(summary["status"])
            (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
            return summary
    rec_path = run_dir / "records.jsonl"
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                **config.__dict__,
                "ripplebench_version": __version__,
                "python": platform.python_version(),
                "started_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "n_scenarios": len(scenarios),
            },
            indent=2,
        )
    )

    done = _done_scenarios(rec_path)
    todo = [s for s in scenarios if s.id not in done]
    if done:
        log(f"resuming: {len(done)} scenarios already done, {len(todo)} to go")

    adapter.setup()
    errors = 0
    try:
        for i, scn in enumerate(todo, 1):
            t0 = time.monotonic()
            try:
                recs = _run_scenario(adapter, scn, config, reader)
            except Exception as exc:  # keep going; record the failure
                errors += 1
                log(f"[{i}/{len(todo)}] {scn.id}: ERROR {type(exc).__name__}: {exc}")
                with open(run_dir / "errors.log", "a", encoding="utf-8") as fh:
                    fh.write(f"== {scn.id}\n{traceback.format_exc()}\n")
                    try:
                        diag = adapter.diagnostics()
                    except Exception:  # noqa: BLE001 - diagnostics must never mask the error
                        diag = ""
                    if diag:
                        fh.write(f"-- diagnostics\n{diag}\n")
                try:
                    adapter.end_scenario()
                except Exception:
                    pass
                continue
            with open(rec_path, "a", encoding="utf-8") as fh:
                for r in recs:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            correct = sum(r.get("outcome") == "correct" for r in recs)
            tail = f"{correct}/{len(recs)} correct" if config.answer_mode != "context" else f"{len(recs)} probes"
            log(f"[{i}/{len(todo)}] {scn.id}: {tail} ({time.monotonic() - t0:.1f}s)")
    finally:
        adapter.teardown()

    records = _load_records(rec_path)
    summary = summarize(records, answered=config.answer_mode != "context")
    summary.update(
        {
            "system": config.system,
            "split": config.split,
            "answer_mode": config.answer_mode,
            "reader": config.reader if config.answer_mode == "reader" else None,
            "run_id": config.run_id,
            "errors": errors,
            "reader_model_version": getattr(reader, "model_version", None),
            "reader_usage": getattr(reader, "usage", None),
            "adapter_usage": getattr(adapter, "usage", None),
            "adapter_options": config.adapter_options,
            "context_budget": config.context_budget,
        }
    )
    tag_summary(summary)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _run_scenario(adapter: MemoryAdapter, scn: Scenario, config: RunConfig, reader: Reader | None) -> list[dict]:
    t0 = time.monotonic()
    adapter.start_scenario(scn)
    for session in scn.sessions:
        adapter.ingest_session(session)
    adapter.finish_ingest()
    ingest_s = time.monotonic() - t0

    recs = []
    for probe in scn.probes:
        t1 = time.monotonic()
        res = adapter.retrieve(probe.question)
        retrieve_s = time.monotonic() - t1
        full_chars = len(res.context)
        context, truncated = res.context, False
        if config.context_budget:
            context, truncated = fit_to_budget(res.context, config.context_budget)

        answer = None
        if config.answer_mode == "reader":
            answer = reader.answer(probe.question, context, scn.persona, scn.ask_date)
        elif config.answer_mode == "native":
            answer = res.native_answer

        rec = {
            "scenario_id": scn.id,
            "probe_id": probe.id,
            "domain": scn.domain,
            "update_style": scn.update_style,
            "source": scn.source,
            "kind": probe.kind,
            "hop": probe.hop,
            "question": probe.question,
            "answers": probe.answers,
            "stale": probe.stale,
            "expects_unknown": probe.expects_unknown,
            "n_options": len(probe.options),
            "context": context[:CONTEXT_CHARS_SAVED],
            "context_chars": full_chars,
            "truncated": truncated,
            "has_stale_evidence": bool(probe.stale_evidence),
            **context_flags(probe, context),
            "retrieve_s": round(retrieve_s, 3),
            "ingest_s": round(ingest_s, 3),
        }
        if config.answer_mode != "context":
            rec["answer"] = answer
            rec["outcome"] = score_answer(probe, answer)
        recs.append(rec)
    adapter.end_scenario()
    return recs


def rescore(run_dir: str | Path) -> dict:
    """Re-score saved answers (e.g. after a scoring fix) without re-running."""
    from ripplebench.schema import Probe

    run_dir = Path(run_dir)
    records = _load_records(run_dir / "records.jsonl")
    answered = any("answer" in r for r in records)
    for r in records:
        probe = Probe(
            id=r["probe_id"], question=r["question"], kind=r["kind"], hop=r["hop"],
            answers=r["answers"], stale=r["stale"], expects_unknown=r["expects_unknown"],
            options=["?"] * r.get("n_options", 0),
        )
        if answered:
            r["outcome"] = score_answer(probe, r.get("answer"))
    with open(run_dir / "records.jsonl", "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    old = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
    summary = summarize(records, answered=answered)
    for k in ("system", "split", "answer_mode", "reader", "run_id", "errors"):
        if k in old:
            summary[k] = old[k]
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def merge_runs(run_dirs: list[str | Path], out_dir: str | Path) -> dict:
    """Combine the records of several shard runs into one run and score it."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    seen: set[tuple[str, str]] = set()
    meta: dict = {}
    usage_r: dict = {}
    usage_a: dict = {}
    errors = 0
    for d in run_dirs:
        d = Path(d)
        for r in _load_records(d / "records.jsonl"):
            key = (r["scenario_id"], r["probe_id"])
            if key not in seen:
                seen.add(key)
                records.append(r)
        if (d / "summary.json").exists():
            s = json.loads((d / "summary.json").read_text())
            meta = meta or s
            errors += s.get("errors") or 0
            for src, acc in ((s.get("reader_usage"), usage_r), (s.get("adapter_usage"), usage_a)):
                for k, v in (src or {}).items():
                    acc[k] = round(acc.get(k, 0) + v, 6)
    with open(out / "records.jsonl", "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    if meta.get("cannot_run"):
        parts = [json.loads((Path(d) / "summary.json").read_text()) for d in run_dirs
                 if (Path(d) / "summary.json").exists()]
        summary = dict(meta)
        n_scn = sum(p.get("n_scenarios") or 0 for p in parts)
        over = sum(p.get("n_over_budget") or 0 for p in parts)
        summary.update({"run_id": out.name, "merged_from": [Path(d).name for d in run_dirs],
                        "n_probes": sum(p.get("n_probes") or 0 for p in parts),
                        "n_scenarios": n_scn, "n_over_budget": over,
                        "status": _cannot_run_status(over, n_scn, meta.get("context_budget"))})
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary
    answered = any("answer" in r for r in records)
    summary = summarize(records, answered=answered)
    for k in ("system", "split", "answer_mode", "reader", "reader_model_version", "adapter_options", "context_budget"):
        if k in meta:
            summary[k] = meta[k]
    tag_summary(summary)
    summary.update({"run_id": out.name, "errors": errors, "reader_usage": usage_r or None,
                    "adapter_usage": usage_a or None, "merged_from": [Path(d).name for d in run_dirs]})
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
