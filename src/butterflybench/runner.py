"""Run one memory system over a set of scenarios and write results.

Output layout (one directory per run):

    results/<run_id>/run.json        configuration and provenance
    results/<run_id>/environment.json  every installed package
    results/<run_id>/records.jsonl   one line per probe
    results/<run_id>/summary.json    metrics from butterflybench.scoring

Runs resume: scenarios already in records.jsonl are skipped, so a run that
was cut off (no credits left, a closed laptop) can be started again with the
same --run-id. progress.json holds what the finished part cost.

A record keeps everything the reader saw, so ``reanswer`` can put the same
retrieved memory in front of another reader without running the memory system
again, and ``publish`` saves the answers a leaderboard entry was scored from.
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

from butterflybench import __version__, provenance
from butterflybench.adapters import MemoryAdapter, OutOfCredits
from butterflybench.readers import Reader
from butterflybench.relay import Relay
from butterflybench.schema import Probe, Scenario
from butterflybench.scoring import context_flags, score_answer, summarize

ANSWER_MODES = ("reader", "native", "context")
CHARS_PER_TOKEN = 4
RECORDS = "records.jsonl"
ANSWERS = "answers.jsonl"  # records without the retrieved text, as published
ENVIRONMENT = "environment.json"
PROGRESS = "progress.json"
# The most memory (tokens) a system may put in front of the reader. Adapters cap
# what they return at the same size (MAX_CONTEXT_CHARS = 4,000 characters).
MEMORY_BUDGET = 1000
# Splits where the budget is enforced: their conversations are longer than it.
DEFAULT_CONTEXT_BUDGETS = {"long": MEMORY_BUDGET, "tiebreak": MEMORY_BUDGET}
SCENARIO_TRIES = 2  # a scenario that fails (rate limit, crash) is tried again at the end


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
    dataset_sha256: str | None = None  # fingerprint of the whole split, before sharding
    max_cost_usd: float | None = None  # stop once this much was spent
    max_minutes: float | None = None  # start no scenario after this long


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
        "butterfly_score": None,
        "family_scores": {},
        "overall": {},
        "n_probes": sum(len(s.probes) for s in scenarios),
        "n_scenarios": len(scenarios),
        "dataset_version": dataset_version(scenarios),
        "context_budget": budget,
        "cannot_run": True,
        "can_run": False,
        "n_over_budget": over,
        "status": _cannot_run_status(over, len(scenarios), budget),
        "errors": 0,
        "adapter_options": config.adapter_options,
    }
    return tag_summary(summary)


def dataset_version(scenarios: list[Scenario]) -> str | None:
    return scenarios[0].schema_version if scenarios else None


def tag_summary(summary: dict) -> dict:
    """Add the fields the leaderboard and site group by: category (method or
    branded), deployment (method, self-hosted or hosted) and is_ceiling."""
    from butterflybench.leaderboard import category, display_name, is_ceiling, kind

    if "system" in summary:
        summary["name"] = display_name(summary["system"])
        summary["category"] = category(summary)
        summary["deployment"] = kind(summary)
        summary["ceiling"] = summary["is_ceiling"] = is_ceiling(summary)
    return summary


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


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


def load_records(path: Path) -> list[dict]:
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
    relay: Relay | None = None,
) -> dict:
    if config.answer_mode not in ANSWER_MODES:
        raise ValueError(f"answer_mode must be one of {ANSWER_MODES}")
    if config.answer_mode == "reader" and reader is None:
        raise ValueError("answer_mode 'reader' needs a reader; use answer_mode 'context' to skip answering")
    from butterflybench.leaderboard import HOSTED

    usage = getattr(adapter, "usage", None) or {}
    unseen = relay is None or config.system in HOSTED  # nothing here counts what it costs
    if config.max_cost_usd is not None and unseen and "prompt_tokens" in usage and "cost_usd" not in usage:
        raise ValueError(f"{config.system} doesn't report what its LLM calls cost, so a spending limit can't be kept; "
                         "set a credit limit on the API key instead")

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
    done = _done_scenarios(rec_path)
    todo = [s for s in scenarios if s.id not in done]
    if done:
        log(f"resuming: {len(done)} scenarios already done, {len(todo)} to go")

    adapter.setup()
    failed: list[Scenario] = []
    skipped, stopped, began = 0, None, time.monotonic()
    try:
        ran = provenance.describe_run(adapter, reader, config.dataset_sha256, relay)
        run_file, before = run_dir / "run.json", {}
        if done and run_file.exists():
            ran, before = _carry_on(run_dir, config, ran)
        run_file.write_text(json.dumps({
            **config.__dict__,
            "butterflybench_version": __version__,
            "python": platform.python_version(),
            "started_at": _now(),
            "n_scenarios": len(scenarios),
            "dataset_version": dataset_version(scenarios),
            "provenance": ran,
        }, indent=2))
        (run_dir / ENVIRONMENT).write_text(json.dumps(provenance.environment(), indent=1) + "\n")
        for attempt in range(1, SCENARIO_TRIES + 1):
            batch, failed = (todo if attempt == 1 else failed), []
            if attempt > 1 and batch:
                log(f"trying {len(batch)} failed scenario(s) again")
            for i, scn in enumerate(batch, 1):
                stopped = stopped or _why_stop(config, adapter, reader, relay, began)
                if stopped:
                    skipped = len(batch) - i + 1 + len(failed)
                    failed = []
                    log(f"stopping: {stopped}; {skipped} scenario(s) not run")
                    break
                t0 = time.monotonic()
                refused, lost = (relay.refused, relay.lost) if relay else (0, 0)
                try:
                    recs = _run_scenario(adapter, scn, config, reader)
                    # A product can carry on when a call fails, with a gap in its memory.
                    if relay and relay.refused > refused:
                        raise CallsMissing(relay.stopped)
                    if relay and relay.lost > lost:
                        raise CallsMissing(f"{relay.lost - lost} LLM call(s) never came through")
                except Exception as exc:  # keep going; record the failure
                    failed.append(scn)
                    if isinstance(exc, OutOfCredits):
                        stopped = str(exc)
                    if stopped or (relay and relay.refused > refused):
                        log(f"[{i}/{len(batch)}] {scn.id}: dropped partway")
                    else:
                        log(f"[{i}/{len(batch)}] {scn.id}: ERROR {type(exc).__name__}: {exc}")
                        _log_error(run_dir, scn, adapter)
                    try:
                        adapter.end_scenario()
                    except Exception:
                        pass
                    continue
                with open(rec_path, "a", encoding="utf-8") as fh:
                    for r in recs:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                (run_dir / PROGRESS).write_text(json.dumps(_plus(before, _counts(adapter, reader, relay)), indent=1) + "\n")
                correct = sum(r.get("outcome") == "correct" for r in recs)
                tail = f"{correct}/{len(recs)} correct" if config.answer_mode != "context" else f"{len(recs)} probes"
                log(f"[{i}/{len(batch)}] {scn.id}: {tail} ({time.monotonic() - t0:.1f}s)")
        total = _plus(before, _counts(adapter, reader, relay))
        (run_dir / PROGRESS).write_text(json.dumps(total, indent=1) + "\n")
        ran["llm_served"] = total.pop("llm_served")
    finally:
        adapter.teardown()

    records = load_records(rec_path)
    summary = summarize(records, answered=config.answer_mode != "context")
    summary.update(
        {
            "system": config.system,
            "split": config.split,
            "answer_mode": config.answer_mode,
            "reader": config.reader if config.answer_mode == "reader" else None,
            "run_id": config.run_id,
            "errors": len(failed) + skipped,
            "stopped": (stopped or (relay.stopped if relay else None)) if skipped or failed else None,
            "dataset_version": dataset_version(scenarios),
            "butterflybench_version": __version__,
            "finished_at": _now(),
            "reader_model_version": getattr(reader, "model_version", None),
            **{k: v or None for k, v in total.items()},
            "adapter_options": config.adapter_options,
            "context_budget": config.context_budget,
            "provenance": ran,
        }
    )
    tag_summary(summary)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


class CallsMissing(RuntimeError):
    """The product's LLM calls didn't all come through, so its memory can have gaps."""


def spent(adapter: MemoryAdapter, reader: Reader | None, relay: Relay | None = None) -> float:
    """Dollars this process has spent on LLM calls, as far as the APIs report it."""
    if relay is not None and relay.spent():
        return relay.spent()
    return sum((getattr(x, "usage", None) or {}).get("cost_usd") or 0.0 for x in (adapter, reader))


def _why_stop(config: RunConfig, adapter: MemoryAdapter, reader: Reader | None, relay: Relay | None,
              began: float) -> str | None:
    """Why no further scenario should start, if there is a reason."""
    if relay is not None and relay.stopped:
        return relay.stopped
    if config.max_cost_usd is not None and spent(adapter, reader, relay) >= config.max_cost_usd:
        return f"${spent(adapter, reader, relay):.2f} spent, the limit is ${config.max_cost_usd:.2f}"
    if config.max_minutes is not None and time.monotonic() - began >= config.max_minutes * 60:
        return f"{config.max_minutes:g} minutes are up"
    return None


def _counts(adapter: MemoryAdapter, reader: Reader | None, relay: Relay | None) -> dict:
    """What this process used so far. The relay sees every call, so its count
    goes before the product's own."""
    usage, served = getattr(adapter, "usage", None) or {}, getattr(adapter, "llm_served", None) or {}
    if relay is not None and relay.usage["memory"]["calls"]:
        usage, served = {**usage, **relay.usage["memory"]}, relay.served["memory"]
    return {"adapter_usage": dict(usage), "llm_served": dict(served), "reader_usage": dict(getattr(reader, "usage", None) or {}),
            "reader_providers": dict(getattr(reader, "providers", None) or {})}


def _plus(a: dict, b: dict) -> dict:
    """Two ``_counts``, added up."""
    return {k: {n: round((a.get(k) or {}).get(n, 0) + (b.get(k) or {}).get(n, 0), 6)
                for n in {**(a.get(k) or {}), **(b.get(k) or {})}} for k in {**a, **b}}


def _carry_on(run_dir: Path, config: RunConfig, ran: dict) -> tuple[dict, dict]:
    """Provenance and counts of a run that is started again. Raises when it
    isn't the same run any more: other settings, products, models or code."""
    old = json.loads((run_dir / "run.json").read_text())
    for k in ("system", "split", "answer_mode", "reader", "adapter_options", "context_budget"):
        if old.get(k) != getattr(config, k):
            raise provenance.Changed(f"{k} was {old.get(k)!r} and is now {getattr(config, k)!r}")
    counts = run_dir / PROGRESS
    return provenance.merge([old.get("provenance"), ran]), json.loads(counts.read_text()) if counts.exists() else {}


def _log_error(run_dir: Path, scn: Scenario, adapter: MemoryAdapter) -> None:
    """Append the current exception and the adapter's diagnostics to errors.log."""
    with open(run_dir / "errors.log", "a", encoding="utf-8") as fh:
        fh.write(f"== {scn.id}\n{traceback.format_exc()}\n")
        try:
            diag = adapter.diagnostics()
        except Exception:  # noqa: BLE001 - diagnostics must never mask the error
            diag = ""
        if diag:
            fh.write(f"-- diagnostics\n{diag}\n")


def _run_scenario(adapter: MemoryAdapter, scn: Scenario, config: RunConfig, reader: Reader | None) -> list[dict]:
    t0 = time.monotonic()
    adapter.start_scenario(scn)
    for session in scn.sessions:
        adapter.ingest_session(session)
    adapter.finish_ingest()
    ingest_s = time.monotonic() - t0
    history_chars = sum(len(s.transcript()) for s in scn.sessions)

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
            "persona": scn.persona,
            "ask_date": scn.ask_date,
            "context": context,
            "context_chars": full_chars,
            "budget_chars": config.context_budget * CHARS_PER_TOKEN if config.context_budget else None,
            "history_chars": history_chars,
            "truncated": truncated,
            "has_stale_evidence": bool(probe.stale_evidence),
            **context_flags(probe, context),
            "retrieve_s": round(retrieve_s, 3),
            "ingest_s": round(ingest_s, 3),
        }
        if config.answer_mode != "context":
            rec["answer"] = answer
            rec["outcome"] = score_answer(probe, answer)
            if config.answer_mode == "reader":
                rec["finish_reason"] = getattr(reader, "finish_reason", None)
        recs.append(rec)
    adapter.end_scenario()
    return recs


def _probe(r: dict) -> Probe:
    """The scoring-relevant part of the question a record answers."""
    return Probe(
        id=r["probe_id"], question=r["question"], kind=r["kind"], hop=r["hop"],
        answers=r["answers"], stale=r["stale"], expects_unknown=r["expects_unknown"],
        options=["?"] * r.get("n_options", 0),
    )


def _write_records(path: Path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def rescore(run_dir: str | Path) -> dict:
    """Re-score saved answers (e.g. after a scoring fix) without re-running."""
    run_dir = Path(run_dir)
    name = RECORDS if (run_dir / RECORDS).exists() else ANSWERS
    records = load_records(run_dir / name)
    answered = any("answer" in r for r in records)
    if answered:
        for r in records:
            r["outcome"] = score_answer(_probe(r), r.get("answer"))
    _write_records(run_dir / name, records)
    old = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
    summary = tag_summary({**old, **summarize(records, answered=answered)})
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def reanswer(run_dir: str | Path, reader: Reader, out_dir: str | Path, blanks_only: bool = False,
             log: Callable[[str], None] = print) -> dict:
    """Answer a saved run's questions again from the memory it retrieved.

    Use another reader to check that a ranking doesn't depend on the model that
    reads the memory, or ``blanks_only`` to fill in answers that never arrived."""
    run_dir, out = Path(run_dir), Path(out_dir)
    records = load_records(run_dir / RECORDS)
    if not records or any("persona" not in r or "context" not in r for r in records):
        raise ValueError(f"{run_dir} doesn't hold the full retrieved memory for every question; run it again")
    old = json.loads((run_dir / "summary.json").read_text())
    if blanks_only and old.get("reader") != reader.name:
        raise ValueError(f"blanks must be filled by the run's own reader ({old.get('reader')}), not {reader.name}")
    todo = [r for r in records if not blanks_only or r.get("outcome") == "blank"]
    for i, r in enumerate(todo, 1):
        r["answer"] = reader.answer(r["question"], r["context"], r["persona"], r["ask_date"])
        r["finish_reason"] = getattr(reader, "finish_reason", None)
        r["outcome"] = score_answer(_probe(r), r["answer"])
        if i % 50 == 0:
            log(f"{i}/{len(todo)} answered")
    out.mkdir(parents=True, exist_ok=True)
    _write_records(out / RECORDS, records)
    ran = {**(old.get("provenance") or {}), "reader": provenance.describe_reader(reader)}
    summary = {**old, **summarize(records), "run_id": out.name, "answer_mode": "reader", "reader": reader.name,
               "provenance": ran,
               "reader_model_version": getattr(reader, "model_version", None), "reanswered_from": run_dir.name,
               "reader_usage": getattr(reader, "usage", None), "reader_providers": getattr(reader, "providers", None),
               "finished_at": _now()}
    tag_summary(summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    _copy_environment(run_dir, out)
    return summary


def _copy_environment(source: Path, dest: Path) -> None:
    if (source / ENVIRONMENT).exists():
        (dest / ENVIRONMENT).write_text((source / ENVIRONMENT).read_text())


def publish(run_dir: str | Path, runs_dir: str | Path) -> Path:
    """Copy a finished run into the leaderboard folder: its summary, the packages
    it ran with, and every answer without the retrieved text (which can be large)."""
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    dest = Path(runs_dir) / summary["run_id"]
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    _copy_environment(run_dir, dest)
    records = load_records(run_dir / RECORDS)
    if summary.get("answer_mode") != "context" and records:
        _write_records(dest / ANSWERS, [{k: v for k, v in r.items() if k != "context"} for r in records])
    return dest


def merge_runs(run_dirs: list[str | Path], out_dir: str | Path) -> dict:
    """Combine the records of several shard runs into one run and score it."""
    missing = [str(d) for d in run_dirs if not (Path(d) / "summary.json").exists()]
    if missing:
        raise ValueError(f"unfinished run(s), no summary.json: {', '.join(missing)}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    seen: set[tuple[str, str]] = set()
    meta: dict = {}
    usage_r: dict = {}
    usage_a: dict = {}
    hosts: dict = {}
    errors = 0
    stopped: list[str] = []
    finished: list[str] = []
    ran: list[dict] = []
    for d in run_dirs:
        d = Path(d)
        for r in load_records(d / "records.jsonl"):
            key = (r["scenario_id"], r["probe_id"])
            if key not in seen:
                seen.add(key)
                records.append(r)
        if (d / "summary.json").exists():
            s = json.loads((d / "summary.json").read_text())
            meta = meta or s
            errors += s.get("errors") or 0
            stopped += [s["stopped"]] if s.get("stopped") else []
            ran += [s["provenance"]] if s.get("provenance") else []
            finished += [s["finished_at"]] if s.get("finished_at") else []
            for src, acc in ((s.get("reader_usage"), usage_r), (s.get("adapter_usage"), usage_a),
                             (s.get("reader_providers"), hosts)):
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
    _copy_environment(Path(run_dirs[0]), out)
    answered = any("answer" in r for r in records)
    summary = summarize(records, answered=answered)
    if ran:
        summary["provenance"] = provenance.merge(ran)
    for k in ("system", "split", "answer_mode", "reader", "reader_model_version", "adapter_options",
              "context_budget", "dataset_version", "butterflybench_version"):
        if k in meta:
            summary[k] = meta[k]
    if finished:
        summary["finished_at"] = max(finished)
    tag_summary(summary)
    summary.update({"run_id": out.name, "errors": errors, "stopped": stopped[0] if stopped else None, "reader_usage": usage_r or None,
                    "reader_providers": hosts or None, "adapter_usage": usage_a or None,
                    "merged_from": [Path(d).name for d in run_dirs]})
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
