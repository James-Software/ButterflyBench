"""Command line interface.

    butterflybench run --system bm25 --split mini --answer-mode context
    butterflybench run --system cognee --split mini --reader openai:gpt-6-luna
    butterflybench validate
    butterflybench compare results/<run_a> results/<run_b>
    butterflybench reanswer results/<run_id> --reader anthropic:claude-haiku-5-5 --out results/<new_id>
    butterflybench rescore results/<run_id>
    butterflybench publish results/<run_id>
    butterflybench leaderboard --out LEADERBOARD.md --json leaderboard/board.json
    butterflybench list
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from butterflybench import provenance
from butterflybench.adapters import ADAPTERS, AdapterUnavailable, get_adapter
from butterflybench.relay import MEMORY_MODEL, host_for
from butterflybench.schema import DEFAULT_DATA

STOPPED_EARLY = 3  # exit code of a run that saved its finished stories and can be carried on


def _parse_options(pairs: list[str]) -> dict:
    out: dict = {}
    for p in pairs or []:
        k, sep, v = p.partition("=")
        if not sep:
            raise SystemExit(f"--opt expects key=value, got {p!r}")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def cmd_run(args) -> int:
    from butterflybench.relay import Relay
    from butterflybench.schema import fingerprint, load_split

    scenarios = load_split(args.data, args.split)
    dataset_sha256 = fingerprint(scenarios)
    if args.domain:
        scenarios = [s for s in scenarios if s.domain in args.domain]
    if args.shard:
        i, _, n = args.shard.partition("/")
        i, n = int(i), int(n)
        if not 1 <= i <= n:
            raise SystemExit("--shard expects i/n with 1 <= i <= n, e.g. 2/8")
        scenarios = scenarios[i - 1 :: n]
    if args.limit:
        scenarios = scenarios[: args.limit]
    if not scenarios:
        print("no scenarios selected", file=sys.stderr)
        return 2

    if not os.environ.get("OPENROUTER_API_KEY"):
        return _run(args, scenarios, dataset_sha256, None)
    host = None if args.llm_host == "any" else args.llm_host or host_for(args.split)
    with Relay(host, args.max_cost) as relay:
        return _run(args, scenarios, dataset_sha256, relay)


def _run(args, scenarios, dataset_sha256, relay) -> int:
    from butterflybench.readers import get_reader
    from butterflybench.runner import DEFAULT_CONTEXT_BUDGETS, RunConfig, default_run_id, run_benchmark

    reader = None
    reader_name = "none"
    if args.answer_mode == "reader":
        try:
            reader = get_reader(args.reader)
        except (RuntimeError, ValueError) as exc:
            print(f"reader unavailable: {exc}\n(use --answer-mode context to score retrieval only)", file=sys.stderr)
            return 2
        reader_name = reader.name

    run_id = args.run_id or default_run_id(args.system, args.split)
    options = {"run_id": run_id.replace("-", "_"), **_parse_options(args.opt)}
    adapter = get_adapter(args.system, **options)
    config = RunConfig(
        system=args.system,
        split=args.split,
        answer_mode=args.answer_mode,
        reader=reader_name,
        run_id=run_id,
        adapter_options={k: v for k, v in options.items() if k != "run_id"},
        limit=args.limit,
        context_budget=(DEFAULT_CONTEXT_BUDGETS.get(args.split) if args.context_budget is None
                        else args.context_budget or None),
        dataset_sha256=dataset_sha256,
        max_cost_usd=args.max_cost,
        max_minutes=args.max_minutes,
    )
    print(f"ButterflyBench: {args.system} on {len(scenarios)} {args.split} scenarios ({args.answer_mode}); run {run_id}")
    try:
        summary = run_benchmark(adapter, scenarios, config, reader=reader, out_dir=args.out, relay=relay)
    except AdapterUnavailable as exc:
        print(f"adapter unavailable: {exc}", file=sys.stderr)
        return 2
    except provenance.Changed as exc:
        print(f"can't continue run {run_id}: {exc}; start a new one", file=sys.stderr)
        return 2
    _print_summary(summary)
    if summary.get("stopped"):
        print(f"\nStopped early: {summary['stopped']}. {summary['n_scenarios']} of {len(scenarios)} stories are saved; "
              f"run the same command with --run-id {run_id} to carry on.", file=sys.stderr)
        return STOPPED_EARLY
    return 0


def _print_summary(s: dict) -> None:
    def pct(x):
        return "–" if x is None else f"{100 * x:.1f}%"

    print()
    if s.get("butterfly_score") is not None:
        print(f"ButterflyScore: {pct(s['butterfly_score'])}  (95% CI {s.get('butterfly_score_ci95')})")
    elif "family_scores" in s and not s.get("cannot_run"):
        print("ButterflyScore: none (some question families have no answers in this run)")
    if s.get("cannot_run"):
        print(s["status"])
        return
    if s.get("family_scores"):
        for k, v in s["by_family"].items():
            print(f"  {k:12s} score {pct(v.get('score')):>7}  accuracy {pct(v.get('accuracy')):>7}  "
                  f"stale {pct(v.get('stale_rate')):>7}  n={v['n']}")
        print(f"  ripple score by hop: {s.get('ripple_by_hop')}")
    o = s["overall"]
    print(f"Retrieval: evidence recall {pct(o.get('evidence_recall'))}, stale contamination {pct(o.get('stale_contamination'))}")
    if s.get("blank_answers"):
        print(f"{s['blank_answers']} of {s['n_probes']} answers came back blank and score 0; "
              "ask them again with: butterflybench reanswer <run> --blanks-only --out <new run>")
    if s.get("errors"):
        print(f"{s['errors']} scenarios failed; see errors.log in the run folder")


def cmd_validate(args) -> int:
    from butterflybench.validate import main as validate_main

    return validate_main([str(args.path)])


def cmd_leaderboard(args) -> int:
    from butterflybench.leaderboard import board_json, build_board, collect, render

    board = build_board(collect(args.runs), args.data)
    if args.json:
        Path(args.json).write_text(board_json(board), encoding="utf-8")
        print(f"wrote {args.json}")
    if args.out:
        Path(args.out).write_text(render(board), encoding="utf-8")
        print(f"wrote {args.out}")
    if not (args.out or args.json):
        print(render(board))
    return 0


def cmd_compare(args) -> int:
    from butterflybench.leaderboard import collect, label
    from butterflybench.runner import ANSWERS, RECORDS, load_records
    from butterflybench.scoring import paired_difference

    recs, names = [], []
    for d in map(Path, (args.run_a, args.run_b)):
        recs.append(load_records(d / RECORDS) or load_records(d / ANSWERS))
        names.append(next((label(s) for s in collect(d.parent) if s["_dir"] == d), d.name))
    diff = paired_difference(*recs)
    if diff is None:
        print("can't compare: the runs share fewer than two scenarios, or a question family is missing", file=sys.stderr)
        return 2
    lo, hi = diff["ci95"]
    print(f"{names[0]} − {names[1]}: {100 * diff['difference']:+.1f} points (95% interval {100 * lo:+.1f} to {100 * hi:+.1f}, "
          f"{diff['n_scenarios']} shared scenarios)")
    print("The difference is clear." if diff["separable"] else "The data can't tell them apart.")
    return 0


def cmd_reanswer(args) -> int:
    from butterflybench.readers import get_reader
    from butterflybench.runner import reanswer

    try:
        reader = get_reader(args.reader)
        if reader is None:
            raise ValueError("reanswer needs a reader, not 'none'")
        _print_summary(reanswer(args.run_dir, reader, args.out, blanks_only=args.blanks_only))
    except (RuntimeError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


def cmd_publish(args) -> int:
    from butterflybench.ai_use import measure
    from butterflybench.runner import publish

    if args.parts and len(args.run_dirs) > 1:
        print("--parts belongs to one run", file=sys.stderr)
        return 2
    try:
        use = measure(args.run_dirs[0], args.parts) if args.parts else None
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    extra = {k: v for k, v in (("finished_use", use), ("machine", args.machine)) if v}
    for d in args.run_dirs:
        dest = publish(d, args.runs)
        if extra:
            summary = json.loads((dest / "summary.json").read_text())
            (dest / "summary.json").write_text(json.dumps({**summary, **extra}, indent=2) + "\n")
        print(f"published {dest}")
    return 0


def cmd_rescore(args) -> int:
    from butterflybench.runner import rescore

    _print_summary(rescore(args.run_dir))
    return 0


def cmd_merge(args) -> int:
    from butterflybench.runner import merge_runs

    try:
        _print_summary(merge_runs(args.run_dirs, args.out))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


def cmd_floors(args) -> int:
    from butterflybench.floors import floors
    from butterflybench.schema import load_split

    for name, v in floors(load_split(args.data, args.split)).items():
        print(f"{name:24s} ButterflyScore {v}")
    return 0


def cmd_list(args) -> int:
    from butterflybench.adapters import adapter_class

    for name in sorted(ADAPTERS):
        try:
            env = ", ".join(adapter_class(name).required_env) or "(none)"
        except Exception as exc:  # pragma: no cover
            env = f"(could not import: {exc})"
        print(f"{name:14s} env: {env}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="butterflybench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run one memory system")
    r.add_argument("--system", required=True, choices=sorted(ADAPTERS))
    r.add_argument("--split", default="mini", choices=["mini", "dev", "test", "handwritten", "long", "tiebreak", "all"])
    r.add_argument("--data", default=str(DEFAULT_DATA))
    r.add_argument("--answer-mode", default="reader", choices=["reader", "native", "context"])
    r.add_argument("--reader", default=None, help="provider:model, e.g. openai:gpt-6-luna (env BUTTERFLYBENCH_READER)")
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--context-budget", type=int, default=None,
                   help="tokens of memory the reader may see (default: 1000 on the long and tiebreak splits, else no limit; 0 = no limit)")
    r.add_argument("--max-cost", type=float, default=None,
                   help="stop once this many dollars were spent on LLM calls; the finished stories are kept")
    r.add_argument("--max-minutes", type=float, default=None, help="start no new story after this many minutes")
    r.add_argument("--llm-host", default=None,
                   help=f"OpenRouter host that serves {MEMORY_MODEL}, or \"any\" (default: the one that the ranking on the split needs)")
    r.add_argument("--shard", default=None, help="run every n-th scenario, as i/n (for parallel jobs)")
    r.add_argument("--domain", action="append", help="only these domains (repeatable)")
    r.add_argument("--run-id", default=None, help="reuse to resume a run")
    r.add_argument("--out", default="results")
    r.add_argument("--opt", action="append", help="adapter option key=value (repeatable)")
    r.set_defaults(fn=cmd_run)

    v = sub.add_parser("validate", help="check a dataset")
    v.add_argument("path", nargs="?", default=str(DEFAULT_DATA))
    v.set_defaults(fn=cmd_validate)

    lb = sub.add_parser("leaderboard", help="build the leaderboard from published runs")
    lb.add_argument("runs", nargs="?", default="leaderboard/runs")
    lb.add_argument("--out", default=None, help="write the Markdown page here")
    lb.add_argument("--json", default=None, help="write the data the website reads here")
    lb.add_argument("--data", default=str(DEFAULT_DATA))
    lb.set_defaults(fn=cmd_leaderboard)

    cp = sub.add_parser("compare", help="paired difference between two runs")
    cp.add_argument("run_a")
    cp.add_argument("run_b")
    cp.set_defaults(fn=cmd_compare)

    ra = sub.add_parser("reanswer", help="answer a saved run's questions again from the memory it retrieved")
    ra.add_argument("run_dir")
    ra.add_argument("--reader", default=None, help="provider:model (env BUTTERFLYBENCH_READER)")
    ra.add_argument("--blanks-only", action="store_true", help="only questions whose answer came back blank")
    ra.add_argument("--out", required=True, help="folder for the new run")
    ra.set_defaults(fn=cmd_reanswer)

    pb = sub.add_parser("publish", help="copy finished runs, with every answer, into the leaderboard folder")
    pb.add_argument("run_dirs", nargs="+")
    pb.add_argument("--runs", default="leaderboard/runs")
    pb.add_argument("--parts", nargs="+", default=[], metavar="FOLDER",
                    help="the run's shards, one folder per workflow run it took, first one first: "
                         "leaves what dropped stories used out of its cost")
    pb.add_argument("--machine", help="where the run took place, if not on GitHub's own machines, such as boat.dev: "
                                      "shown beside its times")
    pb.set_defaults(fn=cmd_publish)

    rs = sub.add_parser("rescore", help="re-score a saved run")
    rs.add_argument("run_dir")
    rs.set_defaults(fn=cmd_rescore)

    mg = sub.add_parser("merge", help="combine shard runs into one run")
    mg.add_argument("run_dirs", nargs="+")
    mg.add_argument("--out", required=True)
    mg.set_defaults(fn=cmd_merge)

    fl = sub.add_parser("floors", help="scores of trivial answering rules")
    fl.add_argument("--split", default="all")
    fl.add_argument("--data", default=str(DEFAULT_DATA))
    fl.set_defaults(fn=cmd_floors)

    ls = sub.add_parser("list", help="list adapters and the env vars they need")
    ls.set_defaults(fn=cmd_list)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
