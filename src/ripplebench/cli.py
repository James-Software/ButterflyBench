"""Command line interface.

    ripplebench run --system bm25 --split mini --answer-mode context
    ripplebench run --system cognee --split mini --reader openai:gpt-6-luna
    ripplebench validate data/ripplebench-v0.1
    ripplebench leaderboard results/ --out LEADERBOARD.md
    ripplebench rescore results/<run_id>
    ripplebench list
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ripplebench.adapters import ADAPTERS, AdapterUnavailable, get_adapter

DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data" / "ripplebench-v0.1"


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
    from ripplebench.readers import get_reader
    from ripplebench.runner import DEFAULT_CONTEXT_BUDGETS, RunConfig, default_run_id, run_benchmark
    from ripplebench.schema import load_split

    scenarios = load_split(args.data, args.split)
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
    )
    print(f"RippleBench: {args.system} on {len(scenarios)} {args.split} scenarios ({args.answer_mode}); run {run_id}")
    try:
        summary = run_benchmark(adapter, scenarios, config, reader=reader, out_dir=args.out)
    except AdapterUnavailable as exc:
        print(f"adapter unavailable: {exc}", file=sys.stderr)
        return 2
    _print_summary(summary)
    return 0


def _print_summary(s: dict) -> None:
    def pct(x):
        return "–" if x is None else f"{100 * x:.1f}%"

    print()
    if s.get("ripple_score") is not None:
        print(f"RippleScore: {pct(s['ripple_score'])}  (95% CI {s.get('ripple_score_ci95')})")
        for k, v in s["by_family"].items():
            print(f"  {k:12s} score {pct(v.get('score')):>7}  accuracy {pct(v.get('accuracy')):>7}  "
                  f"stale {pct(v.get('stale_rate')):>7}  n={v['n']}")
        print(f"  ripple score by hop: {s.get('ripple_by_hop')}")
    o = s["overall"]
    print(f"Retrieval: evidence recall {pct(o.get('evidence_recall'))}, stale contamination {pct(o.get('stale_contamination'))}")
    if s.get("errors"):
        print(f"{s['errors']} scenarios failed; see errors.log in the run folder")


def cmd_validate(args) -> int:
    from ripplebench.validate import main as validate_main

    return validate_main([str(args.path)])


def cmd_leaderboard(args) -> int:
    from ripplebench.floors import floors
    from ripplebench.leaderboard import collect, render
    from ripplebench.schema import load_split

    fl = None if args.no_floors else floors(load_split(args.data, "all"))
    text = render(collect(args.results), floors=fl)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


def cmd_rescore(args) -> int:
    from ripplebench.runner import rescore

    _print_summary(rescore(args.run_dir))
    return 0


def cmd_merge(args) -> int:
    from ripplebench.runner import merge_runs

    _print_summary(merge_runs(args.run_dirs, args.out))
    return 0


def cmd_floors(args) -> int:
    from ripplebench.floors import floors
    from ripplebench.schema import load_split

    for name, v in floors(load_split(args.data, args.split)).items():
        print(f"{name:24s} RippleScore {v}")
    return 0


def cmd_list(args) -> int:
    from ripplebench.adapters import adapter_class

    for name in sorted(ADAPTERS):
        try:
            env = ", ".join(adapter_class(name).required_env) or "(none)"
        except Exception as exc:  # pragma: no cover
            env = f"(could not import: {exc})"
        print(f"{name:14s} env: {env}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ripplebench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run one memory system")
    r.add_argument("--system", required=True, choices=sorted(ADAPTERS))
    r.add_argument("--split", default="mini", choices=["mini", "dev", "test", "handwritten", "long", "all"])
    r.add_argument("--data", default=str(DEFAULT_DATA))
    r.add_argument("--answer-mode", default="reader", choices=["reader", "native", "context"])
    r.add_argument("--reader", default=None, help="provider:model, e.g. openai:gpt-6-luna (env RIPPLEBENCH_READER)")
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--context-budget", type=int, default=None,
                   help="tokens of memory the reader may see (default: 1500 on the long split, else no limit; 0 = none)")
    r.add_argument("--shard", default=None, help="run every n-th scenario, as i/n (for parallel jobs)")
    r.add_argument("--domain", action="append", help="only these domains (repeatable)")
    r.add_argument("--run-id", default=None, help="reuse to resume a run")
    r.add_argument("--out", default="results")
    r.add_argument("--opt", action="append", help="adapter option key=value (repeatable)")
    r.set_defaults(fn=cmd_run)

    v = sub.add_parser("validate", help="check a dataset")
    v.add_argument("path", nargs="?", default=str(DEFAULT_DATA))
    v.set_defaults(fn=cmd_validate)

    lb = sub.add_parser("leaderboard", help="render LEADERBOARD.md from results")
    lb.add_argument("results", nargs="?", default="results")
    lb.add_argument("--out", default=None)
    lb.add_argument("--data", default=str(DEFAULT_DATA))
    lb.add_argument("--no-floors", action="store_true", help="leave out the reference-floor table")
    lb.set_defaults(fn=cmd_leaderboard)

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
