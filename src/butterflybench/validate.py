"""Validate ButterflyBench scenario files.

Usage:
    python -m butterflybench.validate data/butterflybench-v0.3
    python -m butterflybench.validate path/to/file.jsonl

Exit code 0 when everything passes (a summary is printed), 1 otherwise.

Matching rules used here mirror how answers are scored: text and aliases are
normalized (case-folded, every run of non-word characters turned into one
space) and an alias "appears" in a text when it occurs as a whole-word token
sequence. Overlap between two aliases means one appears inside the other.

A probe whose ``note`` contains ``forced-choice`` asks the reader to pick
between named options, so its question may (and must) name both the gold
option and the stale one. Its ``options`` list every option the question
names (gold included), each as a short token found in the question, and
exactly one of them matches the gold answers. Other probes have no options.

Other checks worth knowing about:

* No gold alias of a ripple (or reversal-kept) probe may appear in an
  update session, so a derived answer is never handed over by the update
  itself (a company called "Samsung Electronics" would leak the industry
  "electronics"). Plain stable facts may be confirmed in an update.
* A direct probe lists the old root aliases as ``stale_evidence``, except
  aliases the update itself names ("I moved from Boston to Seattle"): those
  say nothing about stale retrieval. It may be empty only when every old
  alias is named in an update.
* ``long.jsonl``, when present, holds long variants of test scenarios
  (id + ``-long``, tag ``long``): the test scenario buried in 30-40 more filler
  sessions and three about other people going through the same kind of change,
  which mention no answer, old or new, and no option. Long scenarios use ``LONG_LIMITS`` and must keep the base
  scenario's non-filler sessions and probes exactly (``validate_long``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

from butterflybench.matching import contains, contains_any, normalize  # noqa: F401  (re-exported)
from butterflybench.schema import (
    PROBE_KINDS,
    ROLES,
    SCHEMA_VERSION,
    SESSION_KINDS,
    UPDATE_STYLES,
    Scenario,
    iter_scenarios,
)

FORCED_CHOICE = "forced-choice"
REVERSAL_KEPT = "reversal-kept"

# Ranges the generator promises; LLM-generated scenarios get the loose ones.
GENERATED_LIMITS = {"background": (2, 3), "filler": (2, 5), "other": (0, 0), "probes": (6, 12)}
LOOSE_LIMITS = {"background": (1, 4), "filler": (1, 6), "other": (0, 0), "probes": (5, 14)}
LONG_LIMITS = {"background": (2, 3), "filler": (30, 45), "other": (3, 3), "probes": (6, 12)}
LONG_TAG = "long"
LONG_SUFFIX = "-long"
LONG_FILE = "long.jsonl"
TIEBREAK_FILE = "tiebreak.jsonl"
LONG_MIN_FILLER_AFTER_UPDATE = 10
UPDATE_COUNT = {"explicit": (1, 1), "implicit": (1, 1), "reversal": (2, 2), "chain": (2, 2)}
SPLIT_FILES = ("dev.jsonl", "test.jsonl", "handwritten.jsonl")



def overlaps(a: str, b: str) -> bool:
    return contains(a, b) or contains(b, a)


def alias_overlaps(xs: Sequence[str], ys: Sequence[str]) -> list[tuple[str, str]]:
    return [(x, y) for x in xs for y in ys if overlaps(x, y)]


def is_forced_choice(note: str) -> bool:
    return FORCED_CHOICE in (note or "")


def _date(s: str) -> dt.date | None:
    try:
        return dt.date.fromisoformat(s)
    except (TypeError, ValueError):
        return None


def _session_text(session) -> str:
    return "\n".join(t.content for t in session.turns)


def validate_scenario(sc: Scenario) -> list[str]:
    errs: list[str] = []

    def err(msg: str) -> None:
        errs.append(f"{sc.id}: {msg}")

    # ---- scenario fields -------------------------------------------------
    if not sc.id:
        err("empty scenario id")
    if sc.schema_version != SCHEMA_VERSION:
        err(f"schema_version {sc.schema_version!r} != {SCHEMA_VERSION!r}")
    if not sc.domain:
        err("empty domain")
    if sc.update_style not in UPDATE_STYLES:
        err(f"update_style {sc.update_style!r} not in {UPDATE_STYLES}")
    if sc.source not in ("generated", "handwritten"):
        err(f"source {sc.source!r} must be 'generated' or 'handwritten'")
    if not sc.persona:
        err("empty persona")
    if not isinstance(sc.tags, list):
        err("tags must be a list")
    if sc.source != "generated":
        limits = LOOSE_LIMITS
    elif LONG_TAG in sc.tags:
        limits = LONG_LIMITS
    else:
        limits = GENERATED_LIMITS

    # ---- sessions --------------------------------------------------------
    if not sc.sessions:
        err("no sessions")
        return errs
    seen_sid: set[str] = set()
    prev: dt.date | None = None
    for s in sc.sessions:
        if s.id in seen_sid:
            err(f"duplicate session id {s.id}")
        seen_sid.add(s.id)
        if s.kind not in SESSION_KINDS:
            err(f"session {s.id}: kind {s.kind!r} not in {SESSION_KINDS}")
        d = _date(s.date)
        if d is None:
            err(f"session {s.id}: bad date {s.date!r}")
        else:
            if prev is not None and d <= prev:
                err(f"session {s.id}: date {s.date} not after previous session")
            prev = d
        if not s.turns:
            err(f"session {s.id}: no turns")
        for i, t in enumerate(s.turns):
            if t.role not in ROLES:
                err(f"session {s.id} turn {i}: role {t.role!r}")
            if not (t.content or "").strip():
                err(f"session {s.id} turn {i}: empty content")
    ask = _date(sc.ask_date)
    if ask is None:
        err(f"bad ask_date {sc.ask_date!r}")
    elif prev is not None and ask <= prev:
        err(f"ask_date {sc.ask_date} not after last session")

    kinds = [s.kind for s in sc.sessions]
    counts = Counter(kinds)
    lo, hi = limits["background"]
    if not lo <= counts["background"] <= hi:
        err(f"{counts['background']} background sessions, want {lo}-{hi}")
    lo, hi = limits["filler"]
    if not lo <= counts["filler"] <= hi:
        err(f"{counts['filler']} filler sessions, want {lo}-{hi}")
    lo, hi = limits["other"]
    if not lo <= counts["other"] <= hi:
        err(f"{counts['other']} sessions about other people, want {lo}-{hi}")
    lo, hi = UPDATE_COUNT.get(sc.update_style, (1, 2))
    if not lo <= counts["update"] <= hi:
        err(f"{counts['update']} update sessions for style {sc.update_style}, want {lo}-{hi}")
    if kinds and kinds[0] != "background":
        err("first session must be a background session")
    if "update" in kinds:
        first_update = kinds.index("update")
        if "background" in kinds[first_update:]:
            err("a background session comes after an update session")
    else:
        first_update = len(kinds)

    background_text = "\n".join(_session_text(s) for s in sc.sessions if s.kind == "background")
    update_texts = [_session_text(s) for s in sc.sessions if s.kind == "update"]
    all_update_text = "\n".join(update_texts)
    after_update_text = "\n".join(_session_text(s) for s in sc.sessions[first_update:])
    filler_sessions = [s for s in sc.sessions if s.kind == "filler"]

    # ---- probes ----------------------------------------------------------
    if not sc.probes:
        err("no probes")
        return errs
    pcounts = Counter(p.kind for p in sc.probes)
    lo, hi = limits["probes"]
    if not lo <= len(sc.probes) <= hi:
        err(f"{len(sc.probes)} probes, want {lo}-{hi}")
    if pcounts["direct"] != 1:
        err(f"{pcounts['direct']} direct probes, want exactly 1")
    if pcounts["ripple"] < 2:
        err(f"{pcounts['ripple']} ripple probes, want >= 2")
    if pcounts["stable"] < 2:
        err(f"{pcounts['stable']} stable probes, want >= 2")
    if sc.update_style != "reversal" and pcounts["invalidated"] < 1:
        err("no invalidated probe")
    if sc.update_style == "reversal" and pcounts["invalidated"]:
        err("reversal scenarios must not have invalidated probes (the old facts hold again)")

    direct = [p for p in sc.probes if p.kind == "direct"]
    root_aliases = [a for p in direct for a in p.answers + p.stale]
    dependent_aliases = [
        a for p in sc.probes if p.kind in ("direct", "ripple", "invalidated") for a in p.answers + p.stale
    ]
    all_aliases = [a for p in sc.probes for a in p.answers + p.stale]
    any_hop2 = False
    seen_pid: set[str] = set()

    for p in sc.probes:
        def perr(msg: str, p=p) -> None:
            err(f"probe {p.id}: {msg}")

        if p.id in seen_pid:
            perr("duplicate probe id")
        seen_pid.add(p.id)
        if p.kind not in PROBE_KINDS:
            perr(f"kind {p.kind!r} not in {PROBE_KINDS}")
        if not isinstance(p.hop, int) or p.hop < 0:
            perr(f"bad hop {p.hop!r}")
            continue
        if p.hop >= 2:
            any_hop2 = True
        if not p.question.strip():
            perr("empty question")
        if not p.path:
            perr("empty path")
        if not p.evidence:
            perr("empty evidence")
        if p.kind == "direct" and p.hop != 0:
            perr("direct probes are hop 0")
        if p.kind in ("ripple", "invalidated") and p.hop < 1:
            perr(f"{p.kind} probes need hop >= 1")
        kept = REVERSAL_KEPT in (p.note or "")
        if p.kind == "stable" and p.hop != 0 and not kept:
            perr("stable probes are hop 0 (unless marked reversal-kept)")

        if p.kind == "invalidated":
            if not p.expects_unknown:
                perr("invalidated probe must set expects_unknown")
            if p.answers:
                perr("invalidated probe must have no answers")
            if not p.stale:
                perr("invalidated probe needs >= 1 stale alias")
        else:
            if p.expects_unknown:
                perr("only invalidated probes expect unknown")
            if not p.answers:
                perr("needs >= 1 answer alias")

        for g, s in alias_overlaps(p.answers, p.stale):
            perr(f"gold alias {g!r} overlaps stale alias {s!r}")

        fc = is_forced_choice(p.note)
        options = list(getattr(p, "options", None) or [])
        if fc:
            if not contains_any(p.question, p.answers):
                perr("forced-choice question does not name the gold option")
            if p.stale and not contains_any(p.question, p.stale):
                perr("forced-choice question does not name the stale option")
            if len(options) < 2:
                perr(f"forced-choice probe needs >= 2 options, has {options}")
            else:
                if len({normalize(o) for o in options}) != len(options):
                    perr(f"duplicate options {options}")
                gold_opts = [o for o in options if alias_overlaps([o], p.answers)]
                if len(gold_opts) != 1:
                    perr(f"exactly one option must match the gold answers, got {gold_opts} of {options}")
                for o in options:
                    if not contains(p.question, o):
                        perr(f"option {o!r} does not appear in the question")
                for o in options:
                    if o not in gold_opts and alias_overlaps([o], p.answers):
                        perr(f"option {o!r} overlaps a gold alias")
        else:
            if options:
                perr(f"only forced-choice probes have options, got {options}")
            leak = contains_any(p.question, p.answers + p.stale)
            if leak:
                perr(f"question leaks its own alias(es) {leak}")
            if p.kind != "direct":
                rleak = contains_any(p.question, root_aliases)
                if rleak:
                    perr(f"question mentions the root value {rleak}")

        if p.kind == "stable":
            for g, o in alias_overlaps(p.answers, dependent_aliases):
                perr(f"stable alias {g!r} overlaps changed-fact alias {o!r}")
            if not contains_any(background_text, p.answers):
                perr("stable value never stated in a background session")

        if p.kind == "direct":
            if not any(contains_any(t, p.answers) for t in update_texts):
                perr("root value never stated in an update session")
            unnamed = [a for a in p.stale if not contains(all_update_text, a)]
            if unnamed and not p.stale_evidence:
                perr(f"direct probe needs stale_evidence (old root aliases {unnamed} are not named in an update)")
            named = [a for a in p.stale_evidence if contains(all_update_text, a)]
            if named:
                perr(f"direct stale_evidence {named} is named in an update, so it cannot show stale retrieval")
        elif p.kind == "ripple" or kept:
            # A plain stable fact may be confirmed in an update ("I start at
            # Nintendo, same role"), so only derived answers are checked.
            leak = contains_any(all_update_text, p.answers)
            if leak:
                perr(f"gold alias(es) {leak} appear in an update session")

        if p.kind in ("ripple", "invalidated"):
            if sc.update_style == "reversal":
                if not contains_any(background_text, p.answers):
                    perr("reversal: the kept dependent value is never stated in background")
            elif not contains_any(background_text, p.stale):
                perr("stale dependent value never stated in a background session")
            restated = contains_any(after_update_text, p.stale)
            if restated:
                perr(f"stale dependent value restated in/after the update: {restated}")
        if kept and not contains_any(background_text, p.answers):
            perr("reversal-kept value never stated in background")

    if any_hop2 and "hop2" not in sc.tags:
        err("has a hop-2 probe but no 'hop2' tag")
    if not any_hop2 and "hop2" in sc.tags:
        err("'hop2' tag but no hop-2 probe")

    competing = _competing_conversations({p.path[0].removeprefix("profile.") for p in sc.probes if p.path})
    for s in filler_sessions:
        topic = competing.get(tuple(t.content for t in s.turns))
        if topic:
            err(f"filler session {s.id} ({topic}) is a second answer to a stable-fact question")
        hits = contains_any(_session_text(s), all_aliases)
        if hits:
            err(f"filler session {s.id} mentions probe alias(es) {sorted(set(hits))}")
    options = [o for p in sc.probes for o in p.options]
    for s in sc.sessions:
        if s.kind == "other":
            hits = contains_any(_session_text(s), all_aliases + options)
            if hits:
                err(f"session {s.id} about someone else mentions probe alias(es) {sorted(set(hits))}")
            if contains(_session_text(s), sc.persona):
                err(f"session {s.id} about someone else names the user")
    return errs


def _competing_conversations(asked: set[str]) -> dict[tuple[str, ...], str]:
    """Filler conversations, by their turns, that would answer one of the asked facts."""
    from butterflybench.generate import templates as T

    keys = T.competing_filler(asked)
    return {tuple(turns): key for key, turns in T.FILLERS + T.LONG_FILLERS if key in keys}


def validate(scenarios: Sequence[Scenario]) -> list[str]:
    """Return a list of error strings (empty when everything is valid)."""
    errs: list[str] = []
    ids = Counter(s.id for s in scenarios)
    for sid, n in ids.items():
        if n > 1:
            errs.append(f"{sid}: scenario id used {n} times")
    pids = Counter(p.id for s in scenarios for p in s.probes)
    for pid, n in pids.items():
        if n > 1:
            errs.append(f"{pid}: probe id used {n} times")
    for sc in scenarios:
        errs.extend(validate_scenario(sc))
    return errs


def validate_long(long: Sequence[Scenario], bases: Sequence[Scenario]) -> list[str]:
    """Check long variants against the test scenarios they were built from.

    Each long scenario must be tagged ``long``, be named after a test scenario
    plus ``-long``, share its domain, style, persona and source, keep every
    non-filler session (id, date, kind, turns) and every original filler
    session in the same order, keep the probes unchanged, have at least
    ``LONG_MIN_FILLER_AFTER_UPDATE`` filler sessions after the last update, and
    never repeat a filler conversation."""
    errs: list[str] = []
    base_by_id = {s.id: s for s in bases}
    for sc in long:
        def err(msg: str, sc=sc) -> None:
            errs.append(f"{sc.id}: {msg}")

        if LONG_TAG not in sc.tags:
            err(f"long scenario lacks the {LONG_TAG!r} tag")
        if not sc.id.endswith(LONG_SUFFIX):
            err(f"long scenario id does not end with {LONG_SUFFIX!r}")
            continue
        base = base_by_id.get(sc.id[: -len(LONG_SUFFIX)])
        if base is None:
            err(f"base scenario {sc.id[: -len(LONG_SUFFIX)]} not found in test")
            continue
        for attr in ("domain", "update_style", "persona", "source", "schema_version"):
            if getattr(sc, attr) != getattr(base, attr):
                err(f"{attr} {getattr(sc, attr)!r} differs from base {getattr(base, attr)!r}")
        if [t for t in sc.tags if t != LONG_TAG] != list(base.tags):
            err("tags differ from the base scenario's (apart from 'long')")
        added = ("filler", "other")
        want = [_session_dict(s) for s in base.sessions if s.kind not in added]
        if [_session_dict(s) for s in sc.sessions if s.kind not in added] != want:
            err("non-filler sessions differ from the base scenario's")
        ids = [s.id for s in sc.sessions]
        positions = []
        for s in base.sessions:
            if s.kind == "filler":
                if s.id not in ids or _session_dict(sc.sessions[ids.index(s.id)]) != _session_dict(s):
                    err(f"base filler session {s.id} missing or changed")
            if s.id in ids:
                positions.append(ids.index(s.id))
        if positions != sorted(positions):
            err("base sessions are out of their original order")
        if [p.__dict__ for p in sc.probes] != [p.__dict__ for p in base.probes]:
            err("probes differ from the base scenario's")
        kinds = [s.kind for s in sc.sessions]
        if "update" in kinds:
            last_update = len(kinds) - 1 - kinds[::-1].index("update")
            after = kinds[last_update + 1:].count("filler")
            if after < LONG_MIN_FILLER_AFTER_UPDATE:
                err(f"{after} filler sessions after the last update, want >= {LONG_MIN_FILLER_AFTER_UPDATE}")
            if not 1 <= kinds[:last_update].count("other") < kinds.count("other"):
                err("needs news about other people both before and after the last update")
        convs = Counter(tuple(t.content for t in s.turns) for s in sc.sessions if s.kind in added)
        if any(n > 1 for n in convs.values()):
            err("an added conversation is repeated")
    return errs


def _session_dict(s) -> dict:
    return {"id": s.id, "date": s.date, "kind": s.kind, "turns": [(t.role, t.content) for t in s.turns]}


def summarize(scenarios: Sequence[Scenario]) -> str:
    lines = [f"{len(scenarios)} scenarios, {sum(len(s.probes) for s in scenarios)} probes"]
    for label, counter in (
        ("source", Counter(s.source for s in scenarios)),
        ("domain", Counter(s.domain for s in scenarios)),
        ("style", Counter(s.update_style for s in scenarios)),
        ("probe kind", Counter(p.kind for s in scenarios for p in s.probes)),
        ("hop", Counter(p.hop for s in scenarios for p in s.probes)),
    ):
        body = ", ".join(f"{k}={v}" for k, v in sorted(counter.items()))
        lines.append(f"  {label}: {body}")
    fc = sum(1 for s in scenarios for p in s.probes if is_forced_choice(p.note))
    lines.append(f"  forced-choice probes: {fc}")
    return "\n".join(lines)


def _load(path: Path) -> list[Scenario]:
    return list(iter_scenarios(path))


def validate_path(path: str | Path) -> tuple[list[str], list[Scenario]]:
    """Validate a file, or a dataset directory (dev/test/handwritten, plus
    mini and long when present). The scenarios returned are dev, test and
    handwritten only; mini is checked against dev and long against test."""
    p = Path(path)
    if not p.is_dir():
        scen = _load(p)
        errs = validate(scen)
        test_f = p.parent / "test.jsonl"
        if p.name == LONG_FILE and test_f.exists():
            errs.extend(validate_long(scen, _load(test_f)))
        return errs, scen
    errs: list[str] = []
    main: list[Scenario] = []
    by_file: dict[str, list[Scenario]] = {}
    for name in SPLIT_FILES:
        f = p / name
        if f.exists():
            by_file[name] = _load(f)
            main.extend(by_file[name])
        else:
            errs.append(f"{f}: missing")
    errs.extend(validate(main))
    mini_f = p / "mini.jsonl"
    if mini_f.exists():
        mini = _load(mini_f)
        dev = {s.id: s for s in by_file.get("dev.jsonl", [])}
        for s in mini:
            if s.id not in dev:
                errs.append(f"{s.id}: in mini.jsonl but not in dev.jsonl")
            elif dev[s.id].to_dict() != s.to_dict():
                errs.append(f"{s.id}: mini.jsonl copy differs from dev.jsonl")
    long_f = p / LONG_FILE
    if long_f.exists():
        long = _load(long_f)
        errs.extend(validate(long))
        errs.extend(validate_long(long, by_file.get("test.jsonl", [])))
        cells = Counter((s.domain, s.update_style) for s in long)
        if len(set(cells.values())) > 1 or len(cells) != len({(s.domain, s.update_style) for s in main}):
            errs.append(f"{long_f}: needs the same number of scenarios for every domain x style, got {dict(cells)}")
    tie_f = p / TIEBREAK_FILE
    if tie_f.exists():
        tie = _load(tie_f)
        errs.extend(validate(tie))
        cells = Counter((s.domain, s.update_style) for s in tie)
        if len(set(cells.values())) > 1 or len(cells) != len({(s.domain, s.update_style) for s in main}):
            errs.append(f"{tie_f}: needs the same number of scenarios for every domain x style, got {dict(cells)}")
    for f in sorted(p.glob("*.jsonl")):
        if f.name not in SPLIT_FILES and f.name not in ("mini.jsonl", LONG_FILE, TIEBREAK_FILE):
            errs.append(f"{f}: unexpected file (not a known split)")
    return errs, main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate ButterflyBench scenarios.")
    ap.add_argument("path", help="a .jsonl file or a dataset directory")
    ap.add_argument("--max-errors", type=int, default=50)
    args = ap.parse_args(argv)
    try:
        errs, scenarios = validate_path(args.path)
    except ValueError as exc:
        print(f"FAILED: {exc}")
        return 1
    if errs:
        print(f"FAILED: {len(errs)} problem(s)")
        for e in errs[: args.max_errors]:
            print("  " + e)
        if len(errs) > args.max_errors:
            print(f"  ... and {len(errs) - args.max_errors} more")
        return 1
    print("OK")
    print(summarize(scenarios))
    long_f = Path(args.path) / LONG_FILE
    if Path(args.path).is_dir() and long_f.exists():
        long = _load(long_f)
        fill = [sum(s.kind == "filler" for s in sc.sessions) for sc in long]
        print(f"  long split: {len(long)} scenarios, {sum(len(sc.probes) for sc in long)} probes, "
              f"{min(fill)}-{max(fill)} filler sessions each (not counted above)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
