"""Generate the ButterflyBench dataset.

    python -m butterflybench.generate.build --seed 1234 --out data/butterflybench-v0.3

Writes dev.jsonl (~15%), test.jsonl (the rest), mini.jsonl (one dev
scenario per domain x style) and long.jsonl (three test scenarios per domain x
style, each with 30-40 extra filler sessions and three conversations about
other people, see ``build_long``), then prints
counts. Every scenario is checked with ``butterflybench.validate`` as it is built;
a draw that fails is redrawn from the same deterministic random stream.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import functools
import random
import sys
from collections import Counter
from pathlib import Path

from butterflybench.schema import DEFAULT_DATA, UPDATE_STYLES, Probe, Scenario, Session, Turn, dump_scenarios
from butterflybench.validate import (
    FORCED_CHOICE,
    LONG_SUFFIX,
    LONG_TAG,
    REVERSAL_KEPT,
    contains_any,
    summarize,
    validate,
    validate_long,
    validate_scenario,
)

from . import domains as D
from . import others
from . import templates as T

SEED_NAME = "ripplebench"  # part of every random seed, so changing it would change the dataset
DEFAULT_PER_CELL = 15
DEV_FRACTION = 0.15
MAX_ATTEMPTS = 400
LONG_PER_CELL = 3  # test scenarios per domain x style that get a long variant
LONG_EXTRA = (30, 40)  # extra filler sessions per long scenario
LONG_AFTER = (10, 14)  # how many of them go after the last update session
LONG_OTHERS = (1, 2)  # conversations about other people before and after the last update


class GenerationError(RuntimeError):
    pass


def _pick_deps(rng: random.Random, story: D.Story) -> tuple[list[D.Dep], list[D.Dep]]:
    ripples = [d for d in story.deps if d.kind == "ripple"]
    invalids = [d for d in story.deps if d.kind == "invalidated"]
    rng.shuffle(ripples)
    rng.shuffle(invalids)
    chosen_r: list[D.Dep] = []
    groups: set[str] = set()
    want_r = rng.randint(2, 4)
    for d in ripples:
        if len(chosen_r) >= want_r:
            break
        if d.group and d.group in groups:
            continue
        chosen_r.append(d)
        if d.group:
            groups.add(d.group)
    chosen_i: list[D.Dep] = []
    want_i = rng.randint(1, 3)
    for d in invalids:
        if len(chosen_i) >= want_i:
            break
        if d.group and d.group in groups:
            continue
        chosen_i.append(d)
        if d.group:
            groups.add(d.group)
    return chosen_r, chosen_i


def _distribute(rng: random.Random, statements: list[str], n_sessions: int, root_stmt: str) -> list[list[str]]:
    """Split statements across background sessions; the root goes in session 1."""
    rng.shuffle(statements)
    buckets: list[list[str]] = [[] for _ in range(n_sessions)]
    for i, s in enumerate(statements):
        buckets[i % n_sessions].append(s)
    for b in buckets:
        rng.shuffle(b)
    buckets[0].insert(rng.randint(0, min(1, len(buckets[0]))), root_stmt)
    return buckets


_LOWERABLE = {
    "My", "The", "Every", "One", "Nice", "Fun", "Mark", "Food", "Diet", "Getting", "Day", "Good", "Back", "When",
    "At", "Whenever", "Calls", "Our", "Just", "Everything", "For", "If", "Driving", "Nobody", "Work", "Home", "On",
    "Heads", "Food-wise", "Diet-wise", "Working",
}


def _lower_first(text: str) -> str:
    word = text.split(" ", 1)[0].rstrip(",:")
    return text[0].lower() + text[1:] if word in _LOWERABLE else text


def _fresh(rng: random.Random, pool, slot: str):
    """Pick from ``pool`` avoiding repeats within one scenario (tracked on the rng)."""
    used = rng.__dict__.setdefault(slot, [])
    options = [x for x in pool if x not in used] or list(pool)
    x = rng.choice(options)
    used.append(x)
    return x


def _background_turns(rng: random.Random, stmts: list[str]) -> list[Turn]:
    turns: list[Turn] = []
    i = 0
    first = True
    while i < len(stmts):
        take = 1 if len(stmts) - i == 1 else rng.choice((1, 2, 2))
        chunk = " ".join(stmts[i:i + take])
        i += take
        if first:
            text = f"{_fresh(rng, T.BG_OPENERS, 'rb_used_openers')} {chunk}"
            first = False
        else:
            text = f"{rng.choice(T.BG_CONTINUE)} {_lower_first(chunk)}"
        turns.append(Turn("user", text))
        turns.append(Turn("assistant", _fresh(rng, T.ACKS, "rb_used_acks")))
    if rng.random() < 0.4:
        u, a = _fresh(rng, T.MICRO_EXCHANGES, "rb_used_micro")
        turns += [Turn("user", u), Turn("assistant", a)]
    return turns


def _probe_from_dep(d: D.Dep, story: D.Story, style: str) -> Probe:
    if style == "reversal":
        if d.kind == "invalidated":
            return Probe(id="", question=d.question, kind="stable", hop=d.hop, answers=list(d.stale), stale=[],
                         expects_unknown=False, evidence=list(d.stale), stale_evidence=[], path=list(d.path),
                         note=f"{REVERSAL_KEPT}: the planned change was called off, so this still holds")
        return Probe(id="", question=d.question, kind="ripple", hop=d.hop, answers=list(d.answers),
                     stale=list(d.stale), evidence=list(d.answers), stale_evidence=[], path=list(d.path),
                     note=d.note, options=list(d.options))
    if d.kind == "invalidated":
        return Probe(id="", question=d.question, kind="invalidated", hop=d.hop, answers=[], stale=list(d.stale),
                     expects_unknown=True, evidence=list(story.gold_root), stale_evidence=list(d.stated),
                     path=list(d.path), note=d.note or "changed by the update; new value never given")
    return Probe(id="", question=d.question, kind="ripple", hop=d.hop, answers=list(d.answers), stale=list(d.stale),
                 evidence=list(story.gold_root), stale_evidence=list(d.stated), path=list(d.path), note=d.note,
                 options=list(d.options))


def direct_stale_evidence(stale: list[str], update_texts: list[str]) -> list[str]:
    """Old root aliases that show stale context was retrieved.

    An alias the update itself names ("I moved from Boston to Seattle") is
    left out: retrieving the update is the right thing to do, so seeing that
    alias says nothing about stale context."""
    return [a for a in stale if not any(contains_any(t, [a]) for t in update_texts)]


def _session_dates(rng: random.Random, n: int) -> tuple[list[str], str]:
    day = dt.date(2026, 1, 3) + dt.timedelta(days=rng.randint(0, 70))
    dates = []
    for i in range(n):
        if i:
            day += dt.timedelta(days=rng.randint(3, 21))
        dates.append(day.isoformat())
    ask = day + dt.timedelta(days=rng.randint(1, 14))
    return dates, ask.isoformat()


def _layout(rng: random.Random, n_bg: int, n_fill: int, n_up: int) -> list[str]:
    """Order of session kinds. Background first; filler anywhere after the first
    session; with two updates at least one filler sits between them."""
    kinds = ["background"] * n_bg + ["update"] * n_up
    fillers = n_fill
    if n_up == 2:
        kinds.insert(n_bg + 1, "filler")
        fillers -= 1
    for _ in range(fillers):
        kinds.insert(rng.randint(1, len(kinds)), "filler")
    return kinds


def build_scenario(domain: str, style: str, index: int, seed: int) -> tuple[Scenario, int]:
    """Build one valid scenario. Returns (scenario, attempts used)."""
    rng = random.Random(f"{SEED_NAME}/{seed}/{domain}/{style}/{index}")
    builder = D.BUILDERS[domain]
    sid = f"rb-{domain}-{style}-{index:04d}"
    last_errs: list[str] = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        for slot in ("rb_used_followups", "rb_used_openers", "rb_used_micro", "rb_used_acks"):
            rng.__dict__.pop(slot, None)
        used: set[str] = set()
        persona = rng.choice(T.FIRST_NAMES)
        used.add(persona)
        story = builder(rng, style, used)
        if story is None:
            continue
        ripples, invalids = _pick_deps(rng, story)
        if len(ripples) < 2 or not invalids:
            continue
        # stable facts
        cands = D.stable_facts(rng, used)
        keys = [k for k in cands if k not in story.exclude_stables]
        rng.shuffle(keys)
        prefer = [k for k in story.prefer_stables if k in keys]
        keys = prefer + [k for k in keys if k not in prefer]
        n_stable = rng.randint(2, 3)
        dep_aliases = story.gold_root + story.stale_root + [a for d in ripples + invalids for a in d.answers + d.stale]
        stables = []
        for k in keys:
            sf = cands[k]
            if any(contains_any(a, dep_aliases) or contains_any(x, sf.answers) for a in sf.answers for x in dep_aliases):
                continue
            stables.append(sf)
            if len(stables) == n_stable:
                break
        if len(stables) < 2:
            continue

        # probes
        update_texts = ["\n".join(u) for u in story.updates]
        probes: list[Probe] = [Probe(
            id="", question=story.direct_question, kind="direct", hop=0, answers=list(story.gold_root),
            stale=list(story.stale_root), evidence=list(story.gold_root),
            stale_evidence=direct_stale_evidence(list(story.stale_root), update_texts), path=[story.root_key],
            note="root fact")]
        probes += [_probe_from_dep(d, story, style) for d in ripples + invalids]
        probes += [Probe(id="", question=sf.question, kind="stable", hop=0, answers=list(sf.answers), stale=[],
                         evidence=list(sf.answers[:1]), stale_evidence=[], path=[f"profile.{sf.key}"],
                         note="unrelated to the change") for sf in stables]
        head, rest = probes[0], probes[1:]
        rng.shuffle(rest)
        probes = [head] + rest
        for i, p in enumerate(probes, 1):
            p.id = f"{sid}-p{i:02d}"

        # sessions
        statements = [d.statement for d in ripples + invalids] + [sf.statement for sf in stables]
        n_bg = rng.choice((2, 3)) if len(statements) >= 4 else 2
        buckets = _distribute(rng, statements, n_bg, story.root_statement)
        n_up = len(story.updates)
        n_fill = rng.randint(2, 5)
        all_aliases = [a for p in probes for a in p.answers + p.stale]
        banned = T.FILLER_EXCLUDE.get(domain, set()) | T.competing_filler(sf.key for sf in stables)
        fillers = [f for f in T.FILLERS if f[0] not in banned and not any(contains_any(t, all_aliases) for t in f[1])]
        if len(fillers) < n_fill:
            continue
        rng.shuffle(fillers)
        kinds = _layout(rng, n_bg, n_fill, n_up)
        dates, ask = _session_dates(rng, len(kinds))
        sessions: list[Session] = []
        bi = fi = ui = 0
        for i, (kind, date) in enumerate(zip(kinds, dates), 1):
            if kind == "background":
                turns = _background_turns(rng, buckets[bi])
                bi += 1
            elif kind == "filler":
                turns = [Turn("user" if j % 2 == 0 else "assistant", t) for j, t in enumerate(fillers[fi][1])]
                fi += 1
            else:
                turns = [Turn("user" if j % 2 == 0 else "assistant", t) for j, t in enumerate(story.updates[ui])]
                ui += 1
            sessions.append(Session(id=f"{sid}-s{i:02d}", date=date, kind=kind, turns=turns))

        tags = [domain, style] + list(story.tags)
        if any(p.hop >= 2 for p in probes):
            tags.append("hop2")
        if any(FORCED_CHOICE in p.note for p in probes):
            tags.append("forced-choice")
        sc = Scenario(id=sid, domain=domain, update_style=style, persona=persona, ask_date=ask, sessions=sessions,
                      probes=probes, tags=tags, source="generated")
        errs = validate_scenario(sc)
        if not errs:
            return sc, attempt
        last_errs = errs
    raise GenerationError(f"{sid}: no valid scenario after {MAX_ATTEMPTS} attempts; last errors: {last_errs[:5]}")


def generate(seed: int = 1234, per_cell: int = DEFAULT_PER_CELL) -> tuple[list[Scenario], Counter]:
    scenarios: list[Scenario] = []
    attempts: Counter = Counter()
    for domain in D.DOMAINS:
        for style in UPDATE_STYLES:
            for i in range(per_cell):
                sc, n = build_scenario(domain, style, i, seed)
                scenarios.append(sc)
                attempts[domain] += n
    return scenarios, attempts


def split(scenarios: list[Scenario], seed: int) -> tuple[list[Scenario], list[Scenario], list[Scenario]]:
    """Deterministic dev/test split, stratified by domain x style.

    Each cell sends its first two scenarios to dev; a seeded draw of extra
    cells sends a third, so dev is ~15% overall. mini = the first dev scenario
    of every cell."""
    cells: dict[tuple[str, str], list[Scenario]] = {}
    for s in scenarios:
        cells.setdefault((s.domain, s.update_style), []).append(s)
    n_dev_target = round(len(scenarios) * DEV_FRACTION)
    base = 2 if all(len(v) >= 3 for v in cells.values()) else 1
    extra = max(0, n_dev_target - base * len(cells))
    keys = sorted(cells)
    rng = random.Random(f"{SEED_NAME}/{seed}/split")
    extra_cells = set(rng.sample(keys, min(extra, len(keys))))
    dev, test, mini = [], [], []
    for k in keys:
        group = cells[k]
        n = base + (1 if k in extra_cells else 0)
        dev += group[:n]
        test += group[n:]
        mini.append(group[0])
    return dev, test, mini


@functools.cache
def _fillers_naming_the_world() -> frozenset[str]:
    return frozenset(T.filler_world_hits(T.FILLERS + T.LONG_FILLERS))


def _long_pool(base: Scenario) -> list[tuple[str, tuple[str, ...]]]:
    """Filler that may be added to ``base``: FILLERS + LONG_FILLERS minus the
    topics banned for its domain, minus any filler mentioning one of its
    probe aliases (the same test the normal build applies), minus fillers
    already in the scenario and any that names something from world.py."""
    asked = {p.path[0].removeprefix("profile.") for p in base.probes if p.path}
    banned = (T.FILLER_EXCLUDE.get(base.domain, set()) | T.LONG_FILLER_EXCLUDE.get(base.domain, set())
              | T.competing_filler(asked))
    all_aliases = [a for p in base.probes for a in p.answers + p.stale]
    present = {tuple(t.content for t in s.turns) for s in base.sessions if s.kind == "filler"}
    dirty = _fillers_naming_the_world()
    return [f for f in T.FILLERS + T.LONG_FILLERS
            if f[0] not in banned and f[0] not in dirty and tuple(f[1]) not in present
            and not any(contains_any(t, all_aliases) for t in f[1])]


def build_long_scenario(base: Scenario, seed: int) -> Scenario:
    """Bury one scenario in extra filler and in news about other people.

    Every original session keeps its id, date, kind, turns and place in the
    order; probes are copied unchanged. 30-40 new filler sessions go into the
    date gaps between sessions and after the last one, with 10-14 of them
    after the last update so the update is not the most recent thing said.
    Three conversations about other people (see ``others``) join them, one
    before the last update and two after it.
    Dates stay strictly ascending; ask_date moves later only when a new
    session would land on or after it."""
    rng = random.Random(f"{SEED_NAME}/{seed}/long/{base.id}")
    pool = _long_pool(base)
    n_extra = rng.randint(*LONG_EXTRA)
    if len(pool) < n_extra:
        raise GenerationError(f"{base.id}: only {len(pool)} usable fillers for a long variant, want {n_extra}")
    chosen = rng.sample(pool, n_extra)

    n = len(base.sessions)
    dates = [dt.date.fromisoformat(s.date) for s in base.sessions]
    last_update = max(i for i, s in enumerate(base.sessions) if s.kind == "update")
    # Gap j sits after session j; the last gap (the tail) has no upper bound.
    cap: list[int | None] = [(dates[j + 1] - dates[j]).days - 1 for j in range(n - 1)] + [None]
    counts = [0] * n

    def room(j: int) -> bool:
        c = cap[j]
        return c is None or counts[j] < c

    n_after = rng.randint(*LONG_AFTER) + LONG_OTHERS[1]
    n_before = n_extra - n_after + sum(LONG_OTHERS)
    before = [j for j in range(last_update)]
    after = [j for j in range(last_update, n)]
    overflow = 0
    for _ in range(n_before):
        open_gaps = [j for j in before if room(j)]
        if not open_gaps:
            overflow += 1
            continue
        weights = [cap[j] - counts[j] for j in open_gaps]
        counts[rng.choices(open_gaps, weights)[0]] += 1
    for _ in range(n_after + overflow):
        counts[rng.choice([j for j in after if room(j)])] += 1

    long_id = base.id + LONG_SUFFIX
    sessions: list[Session] = []
    # Which of the new sessions, counted in order, are about someone else.
    split_at = sum(counts[:last_update])
    about_others = set(rng.sample(range(split_at), LONG_OTHERS[0]))
    about_others |= set(rng.sample(range(split_at, sum(counts)), LONG_OTHERS[1]))
    fillers = iter([turns for _, turns in chosen])
    people = others.conversations(base, rng, len(about_others))
    k = 0
    for j, original in enumerate(base.sessions):
        sessions.append(copy.deepcopy(original))
        if not counts[j]:
            continue
        if cap[j] is None:
            day, offsets = dates[j], []
            for _ in range(counts[j]):
                day += dt.timedelta(days=rng.randint(2, 5))
                offsets.append(day)
        else:
            offsets = [dates[j] + dt.timedelta(days=d) for d in sorted(rng.sample(range(1, cap[j] + 1), counts[j]))]
        for day in offsets:
            other = k in about_others
            turns = next(people if other else fillers)
            k += 1
            sessions.append(Session(id=f"{long_id}-{'o' if other else 'f'}{k:02d}", date=day.isoformat(),
                                    kind="other" if other else "filler",
                                    turns=[Turn("user" if i % 2 == 0 else "assistant", t)
                                           for i, t in enumerate(turns)]))
    last = dt.date.fromisoformat(sessions[-1].date)
    ask = dt.date.fromisoformat(base.ask_date)
    if ask <= last:
        ask = last + dt.timedelta(days=rng.randint(1, 7))
    sc = Scenario(id=long_id, domain=base.domain, update_style=base.update_style, persona=base.persona,
                  ask_date=ask.isoformat(), sessions=sessions, probes=copy.deepcopy(base.probes),
                  schema_version=base.schema_version, tags=list(base.tags) + [LONG_TAG], source=base.source)
    errs = validate_scenario(sc) + validate_long([sc], [base])
    if errs:
        raise GenerationError(f"{long_id}: long variant failed validation: {errs[:5]}")
    return sc


def long_bases(test: list[Scenario]) -> list[Scenario]:
    """The test scenarios that get a long variant: the first ``LONG_PER_CELL``
    of every domain x style. They come from test, not dev, so the split that
    ranks systems is not one that adapters are tuned on."""
    seen: Counter = Counter()
    out = []
    for s in test:
        cell = (s.domain, s.update_style)
        if s.source == "generated" and seen[cell] < LONG_PER_CELL:
            seen[cell] += 1
            out.append(s)
    return out


def build_long(test: list[Scenario], seed: int) -> list[Scenario]:
    """The long split: a long variant (id + "-long") of each of ``long_bases``."""
    return [build_long_scenario(s, seed) for s in long_bases(test)]


def _counts(scenarios: list[Scenario]) -> str:
    lines = []
    by = Counter((s.domain, s.update_style) for s in scenarios)
    doms = sorted({d for d, _ in by})
    lines.append("domain x style:")
    lines.append("  " + "".ljust(18) + "".join(st.ljust(10) for st in UPDATE_STYLES))
    for d in doms:
        lines.append("  " + d.ljust(18) + "".join(str(by[(d, st)]).ljust(10) for st in UPDATE_STYLES))
    kh = Counter((p.kind, p.hop) for s in scenarios for p in s.probes)
    lines.append("probe kind x hop: " + ", ".join(f"{k}/hop{h}={n}" for (k, h), n in sorted(kh.items())))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate ButterflyBench scenarios.")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=str(DEFAULT_DATA))
    ap.add_argument("--per-cell", type=int, default=DEFAULT_PER_CELL,
                    help="scenarios per domain x update style (default 15)")
    args = ap.parse_args(argv)

    scenarios, attempts = generate(args.seed, args.per_cell)
    errs = validate(scenarios)
    if errs:
        print("generated data failed validation:\n  " + "\n  ".join(errs[:30]))
        return 1
    dev, test, mini = split(scenarios, args.seed)
    out = Path(args.out)
    dump_scenarios(dev, out / "dev.jsonl")
    dump_scenarios(test, out / "test.jsonl")
    dump_scenarios(mini, out / "mini.jsonl")
    long = build_long(test, args.seed)
    dump_scenarios(long, out / "long.jsonl")
    n_fill = [sum(se.kind == "filler" for se in s.sessions) for s in long]
    print(f"wrote {len(dev)} dev, {len(test)} test, {len(mini)} mini, {len(long)} long scenarios to {out}")
    print(f"long: {min(n_fill)}-{max(n_fill)} filler sessions per scenario, "
          f"{sum(len(s.sessions) for s in long)} sessions in all")
    print(summarize(scenarios))
    print(_counts(scenarios))
    print("draws per domain (attempts incl. redraws): " + ", ".join(f"{k}={v}" for k, v in attempts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
