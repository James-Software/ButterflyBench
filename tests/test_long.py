"""Tests for the long split: test scenarios buried in 30-40 extra filler sessions."""

from __future__ import annotations

import copy
import datetime as dt
import json
from collections import Counter
from pathlib import Path

import pytest

from butterflybench.generate import build, others
from butterflybench.generate import templates as T
from butterflybench.matching import contains_any
from butterflybench.runner import MEMORY_BUDGET, history_tokens
from butterflybench.schema import SPLITS, Turn, load_scenarios, load_split
from butterflybench.validate import (
    LONG_MIN_FILLER_AFTER_UPDATE,
    LONG_SUFFIX,
    LONG_TAG,
    validate,
    validate_long,
    validate_path,
)

DATA = Path(__file__).resolve().parents[1] / "data" / "butterflybench-v0.3"
needs_data = pytest.mark.skipif(not (DATA / "long.jsonl").exists(), reason="long split not generated")


def _dump(scenarios):
    return [json.dumps(s.to_dict(), sort_keys=True) for s in scenarios]


def _added(sc):
    """Filler sessions the long build added (the base scenario's keep their ids)."""
    return [s for s in sc.sessions if s.kind == "filler" and s.id.startswith(sc.id + "-f")]


def _others(sc):
    return [s for s in sc.sessions if s.kind == "other"]


@pytest.fixture(scope="module")
def bases():
    if (DATA / "test.jsonl").exists():
        return build.long_bases(load_split(DATA, "test"))
    scenarios, _ = build.generate(seed=7, per_cell=3)
    return build.long_bases(build.split(scenarios, 7)[1])


@pytest.fixture(scope="module")
def long(bases):
    return build.build_long(bases, 1234)


# ---- templates --------------------------------------------------------------


def test_long_fillers_shape():
    assert len(T.LONG_FILLERS) >= 100
    keys = [k for k, _ in T.FILLERS + T.LONG_FILLERS]
    assert len(keys) == len(set(keys)), [k for k, n in Counter(keys).items() if n > 1]
    for key, turns in T.LONG_FILLERS:
        assert len(turns) == 4, key
        assert all(t.strip() for t in turns), key
    convs = [tuple(t) for _, t in T.FILLERS + T.LONG_FILLERS]
    assert len(convs) == len(set(convs))


def test_long_fillers_name_nothing_from_world():
    terms = T.world_terms()
    # spot-check that the term list really covers each kind of world name
    for name in ("Seattle", "Washington", "Japan", "Nintendo", "Pacific", "euro", "vegan", "falafel",
                 "night shift", "bus", "dinner"):
        assert name in terms, name
    assert T.filler_world_hits(T.LONG_FILLERS) == {}


def test_long_fillers_state_no_user_facts():
    phrases = ("i live", "i work at", "i work for", "my commute", "my job", "my boss", "my wife", "my husband",
               "my partner", "my sister", "my brother", "my mom", "my dad", "my kids", "my son", "my daughter",
               "my dog", "my cat", "my birthday", "i'm vegetarian", "i moved", "my office", "my shift")
    for key, turns in T.LONG_FILLERS:
        for t in turns:
            low = t.lower()
            assert not any(p in low for p in phrases), (key, t)


def test_long_exclusions_name_real_fillers():
    known = {k for k, _ in T.FILLERS + T.LONG_FILLERS}
    for domain, keys in T.LONG_FILLER_EXCLUDE.items():
        assert keys <= known, (domain, keys - known)


# ---- schema and loading -----------------------------------------------------


def test_long_is_a_split_but_not_in_all():
    assert "long" in SPLITS
    for name in ("dev", "test", "handwritten", "mini"):
        assert name in SPLITS


@needs_data
def test_long_split_loads_and_is_left_out_of_all():
    long = load_split(DATA, "long")
    assert len(long) == 72
    everything = load_scenarios(DATA)
    assert not any(s.id.endswith(LONG_SUFFIX) for s in everything)
    assert len(everything) == len(load_split(DATA, "all"))
    held_out = {s.id + LONG_SUFFIX for s in load_split(DATA, "test")}
    assert {s.id for s in long} <= held_out  # never built from the split adapters are tuned on
    cells = Counter((s.domain, s.update_style) for s in long)
    assert set(cells.values()) == {build.LONG_PER_CELL} and len(cells) == 24


@needs_data
def test_every_long_conversation_exceeds_the_memory_budget():
    assert min(history_tokens(s) for s in load_split(DATA, "long")) > 2 * MEMORY_BUDGET


@needs_data
def test_shipped_long_split_validates():
    errs, _ = validate_path(DATA)
    assert errs == [], errs[:10]
    errs, scenarios = validate_path(DATA / "long.jsonl")
    assert errs == [], errs[:10]
    assert len(scenarios) == 72


@needs_data
def test_shipped_long_matches_a_fresh_build():
    """The shipped file is what build_long produces from the shipped test split."""
    shipped = load_split(DATA, "long")
    assert _dump(shipped) == _dump(build.build_long(load_split(DATA, "test"), 1234))


# ---- the build --------------------------------------------------------------


def test_long_validates(long, bases):
    assert validate(long) == []
    assert validate_long(long, bases) == []


def test_long_filler_counts(long, bases):
    base = {s.id: s for s in bases}
    for sc in long:
        added = _added(sc)
        assert 30 <= len(added) <= 40, sc.id
        total = sum(s.kind == "filler" for s in sc.sessions)
        assert 30 <= total <= 45, sc.id
        assert total == len(added) + sum(s.kind == "filler" for s in base[sc.id[: -len(LONG_SUFFIX)]].sessions)
        kinds = [s.kind for s in sc.sessions]
        last_update = len(kinds) - 1 - kinds[::-1].index("update")
        assert kinds[last_update + 1:].count("filler") >= LONG_MIN_FILLER_AFTER_UPDATE, sc.id
        assert kinds[0] == "background"
        assert LONG_TAG in sc.tags


def test_long_preserves_base(long, bases):
    base = {s.id: s for s in bases}
    for sc in long:
        b = base[sc.id[: -len(LONG_SUFFIX)]]
        assert [p.__dict__ for p in sc.probes] == [p.__dict__ for p in b.probes]
        kept = [s for s in sc.sessions if not s.id.startswith((sc.id + "-f", sc.id + "-o"))]
        assert [s.__dict__ for s in kept] == [s.__dict__ for s in b.sessions]
        assert (sc.domain, sc.update_style, sc.persona) == (b.domain, b.update_style, b.persona)


def test_long_dates_ascend_before_ask(long, bases):
    base = {s.id: s for s in bases}
    for sc in long:
        dates = [dt.date.fromisoformat(s.date) for s in sc.sessions]
        assert all(a < b for a, b in zip(dates, dates[1:])), sc.id
        assert dt.date.fromisoformat(sc.ask_date) > dates[-1]
        assert sc.ask_date >= base[sc.id[: -len(LONG_SUFFIX)]].ask_date


def test_long_fillers_clean_and_unrepeated(long):
    terms = T.world_terms()
    for sc in long:
        aliases = [a for p in sc.probes for a in p.answers + p.stale]
        convs = [tuple(t.content for t in s.turns) for s in sc.sessions if s.kind == "filler"]
        assert len(convs) == len(set(convs)), sc.id
        banned = T.FILLER_EXCLUDE.get(sc.domain, set()) | T.LONG_FILLER_EXCLUDE.get(sc.domain, set())
        by_conv = {tuple(t): k for k, t in T.FILLERS + T.LONG_FILLERS}
        for s in _added(sc):
            text = "\n".join(t.content for t in s.turns)
            assert not contains_any(text, terms), (sc.id, s.id, contains_any(text, terms))
            assert not contains_any(text, aliases), (sc.id, s.id)
            assert by_conv[tuple(t.content for t in s.turns)] not in banned, (sc.id, s.id)


# ---- the validator catches broken long data ---------------------------------


def test_validate_long_catches_changes(long, bases):
    sc = copy.deepcopy(long[0])
    sc.probes[0].question += " (changed)"
    assert any("probes differ" in e for e in validate_long([sc], bases))

    sc = copy.deepcopy(long[0])
    first_bg = next(s for s in sc.sessions if s.kind == "background")
    first_bg.turns.append(Turn("user", "extra"))
    assert any("non-filler sessions differ" in e for e in validate_long([sc], bases))

    sc = copy.deepcopy(long[0])
    sc.id = "rb-nope-0000" + LONG_SUFFIX
    assert any("not found in test" in e for e in validate_long([sc], bases))

    sc = copy.deepcopy(long[0])
    added = _added(sc)
    added[1].turns = copy.deepcopy(added[0].turns)
    assert any("repeated" in e for e in validate_long([sc], bases))

    sc = copy.deepcopy(long[0])
    kinds = [s.kind for s in sc.sessions]
    last_update = len(kinds) - 1 - kinds[::-1].index("update")
    sc.sessions = sc.sessions[: last_update + 1 + LONG_MIN_FILLER_AFTER_UPDATE - 1]
    errs = validate_long([sc], bases) + validate([sc])
    assert any("after the last update" in e for e in errs)


def test_long_limits_apply(long):
    sc = copy.deepcopy(long[0])
    sc.sessions = [s for s in sc.sessions if not s.id.startswith(sc.id + "-f")]
    assert any("filler sessions, want 30-45" in e for e in validate([sc]))


def test_full_context_cannot_run_over_budget(tmp_path):
    from butterflybench.adapters import get_adapter
    from butterflybench.runner import RunConfig, merge_runs, run_benchmark
    from butterflybench.schema import load_split

    scns = load_split(DATA, "long")[:3]
    assert all(history_tokens(s) > MEMORY_BUDGET for s in scns)
    cfg = RunConfig(system="full-context", split="long", answer_mode="context", run_id="fc", context_budget=MEMORY_BUDGET)
    s = run_benchmark(get_adapter("full-context"), scns, cfg, out_dir=tmp_path, log=lambda m: None)
    assert s["cannot_run"] and s["can_run"] is False and s["butterfly_score"] is None and s["ceiling"]
    assert "can't run" in s["status"]
    m = merge_runs([tmp_path / "fc"], tmp_path / "merged")
    assert m["cannot_run"] and m["system"] == "full-context"


def test_budget_truncates_other_methods(tmp_path):
    from butterflybench.adapters import get_adapter
    from butterflybench.runner import RunConfig, fit_to_budget, run_benchmark
    from butterflybench.schema import load_split

    text, cut = fit_to_budget("a" * 30 + "\n" + "b" * 30, 10)
    assert cut and text == "a" * 30
    assert fit_to_budget("short", 10) == ("short", False)
    scns = load_split(DATA, "long")[:2]
    cfg = RunConfig(system="recency", split="long", answer_mode="context", run_id="rc", context_budget=50,
                    adapter_options={"top_k": 40})
    run_benchmark(get_adapter("recency", top_k=40), scns, cfg, out_dir=tmp_path, log=lambda m: None)
    import json

    recs = [json.loads(line) for line in open(tmp_path / "rc" / "records.jsonl")]
    assert any(r["truncated"] for r in recs)
    assert all(len(r["context"]) <= 200 for r in recs)


def test_merge_cannot_run_counts_all_shards(tmp_path):
    from butterflybench.adapters import get_adapter
    from butterflybench.runner import RunConfig, merge_runs, run_benchmark
    from butterflybench.schema import load_split

    scns = load_split(DATA, "long")[:4]
    dirs = []
    for i in (1, 2):
        cfg = RunConfig(system="full-context", split="long", answer_mode="reader", run_id=f"s{i}", context_budget=MEMORY_BUDGET)
        run_benchmark(get_adapter("full-context"), scns[i - 1::2], cfg, reader=object(), out_dir=tmp_path,
                      log=lambda m: None)
        dirs.append(tmp_path / f"s{i}")
    m = merge_runs(dirs, tmp_path / "m")
    assert m["n_probes"] == sum(len(s.probes) for s in scns) and m["n_scenarios"] == 4
    assert m["status"].startswith("can't run: 4 of 4")


# ---- other people -----------------------------------------------------------


def test_every_long_story_has_news_about_three_other_people(long):
    for sc in long:
        kinds = [s.kind for s in sc.sessions]
        last_update = len(kinds) - 1 - kinds[::-1].index("update")
        assert kinds[:last_update].count("other") == build.LONG_OTHERS[0]
        assert kinds[last_update:].count("other") == build.LONG_OTHERS[1]


def test_other_people_never_hold_an_answer(long):
    for sc in long:
        banned = others.forbidden(sc)
        for s in _others(sc):
            assert not contains_any(" ".join(t.content for t in s.turns), banned), s.id


def test_every_fact_about_someone_else_says_whose_it_is(long):
    for sc in long:
        rest = " ".join(t.content for s in sc.sessions if s.kind != "other" for t in s.turns)
        names = []
        for s in _others(sc):
            news, facts = s.turns[0].content, s.turns[2].content
            name = next(n for n in T.FIRST_NAMES if any(f"y {r} {n} " in news for r in others.RELATIONS))
            names.append(name)
            assert not contains_any(rest, [name]) and name != sc.persona
            told = [x for x in facts.replace("Dr. ", "Dr ").split(". ") if x and not any(q in x for q, _ in others.ASKS)]
            assert told and all(name in x for x in told), (s.id, told)
        assert len(set(names)) == 3


def test_other_people_have_the_kinds_of_facts_the_user_is_asked_about(long):
    """Without that, they would be filler with a name in it."""
    words = {"home.commute": "commute", "home.dentist": "dentist", "home.gym": "gym", "home.landlord": "landlord",
             "home.coffee_shop": "coffee shop", "work.manager": "manager", "work.team": "team", "work.laptop": "laptop",
             "work.desk_floor": "floor", "work.commute": "commute", "commute.minutes": "commute", "routine.alarm": "alarm"}
    assert set(words) <= set(others.DETAILS)
    rival = []
    for sc in long:
        said = " ".join(t.content for s in _others(sc) for t in s.turns)
        rival += [words[p.path[-1]] in said for p in sc.probes if p.path[-1] in words]
    assert len(rival) > 50 and sum(rival) / len(rival) > 0.75


def test_validator_catches_news_that_holds_an_answer(long, bases):
    sc = copy.deepcopy(long[0])
    gold = next(p for p in sc.probes if p.kind == "direct").answers[0]
    _others(sc)[0].turns[2].content += f" {gold}!"
    assert any("about someone else mentions" in e for e in validate([sc]))
    sc = copy.deepcopy(long[0])
    sc.sessions = [s for s in sc.sessions if s is not _others(sc)[0]]
    assert any("sessions about other people" in e for e in validate([sc]))
    assert any("both before and after" in e for e in validate_long([sc], bases))
