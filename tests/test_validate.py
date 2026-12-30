"""Tests for butterflybench.validate: it passes good data and catches broken data."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from butterflybench.generate import build
from butterflybench.schema import Probe, Session, Turn, load_scenarios
from butterflybench.validate import contains, normalize, overlaps, validate, validate_path

DATA = Path(__file__).resolve().parents[1] / "data" / "butterflybench-v0.3"


@pytest.fixture(scope="module")
def base():
    sc, _ = build.build_scenario("relocation_us", "explicit", 0, seed=99)
    return sc


@pytest.fixture
def sc(base):
    return copy.deepcopy(base)


def _first(sc, kind):
    return next(p for p in sc.probes if p.kind == kind)


def _has(errs, needle):
    return any(needle in e for e in errs)


def test_normalize_and_contains():
    assert normalize("Dr. O'Neil, PST!") == "dr o neil pst"
    assert contains("I'm on Pacific time.", "pacific")
    assert not contains("Eastern", "ET")  # whole words only
    assert not contains("CEST", "CET")
    assert overlaps("Central European Time", "Central")
    assert not overlaps("not taxed", "set aside")


def test_good_scenario_passes(sc):
    assert validate([sc]) == []


def test_catches_leak_in_question(sc):
    p = _first(sc, "ripple")
    if "forced-choice" in p.note:
        p.note = ""
    p.question = f"Is it {p.answers[0]} now?"
    assert _has(validate([sc]), "leaks its own alias")


def test_catches_root_in_question(sc):
    p = _first(sc, "invalidated")
    root = _first(sc, "direct").answers[0]
    p.question = f"Now that I'm in {root}, how long is my commute?"
    assert _has(validate([sc]), "mentions the root value")


def test_catches_gold_stale_overlap(sc):
    p = _first(sc, "ripple")
    p.stale = p.stale + [p.answers[0] + " time"]
    assert _has(validate([sc]), "overlaps stale alias")


def test_catches_restated_dependent_in_update(sc):
    p = _first(sc, "invalidated")
    upd = next(s for s in sc.sessions if s.kind == "update")
    upd.turns.append(Turn("user", f"Oh and {p.stale[0]} is still the same, by the way."))
    assert _has(validate([sc]), "restated in/after the update")


def test_catches_filler_mentioning_fact(sc):
    p = _first(sc, "stable")
    filler = next(s for s in sc.sessions if s.kind == "filler")
    filler.turns[0].content += f" Unrelated, but {p.answers[0]}."
    assert _has(validate([sc]), "filler session")


def test_catches_stale_never_stated(sc):
    p = _first(sc, "invalidated")
    p.stale = ["Zanzibar Gym"]
    assert _has(validate([sc]), "never stated in a background session")


def test_catches_root_missing_from_update(sc):
    d = _first(sc, "direct")
    d.answers = ["Atlantis"]
    d.evidence = ["Atlantis"]
    assert _has(validate([sc]), "root value never stated in an update")


def test_catches_bad_dates(sc):
    sc.sessions[1].date = sc.sessions[0].date
    sc.ask_date = "2020-01-01"
    errs = validate([sc])
    assert _has(errs, "not after previous session")
    assert _has(errs, "ask_date")


def test_catches_bad_enums_and_kinds(sc):
    sc.update_style = "sideways"
    sc.probes[1].kind = "maybe"
    sc.sessions.append(Session(id="x", date="2026-12-30", kind="gossip", turns=[Turn("user", "hi")]))
    errs = validate([sc])
    assert _has(errs, "update_style")
    assert _has(errs, "kind 'maybe'")
    assert _has(errs, "kind 'gossip'")


def test_catches_invalidated_without_unknown(sc):
    p = _first(sc, "invalidated")
    p.expects_unknown = False
    assert _has(validate([sc]), "expects_unknown")


def test_catches_missing_answers(sc):
    p = _first(sc, "stable")
    p.answers = []
    assert _has(validate([sc]), "needs >= 1 answer")


def test_catches_duplicate_ids(sc):
    other = copy.deepcopy(sc)
    errs = validate([sc, other])
    assert _has(errs, "scenario id used 2 times")
    assert _has(errs, "probe id used 2 times")


def test_catches_session_layout(sc):
    sc.sessions = [s for s in sc.sessions if s.kind != "update"]
    assert _has(validate([sc]), "update sessions")


def test_catches_stable_colliding_with_change(sc):
    p = _first(sc, "stable")
    p.answers = list(_first(sc, "direct").stale)
    assert _has(validate([sc]), "overlaps changed-fact alias")


def test_catches_missing_hop2_tag(sc):
    sc.probes.append(Probe(id="extra", question="What else?", kind="stable", hop=0, answers=["x"], evidence=["x"],
                           path=["p"]))
    sc.tags = [t for t in sc.tags if t != "hop2"]
    if any(p.hop >= 2 for p in sc.probes):
        assert _has(validate([sc]), "no 'hop2' tag")


@pytest.mark.skipif(not DATA.exists(), reason="dataset not generated")
def test_shipped_dataset_is_valid():
    errs, scenarios = validate_path(DATA)
    assert errs == [], errs[:10]
    assert len(scenarios) >= 300


@pytest.mark.skipif(not (DATA / "handwritten.jsonl").exists(), reason="no handwritten split")
def test_handwritten_split():
    hw = load_scenarios(DATA / "handwritten.jsonl")
    assert len(hw) == 12
    assert all(s.source == "handwritten" for s in hw)
    assert all(any(p.hop >= 2 for p in s.probes) for s in hw)
    assert validate(hw) == []


def _forced_probe(sc):
    return next(p for p in sc.probes if "forced-choice" in p.note)


def test_forced_choice_needs_options(sc):
    p = _forced_probe(sc)
    p.options = []
    assert _has(validate([sc]), "needs >= 2 options")


def test_forced_choice_option_must_be_in_question(sc):
    p = _forced_probe(sc)
    p.options = list(p.options) + ["zeppelin"]
    assert _has(validate([sc]), "does not appear in the question")


def test_forced_choice_needs_exactly_one_gold_option(sc):
    p = _forced_probe(sc)
    p.options = [o for o in p.options if not any(overlaps(o, a) for a in p.answers)] * 2
    assert _has(validate([sc]), "exactly one option")


def test_only_forced_choice_has_options(sc):
    p = next(p for p in sc.probes if "forced-choice" not in p.note)
    p.options = ["a", "b"]
    assert _has(validate([sc]), "only forced-choice probes have options")


def test_catches_ripple_gold_in_update(sc):
    p = _first(sc, "ripple")
    upd = next(s for s in sc.sessions if s.kind == "update")
    upd.turns.append(Turn("assistant", f"By the way, that means {p.answers[0]}."))
    assert _has(validate([sc]), "appear in an update session")


def test_direct_needs_stale_evidence(sc):
    d = _first(sc, "direct")
    d.stale = list(d.stale) + ["Gotham"]
    d.stale_evidence = []
    assert _has(validate([sc]), "needs stale_evidence")


def test_direct_stale_evidence_not_named_in_update(sc):
    d = _first(sc, "direct")
    d.stale_evidence = [d.answers[0]]
    assert _has(validate([sc]), "named in an update")


def test_catches_filler_that_answers_a_stable_question():
    from butterflybench.generate import templates as T

    fillers = dict(T.FILLERS + T.LONG_FILLERS)
    assert set().union(*T.COMPETING_FILLER.values()) <= set(fillers)
    for i in range(20):
        sc, _ = build.build_scenario("relocation_us", "explicit", i, seed=99)
        if any(p.path == ["profile.hobby"] for p in sc.probes):
            break
    assert validate([sc]) == []
    s = next(s for s in sc.sessions if s.kind == "filler")
    s.turns = [Turn("user" if i % 2 == 0 else "assistant", t) for i, t in enumerate(fillers["guitar-chords"])]
    assert _has(validate([sc]), "second answer to a stable-fact question")


def test_day_to_swing_moves_do_not_ask_about_slots_that_still_work():
    slots = ("routine.call_time", "routine.appointment_time")
    moves = set()
    for s in load_scenarios(DATA):
        if s.domain == "schedule_change" and s.update_style != "reversal" and any(p.path[-1] in slots for p in s.probes):
            root = _first(s, "direct")
            moves.add((root.stale[0], root.answers[0]))
    assert ("day shift", "swing shift") not in moves
    assert ("swing shift", "day shift") in moves  # 11am is inside a 9-to-5, so this one has a clear answer
