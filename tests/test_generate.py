"""Tests for the ButterflyBench dataset generator."""

from __future__ import annotations

import json

import pytest

from butterflybench.generate import build, world
from butterflybench.generate.domains import DOMAINS
from butterflybench.schema import UPDATE_STYLES, Scenario, load_scenarios
from butterflybench.validate import contains_any, validate, validate_path


@pytest.fixture(scope="module")
def small():
    scenarios, _ = build.generate(seed=7, per_cell=3)
    return scenarios


def _dump(scenarios):
    return [json.dumps(s.to_dict(), sort_keys=True) for s in scenarios]


def test_world_tables_sane():
    assert world.sanity() == []


def test_deterministic_for_seed(small):
    again, _ = build.generate(seed=7, per_cell=3)
    assert _dump(small) == _dump(again)


def test_different_seed_differs(small):
    other, _ = build.generate(seed=8, per_cell=3)
    assert _dump(small) != _dump(other)


def test_generated_data_validates(small):
    assert validate(small) == []


def test_covers_every_domain_and_style(small):
    cells = {(s.domain, s.update_style) for s in small}
    assert cells == {(d, st) for d in DOMAINS for st in UPDATE_STYLES}
    assert len(DOMAINS) >= 6


def test_round_trip_through_dict(small):
    for s in small:
        assert Scenario.from_dict(json.loads(json.dumps(s.to_dict()))).to_dict() == s.to_dict()


def test_probe_mix(small):
    for s in small:
        kinds = [p.kind for p in s.probes]
        assert kinds.count("direct") == 1
        assert kinds.count("ripple") >= 2
        assert kinds.count("stable") >= 2
        if s.update_style == "reversal":
            assert "invalidated" not in kinds
        else:
            assert kinds.count("invalidated") >= 1
        assert 6 <= len(s.probes) <= 12


def test_update_never_restates_dependents(small):
    for s in small:
        update_text = " ".join(t.content for se in s.sessions if se.kind == "update" for t in se.turns)
        for p in s.probes:
            if p.kind in ("ripple", "invalidated"):
                assert not contains_any(update_text, p.stale), (s.id, p.id)


def test_chain_stale_has_both_old_roots(small):
    for s in small:
        if s.update_style == "chain":
            direct = next(p for p in s.probes if p.kind == "direct")
            mentioned = [se for se in s.sessions if se.kind == "update"]
            assert len(mentioned) == 2
            assert len(direct.stale) >= 2


def test_reversal_gold_is_original(small):
    for s in small:
        if s.update_style != "reversal":
            continue
        direct = next(p for p in s.probes if p.kind == "direct")
        first_bg = next(se for se in s.sessions if se.kind == "background")
        bg_text = " ".join(t.content for se in s.sessions if se.kind == "background" for t in se.turns)
        assert contains_any(bg_text, direct.answers), s.id
        assert first_bg is s.sessions[0]


def test_hand_checked_facts():
    us = world.US_CITIES
    assert us["Seattle"].tz == "US/Pacific" and not us["Seattle"].wage_tax
    assert us["Boston"].tz == "US/Eastern" and us["Boston"].wage_tax
    assert us["Austin"].state == "Texas" and not us["Austin"].wage_tax
    c = world.COUNTRIES
    assert c["UK"].drives_on == "left" and c["Japan"].drives_on == "left" and c["Germany"].drives_on == "right"
    assert world.emergency_ok(c["UK"], c["Germany"])
    assert not world.emergency_ok(c["Germany"], c["UK"])  # 112 also works in the UK
    assert not world.emergency_ok(c["Germany"], c["Australia"])  # 112 also works in Australia
    assert world.COMPANIES["Nintendo"].hq_country == "Japan"


def test_split(small):
    dev, test, mini = build.split(small, seed=7)
    ids = [s.id for s in dev + test]
    assert sorted(ids) == sorted(s.id for s in small)
    assert len(set(ids)) == len(ids)
    assert {s.id for s in mini} <= {s.id for s in dev}
    assert len(mini) == len(DOMAINS) * len(UPDATE_STYLES)


def test_cli_writes_valid_dataset(tmp_path):
    rc = build.main(["--seed", "11", "--per-cell", "2", "--out", str(tmp_path)])
    assert rc == 0
    for name in ("dev.jsonl", "test.jsonl", "mini.jsonl"):
        assert (tmp_path / name).exists()
    # validate_path wants the handwritten split too; an empty file is fine here
    (tmp_path / "handwritten.jsonl").write_text("")
    errs, scenarios = validate_path(tmp_path)
    assert errs == []
    assert len(scenarios) == len(DOMAINS) * len(UPDATE_STYLES) * 2
    assert len(load_scenarios(tmp_path / "mini.jsonl")) == len(DOMAINS) * len(UPDATE_STYLES)


def _forced(p):
    return "forced-choice" in p.note


def test_forced_choice_options(small):
    n = 0
    for s in small:
        for p in s.probes:
            if _forced(p):
                n += 1
                assert len(p.options) >= 2, p.id
                gold = [o for o in p.options if contains_any(o, p.answers) or contains_any(" ".join(p.answers), [o])]
                assert len(gold) == 1, (p.id, p.options, p.answers)
                assert all(contains_any(p.question, [o]) for o in p.options), (p.id, p.question, p.options)
            else:
                assert p.options == [], p.id
    assert n > 0


def test_sisters_have_female_names(small):
    from butterflybench.generate import templates as T

    for s in small:
        for p in s.probes:
            if p.path == ["profile.sister"]:
                assert p.answers[0] in T.FEMALE_NAMES, (p.id, p.answers)


def test_no_probe_about_a_thing_the_user_got_rid_of(small):
    # After "I sold my car" the right answer about the insurer is "you have no car", not "unknown".
    for s in small:
        for p in s.probes:
            if p.path[-1] in ("car.insurer", "car.mechanic", "commute.stop"):
                assert s.update_style == "reversal" and p.kind == "stable", p.id


def test_workout_probe_only_when_new_shift_rules_it_out(small):
    for s in small:
        for p in s.probes:
            if p.path[-1] == "routine.workout" and s.update_style != "reversal":
                old = next(t[5:] for t in s.tags if t.startswith("from:"))
                new = next(t[3:] for t in s.tags if t.startswith("to:"))
                assert new in world.SHIFTS[old].workout_clashes, p.id


def test_questions_are_in_the_users_voice(small):
    import re

    third_party = re.compile(r"\b(for you|get you|set you|your)\b|\bshould they\b", re.I)
    for s in small:
        for p in s.probes:
            assert not third_party.search(p.question), (p.id, p.question)


def test_direct_probes_carry_stale_evidence(small):
    for s in small:
        d = next(p for p in s.probes if p.kind == "direct")
        upd = " ".join(t.content for se in s.sessions if se.kind == "update" for t in se.turns)
        assert set(d.stale_evidence) <= set(d.stale), d.id
        assert not contains_any(upd, d.stale_evidence), d.id
        unnamed = [a for a in d.stale if not contains_any(upd, [a])]
        assert bool(d.stale_evidence) == bool(unnamed), d.id


def test_time_aliases_cover_common_forms():
    from butterflybench.matching import contains

    a = world.time_aliases(7, 30, "pm")
    for said in ("7:30pm", "7:30 pm", "7.30pm", "7:30 p.m.", "19:30", "The 7:30 slot"):
        assert any(contains(said, x) for x in a), said
    b = world.time_aliases(11, 0, "am")
    for said in ("11am", "11 am", "11:00am", "11:00 am", "11 a.m.", "eleven, so 11 o'clock"):
        assert any(contains(said, x) for x in b), said
    assert not any(contains("11pm", x) for x in b)


def test_alias_additions():
    from butterflybench.matching import contains_any as ca

    assert ca("By car", world.TRANSPORT_MODES["car"])
    assert "car" not in world.mode_stale_aliases("car")
    assert ca("The U.S.", world.COUNTRY_ALIASES_FOR_HQ["United States"])
    assert ca("Australian Eastern Time", world.TIME_ZONES["Australia/Sydney"].aliases)
    assert ca("London time", world.TIME_ZONES["Europe/London"].aliases)
    assert ca("Days (9–5)", world.SHIFTS["day"].aliases)
    assert ca("The 2–10pm shift", world.SHIFTS["swing"].aliases)
    assert ca("No restrictions", world.DIETS["omnivore"])
    assert not ca("Samsung", world.INDUSTRIES["electronics"])
