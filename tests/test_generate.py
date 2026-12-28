"""Tests for the RippleBench dataset generator."""

from __future__ import annotations

import json

import pytest

from ripplebench.generate import build, world
from ripplebench.generate.domains import DOMAINS
from ripplebench.schema import UPDATE_STYLES, Scenario, load_scenarios
from ripplebench.validate import contains_any, validate, validate_path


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
