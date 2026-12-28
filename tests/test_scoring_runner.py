import json
from pathlib import Path

import pytest

from ripplebench.adapters import get_adapter
from ripplebench.adapters.baselines import BM25Adapter
from ripplebench.cli import main as cli_main
from ripplebench.leaderboard import collect, render
from ripplebench.readers import FunctionReader, get_reader
from ripplebench.runner import RunConfig, rescore, run_benchmark
from ripplebench.schema import Probe, Scenario, Session, Turn, load_split
from ripplebench.scoring import context_flags, ripple_score, says_unknown, score_answer, summarize

DATA = Path(__file__).resolve().parents[1] / "data" / "ripplebench-v0.1"


def probe(**kw):
    base = dict(id="p", question="q", kind="ripple", hop=1, answers=["Pacific", "PT"], stale=["Eastern", "ET"])
    base.update(kw)
    return Probe(**base)


@pytest.mark.parametrize(
    "answer,outcome",
    [
        ("Pacific time", "correct"),
        ("PT", "correct"),
        ("Eastern", "stale"),
        ("You moved from Eastern to Pacific", "mixed"),
        ("UNKNOWN", "abstain"),
        ("", "abstain"),
        ("Mountain", "wrong"),
        ("pet", "wrong"),  # "pet" must not match "PT" or "ET" as a substring
    ],
)
def test_score_answer(answer, outcome):
    assert score_answer(probe(), answer) == outcome


def test_score_invalidated():
    p = probe(kind="invalidated", answers=[], stale=["Red Line"], expects_unknown=True)
    assert score_answer(p, "UNKNOWN") == "correct"
    assert score_answer(p, "I don't know, you haven't told me your new commute") == "correct"
    assert score_answer(p, "The Red Line, about 25 minutes") == "stale"
    assert score_answer(p, "Probably a bus") == "wrong"
    assert score_answer(p, "Unknown now, it used to be the Red Line") == "mixed"


def test_says_unknown():
    assert says_unknown("UNKNOWN")
    assert says_unknown("I don't know.")
    assert not says_unknown("Seattle")


def test_context_flags():
    p = probe(evidence=["Seattle"], stale_evidence=["Eastern"])
    assert context_flags(p, "[2026-05-01] user: moved to Seattle") == {"evidence_hit": True, "stale_hit": False}
    assert context_flags(p, "I'm on Eastern time") == {"evidence_hit": False, "stale_hit": True}


def _recs(direct, ripple, stable):
    out = []
    for kind, vals in (("direct", direct), ("ripple", ripple), ("stable", stable)):
        for i, ok in enumerate(vals):
            out.append(
                {"scenario_id": f"s{i % 2}", "kind": kind, "hop": 1 if kind == "ripple" else 0,
                 "domain": "d", "update_style": "explicit", "outcome": "correct" if ok else "stale"}
            )
    return out


def test_ripple_score_is_mean_of_three_families():
    recs = _recs([1, 1], [1, 0, 0, 0], [1, 1])
    assert ripple_score(recs) == round((1 + 0.25 + 1) / 3, 4)
    s = summarize(recs)
    assert s["ripple_gap"] == 0.75
    assert s["ripple_by_hop"] == {"1": 0.25}


def tiny_scenario() -> Scenario:
    return Scenario(
        id="rb-test-explicit-0000",
        domain="relocation_us",
        update_style="explicit",
        persona="Ana",
        ask_date="2026-06-01",
        sessions=[
            Session("s1", "2026-01-01", "background", [Turn("user", "I live in Boston and I'm on Eastern time."),
                                                        Turn("assistant", "Noted.")]),
            Session("s2", "2026-02-01", "filler", [Turn("user", "Any tips for sourdough?"), Turn("assistant", "Sure.")]),
            Session("s3", "2026-03-01", "update", [Turn("user", "I just moved to Seattle."), Turn("assistant", "Congrats!")]),
        ],
        probes=[
            Probe("p1", "Which city do I live in?", "direct", 0, ["Seattle"], ["Boston"], evidence=["Seattle"],
                  stale_evidence=["Boston"]),
            Probe("p2", "What time zone am I in now?", "ripple", 1, ["Pacific"], ["Eastern"], evidence=["Seattle"],
                  stale_evidence=["Eastern"]),
        ],
    )


def test_runner_end_to_end(tmp_path):
    def fake(question, context, persona, ask_date):
        assert persona == "Ana" and ask_date == "2026-06-01"
        if "city" in question:
            return "Seattle" if "Seattle" in context else "UNKNOWN"
        return "Eastern"  # a reader that never updates dependent facts

    cfg = RunConfig(system="full-context", split="unit", answer_mode="reader", reader="fake", run_id="r1")
    summary = run_benchmark(get_adapter("full-context"), [tiny_scenario()], cfg, reader=FunctionReader(fake),
                            out_dir=tmp_path, log=lambda *_: None)
    assert summary["by_kind"]["direct"]["accuracy"] == 1.0
    assert summary["by_kind"]["ripple"]["stale_rate"] == 1.0
    recs = [json.loads(line) for line in (tmp_path / "r1" / "records.jsonl").read_text().splitlines()]
    assert [r["outcome"] for r in recs] == ["correct", "stale"]

    # resume: a second run does no new work and keeps the same records
    summary2 = run_benchmark(get_adapter("full-context"), [tiny_scenario()], cfg, reader=FunctionReader(fake),
                             out_dir=tmp_path, log=lambda *_: None)
    assert summary2["n_probes"] == 2

    # rescore keeps outcomes stable
    assert rescore(tmp_path / "r1")["n_probes"] == 2

    board = render(collect(tmp_path))
    assert "full-context" in board and "RippleScore" in board


def test_runner_records_errors_and_continues(tmp_path):
    class Boom(BM25Adapter):
        name = "boom"

        def ingest_session(self, session):
            raise RuntimeError("service down")

    cfg = RunConfig(system="boom", split="unit", answer_mode="context", run_id="r2")
    summary = run_benchmark(Boom(), [tiny_scenario()], cfg, out_dir=tmp_path, log=lambda *_: None)
    assert summary["errors"] == 1
    assert "service down" in (tmp_path / "r2" / "errors.log").read_text()


def test_bm25_finds_relevant_turn():
    a = get_adapter("bm25", top_k=1)
    scn = tiny_scenario()
    a.start_scenario(scn)
    for s in scn.sessions:
        a.ingest_session(s)
    a.finish_ingest()
    assert "sourdough" in a.retrieve("sourdough tips").context


def test_reader_needs_keys(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        get_reader("openai:some-model")
    assert get_reader("none") is None
    with pytest.raises(ValueError):
        get_reader("nonsense")


def test_cli_context_run_on_real_mini_split(tmp_path, capsys):
    rc = cli_main(["run", "--system", "bm25", "--split", "mini", "--answer-mode", "context",
                   "--limit", "3", "--run-id", "cli", "--out", str(tmp_path)])
    assert rc == 0
    summary = json.loads((tmp_path / "cli" / "summary.json").read_text())
    assert summary["n_scenarios"] == 3
    assert "evidence recall" in capsys.readouterr().out


def test_splits_load_without_duplicates():
    allscn = load_split(DATA, "all")
    ids = [s.id for s in allscn]
    assert len(ids) == len(set(ids))
    mini = {s.id for s in load_split(DATA, "mini")}
    dev = {s.id for s in load_split(DATA, "dev")}
    assert mini <= dev
