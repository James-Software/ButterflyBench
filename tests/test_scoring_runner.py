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
        ("You moved from Eastern to Pacific", "correct"),
        ("Pacific now, no longer Eastern", "correct"),
        ("Pacific (you used to be on Eastern)", "correct"),
        ("Eastern or maybe Pacific", "mixed"),
        ("Not sure, probably Eastern", "stale"),
        ("PT (UTC-8)", "correct"),
        ("UNKNOWN", "abstain"),
        ("", "abstain"),
        ("Mountain", "wrong"),
        ("pet", "wrong"),  # "pet" must not match "PT" or "ET" as a substring
    ],
)
def test_score_answer(answer, outcome):
    assert score_answer(probe(), answer) == outcome


def test_score_invalidated():
    p = probe(kind="invalidated", answers=[], stale=["Red Line", "25 minutes", "25 min"], expects_unknown=True)
    assert score_answer(p, "UNKNOWN") == "correct"
    assert score_answer(p, "I don't know, you haven't told me your new commute") == "correct"
    assert score_answer(p, "You haven't mentioned it since the move.") == "correct"
    assert score_answer(p, "No idea.") == "correct"
    assert score_answer(p, "That no longer applies since you moved") == "correct"
    assert score_answer(p, "The Red Line, about 25 minutes") == "stale"
    assert score_answer(p, "Not sure, maybe 25 min") == "mixed"
    assert score_answer(p, "Probably a bus") == "wrong"
    assert score_answer(p, "Unknown now, it used to be the Red Line") == "correct"


def test_forced_choice_rejection_is_not_stale():
    p = probe(answers=["not taxed", "no state income tax"], stale=["set aside"], options=["set aside", "not taxed"])
    assert score_answer(p, "Not taxed, so no need to set aside anything") == "correct"
    q = probe(answers=["right"], stale=["left"], options=["left", "right"])
    assert score_answer(q, "Keep right (not left like before)") == "correct"


def test_says_unknown():
    assert says_unknown("UNKNOWN")
    assert says_unknown("I don't know.")
    assert not says_unknown("Seattle")


def test_context_flags():
    p = probe(evidence=["Seattle"], stale_evidence=["Eastern"])
    assert context_flags(p, "[2026-05-01] user: moved to Seattle") == {"evidence_hit": True, "stale_hit": False}
    assert context_flags(p, "I'm on Eastern time") == {"evidence_hit": False, "stale_hit": True}


def _recs(**families):
    out = []
    for kind, vals in families.items():
        for i, ok in enumerate(vals):
            out.append(
                {"scenario_id": f"s{i % 2}", "kind": kind, "hop": 0 if kind in ("direct", "stable") else 1,
                 "domain": "d", "update_style": "explicit", "outcome": "correct" if ok else "stale"}
            )
    return out


def test_ripple_score_is_harmonic_mean_of_families():
    recs = _recs(direct=[1, 1], ripple=[1, 0, 0, 0], invalidated=[1, 1], stable=[1, 1])
    hm = round(4 / (1 + 4 + 1 + 1), 4)
    assert ripple_score(recs) == hm
    s = summarize(recs)
    assert s["ripple_gap"] == 0.75
    assert s["ripple_by_hop"] == {"1": 0.25}
    assert s["family_scores"]["ripple"] == 0.25


def test_a_zero_family_zeroes_the_score():
    assert ripple_score(_recs(direct=[1], ripple=[0, 0], stable=[1])) == 0.0


def test_forced_choice_guessing_is_corrected():
    recs = _recs(direct=[1], ripple=[1, 0], stable=[1])
    for r in recs:
        if r["kind"] == "ripple":
            r["n_options"] = 2
    # one right, one wrong on 2-way choices: exactly chance, so 0
    assert summarize(recs)["family_scores"]["ripple"] == 0.0


def test_reversal_dependents_form_their_own_family():
    recs = _recs(direct=[1], ripple=[1], stable=[1])
    recs.append({"scenario_id": "s9", "kind": "stable", "hop": 1, "domain": "d", "update_style": "reversal",
                 "outcome": "stale"})
    assert "reversal" in summarize(recs)["family_scores"]


def test_trivial_strategies_score_zero():
    from ripplebench.floors import floors

    f = floors(load_split(DATA, "all"))
    assert f["oracle (sanity check)"] == 1.0
    for name in ("always-unknown", "never-update", "root-only", "cautious-guesser"):
        assert f[name] < 0.05, (name, f[name])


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
    assert "Full conversation" in board and "RippleScore" in board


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


def test_openrouter_reader(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        get_reader("openrouter:openai/gpt-5-mini")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    r = get_reader("openrouter:openai/gpt-5-mini")
    assert r.base == "https://openrouter.ai/api/v1" and r.model == "openai/gpt-5-mini"
    assert r.name == "openrouter:openai/gpt-5-mini"


def test_cognee_openrouter_env():
    from ripplebench.adapters.cognee_adapter import CogneeAdapter, configure_openrouter_env

    env = {"OPENROUTER_API_KEY": "sk-or-test"}
    configure_openrouter_env("google/gemini-2.5-flash", env)
    assert env["LLM_PROVIDER"] == "custom"
    assert env["LLM_MODEL"] == "openrouter/google/gemini-2.5-flash"
    assert env["LLM_ENDPOINT"] == "https://openrouter.ai/api/v1"
    assert env["LLM_API_KEY"] == "sk-or-test"
    assert env["EMBEDDING_PROVIDER"] == "fastembed"
    assert CogneeAdapter(llm="openrouter:x/y").required_env == ("OPENROUTER_API_KEY",)
    with pytest.raises(ValueError):
        CogneeAdapter(llm="openai:gpt")


def test_reader_usage_is_summed():
    r = FunctionReader(lambda *a: "x")
    r._add_usage(100, 5)
    r._add_usage(50, None)
    assert r.usage == {"prompt_tokens": 150, "completion_tokens": 5, "calls": 2}


def test_shards_partition_and_merge(tmp_path):
    for i in (1, 2):
        rc = cli_main(["run", "--system", "bm25", "--split", "mini", "--answer-mode", "context",
                       "--shard", f"{i}/2", "--run-id", f"s{i}", "--out", str(tmp_path)])
        assert rc == 0
    a = {json.loads(x)["scenario_id"] for x in (tmp_path / "s1" / "records.jsonl").read_text().splitlines()}
    b = {json.loads(x)["scenario_id"] for x in (tmp_path / "s2" / "records.jsonl").read_text().splitlines()}
    assert a and b and not (a & b) and len(a | b) == 24
    assert cli_main(["merge", str(tmp_path / "s1"), str(tmp_path / "s2"), "--out", str(tmp_path / "all")]) == 0
    merged = json.loads((tmp_path / "all" / "summary.json").read_text())
    assert merged["n_scenarios"] == 24 and merged["system"] == "bm25"


def test_cognee_usage_callback_counts_tokens():
    from types import SimpleNamespace

    from ripplebench.adapters.cognee_adapter import CogneeAdapter

    a = CogneeAdapter(pipeline="chunks")
    a.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "cost_usd": 0.0}
    a._track_llm_usage()
    cb = getattr(a, "_usage_callbacks", {}).get("success_callback")
    if cb is None:  # litellm not installed here
        return
    cb({"response_cost": 0.5}, SimpleNamespace(usage={"prompt_tokens": 7, "completion_tokens": 3}), None, None)
    assert a.usage == {"prompt_tokens": 7, "completion_tokens": 3, "calls": 1, "cost_usd": 0.5}
    a.teardown()


def test_tag_summary_marks_category_and_ceiling():
    from ripplebench.runner import tag_summary

    s = tag_summary({"system": "full-context", "adapter_options": {}})
    assert s["category"] == "method" and s["ceiling"] is True and s["is_ceiling"] is True
    s = tag_summary({"system": "cognee", "adapter_options": {}})
    assert s["category"] == "branded" and s["deployment"] == "self-hosted" and s["ceiling"] is False
    s = tag_summary({"system": "zep", "adapter_options": {}})
    assert s["deployment"] == "hosted"
