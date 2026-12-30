import json
from dataclasses import replace
from pathlib import Path

import pytest

from butterflybench.adapters import OutOfCredits, get_adapter
from butterflybench.adapters.baselines import BM25Adapter
from butterflybench.cli import main as cli_main
from butterflybench.leaderboard import build_board, collect, render
from butterflybench.readers import FunctionReader, get_reader
from butterflybench.runner import RunConfig, load_records, publish, reanswer, rescore, run_benchmark
from butterflybench.schema import SCHEMA_VERSION, Probe, Scenario, Session, Turn, load_split
from butterflybench.scoring import (
    ScenarioTotals,
    bootstrap_ci,
    butterfly_score,
    context_flags,
    credit,
    paired_difference,
    says_unknown,
    score_answer,
    summarize,
)

DATA = Path(__file__).resolve().parents[1] / "data" / "butterflybench-v0.3"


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
        ("", "blank"),  # the reader failed; the memory is not to blame
        ("  ", "blank"),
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


def _rev(*vals, scenario="s1"):
    return [{"scenario_id": scenario, "kind": "stable", "hop": 1, "domain": "d", "update_style": "reversal",
             "outcome": "correct" if ok else "stale"} for ok in vals]


def test_butterfly_score_is_the_mean_of_five_families():
    recs = _recs(direct=[1, 1], ripple=[1, 0, 0, 0], invalidated=[1, 1], stable=[1, 1]) + _rev(1, 0)
    assert butterfly_score(recs) == round((1 + 0.25 + 1 + 1 + 0.5) / 5, 4)
    s = summarize(recs)
    assert s["ripple_gap"] == 0.75
    assert s["ripple_by_hop"] == {"1": 0.25}
    assert s["family_scores"]["ripple"] == 0.25


def test_a_zero_family_costs_a_fifth_not_everything():
    recs = _recs(direct=[1], ripple=[0, 0], invalidated=[1], stable=[1]) + _rev(1)
    assert butterfly_score(recs) == 0.8


def test_no_score_when_a_family_is_missing():
    assert butterfly_score(_recs(direct=[1], ripple=[1], invalidated=[1], stable=[1])) is None
    assert summarize(_recs(direct=[1], ripple=[1]))["butterfly_score"] is None


def test_declining_to_pick_costs_nothing():
    two = {"n_options": 2}
    assert credit({**two, "outcome": "correct"}) == 1.0
    assert credit({**two, "outcome": "stale"}) == credit({**two, "outcome": "wrong"}) == -1.0
    assert credit({"n_options": 3, "outcome": "stale"}) == -0.5
    assert credit({**two, "outcome": "abstain"}) == credit({**two, "outcome": "blank"}) == 0.0
    assert credit({"n_options": 0, "outcome": "stale"}) == 0.0


def _run(n, ripple_ok, prefix="s"):
    """n scenarios, a quarter of them reversals, with every family present."""
    out = []
    for i in range(n):
        sid = f"{prefix}{i:02d}"
        rev = i % 4 == 0
        rows = [("direct", 0, True), ("stable", 0, True), ("invalidated", 1, True), ("ripple", 1, ripple_ok(i))]
        for kind, hop, ok in rows:
            if rev and kind == "invalidated":
                continue
            out.append({"scenario_id": sid, "kind": kind, "hop": hop, "domain": "d",
                        "update_style": "reversal" if rev else "explicit", "outcome": "correct" if ok else "stale"})
    return out


def test_every_resample_contains_every_family():
    # One reversal scenario in eight: resampling without strata would often lose it.
    recs = _run(8, lambda i: i != 4)
    t = ScenarioTotals(recs)
    assert all(t.score(ids) is not None for ids in t.resamples(300, seed=1))
    lo, hi = bootstrap_ci(recs, iters=300)
    assert 0.5 < lo <= butterfly_score(recs) <= hi <= 1.0


def test_paired_difference_separates_only_clear_gaps():
    good, same, bad = _run(40, lambda i: True), _run(40, lambda i: i != 3), _run(40, lambda i: i % 3 == 0)
    d = paired_difference(good, bad, iters=300)
    assert d["difference"] > 0 and d["separable"] and d["n_scenarios"] == 40
    assert paired_difference(bad, good, iters=300)["difference"] == -d["difference"]
    assert not paired_difference(good, same, iters=300)["separable"]
    assert paired_difference(good, _run(40, lambda i: True, prefix="other")) is None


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


def test_fixed_rules_have_known_scores():
    from butterflybench.floors import floors

    f = floors(load_split(DATA, "all"))
    assert f["oracle (sanity check)"] == 1.0
    assert f["always-unknown"] == 0.2  # only the "now unknown" family
    assert f["root-only"] == 0.6  # recalls everything it was told, works out nothing
    assert f["always-unknown"] < f["never-update"] < f["root-only"] < f["cautious-guesser"] < 0.75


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

    board = render(build_board(collect(tmp_path)))
    assert "Full conversation" in board and "ButterflyScore" in board


def test_runner_records_errors_and_continues(tmp_path):
    class Boom(BM25Adapter):
        name = "boom"

        def ingest_session(self, session):
            raise RuntimeError("service down")

    cfg = RunConfig(system="boom", split="unit", answer_mode="context", run_id="r2")
    summary = run_benchmark(Boom(), [tiny_scenario()], cfg, out_dir=tmp_path, log=lambda *_: None)
    assert summary["errors"] == 1  # one scenario, counted once however often it is tried
    assert "service down" in (tmp_path / "r2" / "errors.log").read_text()


def test_a_run_stops_when_a_products_credits_are_gone_and_carries_on(tmp_path):
    class Paid(BM25Adapter):
        """A hosted product whose account runs dry after ``left`` sessions."""

        def __init__(self, left):
            super().__init__()
            self.left, self.usage = left, {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}

        def ingest_session(self, session):
            if not self.left:
                raise OutOfCredits("Paid has no credits left")
            self.left -= 1
            self.usage["calls"] += 1
            super().ingest_session(session)

    stories = load_split(DATA, "mini")[:3]
    one = len(stories[0].sessions)
    config = RunConfig(system="bm25", split="mini", answer_mode="context", run_id="r")
    first = run_benchmark(Paid(one + 1), stories, config, out_dir=tmp_path, log=lambda m: None)
    assert first["stopped"] == "Paid has no credits left"
    assert (first["n_scenarios"], first["errors"]) == (1, 2)
    second = run_benchmark(Paid(1000), stories, config, out_dir=tmp_path, log=lambda m: None)
    assert (second["stopped"], second["n_scenarios"], second["errors"]) == (None, 3, 0)
    # The dropped story's one session counts too.
    assert second["adapter_usage"]["calls"] == sum(len(s.sessions) for s in stories) + 1


def test_a_limit_needs_a_product_that_reports_its_cost(tmp_path):
    adapter = BM25Adapter()
    adapter.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    config = RunConfig(system="zep", split="mini", answer_mode="context", max_cost_usd=1)
    with pytest.raises(ValueError, match="doesn't report what its LLM calls cost"):
        run_benchmark(adapter, load_split(DATA, "mini")[:1], config, out_dir=tmp_path)


def test_a_failed_scenario_is_tried_again(tmp_path):
    class Flaky(BM25Adapter):
        name = "flaky"
        calls = 0

        def finish_ingest(self):
            Flaky.calls += 1
            if Flaky.calls == 1:
                raise RuntimeError("rate limited")
            super().finish_ingest()

    cfg = RunConfig(system="flaky", split="unit", answer_mode="context", run_id="r3")
    summary = run_benchmark(Flaky(), [tiny_scenario()], cfg, out_dir=tmp_path, log=lambda *_: None)
    assert summary["errors"] == 0 and summary["n_scenarios"] == 1
    assert len(load_records(tmp_path / "r3" / "records.jsonl")) == 2


def _answered_run(tmp_path, run_id, answer, name="fake"):
    cfg = RunConfig(system="full-context", split="unit", answer_mode="reader", reader=name, run_id=run_id)
    return run_benchmark(get_adapter("full-context"), [tiny_scenario()], cfg, reader=FunctionReader(answer, name),
                         out_dir=tmp_path, log=lambda *_: None)


def test_reanswer_uses_the_saved_memory(tmp_path):
    first = _answered_run(tmp_path, "a", lambda q, c, p, d: "Seattle" if "city" in q else "")
    assert first["blank_answers"] == 1 and first["outcomes"] == {"blank": 1, "correct": 1}

    seen = []

    def better(q, context, persona, ask_date):
        seen.append((q, persona, ask_date))
        return "Pacific" if "moved to Seattle" in context else "UNKNOWN"

    filled = reanswer(tmp_path / "a", FunctionReader(better, "fake"), tmp_path / "b", blanks_only=True)
    assert seen == [("What time zone am I in now?", "Ana", "2026-06-01")]
    assert filled["blank_answers"] == 0 and filled["outcomes"] == {"correct": 2}
    assert filled["run_id"] == "b" and filled["reanswered_from"] == "a" and filled["system"] == "full-context"
    assert load_records(tmp_path / "a" / "records.jsonl")[1]["outcome"] == "blank"  # the first run is untouched

    # another reader may answer everything, but not fill another reader's blanks
    assert reanswer(tmp_path / "a", FunctionReader(better, "other"), tmp_path / "c")["reader"] == "other"
    with pytest.raises(ValueError, match="own reader"):
        reanswer(tmp_path / "a", FunctionReader(better, "other"), tmp_path / "d", blanks_only=True)


def test_publish_keeps_answers_that_can_be_rescored(tmp_path):
    _answered_run(tmp_path / "results", "a", lambda *a: "Seattle")
    dest = publish(tmp_path / "results" / "a", tmp_path / "runs")
    saved = load_records(dest / "answers.jsonl")
    assert len(saved) == 2 and all("context" not in r and r["answer"] == "Seattle" for r in saved)
    before = json.loads((dest / "summary.json").read_text())
    after = rescore(dest)
    assert after["outcomes"] == before["outcomes"]
    assert (after["system"], after["reader"], after["dataset_version"]) == ("full-context", "fake", SCHEMA_VERSION)


def test_records_keep_what_the_reader_saw(tmp_path):
    _answered_run(tmp_path, "a", lambda *a: "Seattle")
    r = load_records(tmp_path / "a" / "records.jsonl")[0]
    assert len(r["context"]) == r["context_chars"] and "moved to Seattle" in r["context"]
    assert r["history_chars"] > 0 and (r["persona"], r["ask_date"]) == ("Ana", "2026-06-01")


def test_bm25_finds_relevant_turn():
    a = get_adapter("bm25", top_k=1)
    scn = tiny_scenario()
    a.start_scenario(scn)
    for s in scn.sessions:
        a.ingest_session(s)
    a.finish_ingest()
    assert "sourdough" in a.retrieve("sourdough tips").context


def test_vector_returns_the_closest_sessions_that_fit():
    from butterflybench.adapters.baselines import MAX_CONTEXT_CHARS

    class Counts:
        """Texts as counts of three words, so closeness is easy to see."""
        def embed(self, texts):
            return [[float(t.count(w)) for w in ("gym", "desk", "rent")] for t in texts]

    a = get_adapter("vector", embedder=Counts())
    a.setup()
    scenario = load_split(DATA, "mini")[0]
    a.start_scenario(scenario)
    session = scenario.sessions[0]
    long = "x" * (MAX_CONTEXT_CHARS // 2)
    for word in ("gym", "desk", "gym", "rent"):
        a.ingest_session(replace(session, turns=[replace(session.turns[0], content=f"{word} {long}"[:MAX_CONTEXT_CHARS // 2 - 100])]))
    r = a.retrieve("Which gym do I go to?")
    assert len(r.items) == 2 and all("gym" in item for item in r.items)
    assert len(r.context) <= MAX_CONTEXT_CHARS


def test_baselines_fill_the_memory_budget():
    from butterflybench.adapters.baselines import MAX_CONTEXT_CHARS
    from butterflybench.runner import CHARS_PER_TOKEN, MEMORY_BUDGET

    assert MAX_CONTEXT_CHARS == MEMORY_BUDGET * CHARS_PER_TOKEN
    a = get_adapter("recency")
    scn = load_split(DATA, "long")[0]
    a.start_scenario(scn)
    for s in scn.sessions:
        a.ingest_session(s)
    res = a.retrieve("anything")
    assert 0.8 * MAX_CONTEXT_CHARS < len(res.context) <= MAX_CONTEXT_CHARS
    assert res.items == a.lines[-len(res.items):]


def _openrouter(monkeypatch, replies):
    """An OpenRouter reader whose HTTP calls return ``replies`` in turn."""
    from butterflybench import readers

    for k in ("BUTTERFLYBENCH_READER_MAX_TOKENS", "BUTTERFLYBENCH_READER_PROVIDER", "BUTTERFLYBENCH_READER_REASONING"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    sent, queue = [], list(replies)

    def post(url, payload, headers, **_):
        sent.append(payload)
        out = queue.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    monkeypatch.setattr(readers, "_post_json", post)
    return get_reader("openrouter:some/model"), sent


def _reply(text, finish="stop", host="HostA"):
    return {"choices": [{"message": {"content": text}, "finish_reason": finish}], "provider": host,
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def test_reader_asks_again_when_the_answer_is_empty(monkeypatch):
    r, sent = _openrouter(monkeypatch, [_reply("", "length"), {"error": {"message": "overloaded"}}, _reply("Pacific", host="HostB")])
    assert r.answer("q", "ctx", "Ana", "2026-06-01") == "Pacific"
    limits = [p["max_completion_tokens"] for p in sent]
    assert limits == [4096, 8192, 16384]
    assert r.finish_reason == "stop" and r.providers == {"HostA": 1, "HostB": 1}
    assert r.usage["calls"] == 3


def test_reader_gives_up_with_a_blank_not_a_guess(monkeypatch):
    r, sent = _openrouter(monkeypatch, [_reply(None, "length")] * 3)
    assert r.answer("q", "ctx", "Ana", "2026-06-01") == "" and len(sent) == 3
    assert r.finish_reason == "length"


def test_reader_drops_settings_a_model_rejects(monkeypatch):
    r, sent = _openrouter(monkeypatch, [RuntimeError("reader HTTP 400: temperature not supported"), _reply("a"), _reply("b")])
    assert r.answer("q", "", "Ana", "2026-06-01") == "a" and r.answer("q", "", "Ana", "2026-06-01") == "b"
    assert ["temperature" in p for p in sent] == [True, False, False]


def test_reader_host_and_reasoning_can_be_pinned(monkeypatch):
    r, sent = _openrouter(monkeypatch, [_reply("a")])
    monkeypatch.setenv("BUTTERFLYBENCH_READER_PROVIDER", "HostA, HostB")
    monkeypatch.setenv("BUTTERFLYBENCH_READER_REASONING", "low")
    r.answer("q", "", "Ana", "2026-06-01")
    assert sent[0]["provider"] == {"order": ["HostA", "HostB"], "allow_fallbacks": False}
    assert sent[0]["reasoning"] == {"effort": "low"}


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
    from butterflybench.adapters.cognee_adapter import CogneeAdapter, configure_openrouter_env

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


def test_merge_refuses_unfinished_shards(tmp_path, capsys):
    (tmp_path / "s1").mkdir()
    assert cli_main(["merge", str(tmp_path / "s1"), "--out", str(tmp_path / "all")]) == 2
    assert "unfinished run(s)" in capsys.readouterr().err and not (tmp_path / "all").exists()


def test_cognee_usage_callback_counts_tokens():
    from types import SimpleNamespace

    from butterflybench.adapters.cognee_adapter import CogneeAdapter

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
    from butterflybench.runner import tag_summary

    s = tag_summary({"system": "full-context", "adapter_options": {}})
    assert s["category"] == "method" and s["ceiling"] is True and s["is_ceiling"] is True
    s = tag_summary({"system": "cognee", "adapter_options": {}})
    assert s["category"] == "branded" and s["deployment"] == "self-hosted" and s["ceiling"] is False
    s = tag_summary({"system": "zep", "adapter_options": {}})
    assert s["deployment"] == "hosted"
