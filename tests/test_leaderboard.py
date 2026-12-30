"""Tests for the ranking rules, and that the committed leaderboard matches the runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from butterflybench.cli import main as cli_main
from butterflybench.floors import oracle, records_for, root_only
from butterflybench.leaderboard import MEMORY_HOST, MEMORY_LLM, board_json, build_board, collect, final_ranking, render
from butterflybench.runner import _write_records, tag_summary
from butterflybench.schema import DEFAULT_DATA, SCHEMA_VERSION, load_split
from butterflybench.scoring import summarize

ROOT = Path(__file__).resolve().parents[1]

SESSIONS = sum(len(s.sessions) for s in load_split(DEFAULT_DATA, "long"))
QUESTIONS = sum(len(s.probes) for s in load_split(DEFAULT_DATA, "long"))


def _ran(**over):
    return {"versions": {"product": "1.0"}, "llm": MEMORY_LLM, "llm_host": MEMORY_HOST, "method": "m1", **over}


def _publish(runs, system, split, strategy, run_id=None, keep=None, **over):
    """A published run whose answers follow one of the fixed rules."""
    scns = load_split(DEFAULT_DATA, split)[:keep]
    recs = records_for(scns, strategy)
    d = runs / (run_id or f"{system}-{split}")
    d.mkdir(parents=True)
    for r in recs:
        r |= {"context_chars": 2000, "history_chars": 10000, "retrieve_s": 0.5, "ingest_s": 12.0}
    _write_records(d / "answers.jsonl", recs)
    s = {**summarize(recs), "system": system, "split": split, "answer_mode": "reader", "reader": "fake:model",
         "run_id": d.name, "errors": 0, "dataset_version": SCHEMA_VERSION, "provenance": _ran(), "context_budget": 1000 if split == "long" else None,
         "adapter_options": {}, "finished_at": "2026-01-01T00:00:00+00:00", **over}
    (d / "summary.json").write_text(json.dumps(tag_summary(s)))
    return d


def _mostly(p_wrong_every):
    """The oracle, except that every n-th scenario is answered by the root-only rule."""
    ids = [s.id for s in load_split(DEFAULT_DATA, "long")]
    bad = set(ids[::p_wrong_every])
    return lambda scn, p: (root_only if scn.id in bad else oracle)(scn, p)


def test_products_are_compared_with_plain_search(tmp_path):
    _publish(tmp_path, "mem0-oss", "long", _mostly(36))
    _publish(tmp_path, "graphiti", "long", root_only)
    _publish(tmp_path, "vector", "long", _mostly(24))
    board = build_board(collect(tmp_path))
    (track,) = board["tracks"]
    assert [e["system"] for e in track["products"]] == ["mem0-oss", "graphiti"]  # plain search is never ranked
    assert [(p["a"], p["separable"], p["difference"] > 0) for p in track["against_search"]] == [
        ("Mem0", False, True), ("Graphiti", True, False)]
    assert "| Graphiti − Search by meaning (embeddings) |" in render(board)


def test_products_the_data_cannot_separate_share_a_rank(tmp_path):
    _publish(tmp_path, "mem0-oss", "long", _mostly(36))
    _publish(tmp_path, "cognee", "long", _mostly(24))
    _publish(tmp_path, "graphiti", "long", root_only, adapter_usage={"cost_usd": 7.2}, machine="boat.dev")
    _publish(tmp_path, "bm25", "long", root_only)
    board = build_board(collect(tmp_path))
    assert [line for line in render(board).splitlines() if " ran on " in line] == [
        "Graphiti ran on boat.dev instead of GitHub's machines, so its times may differ for that reason too."]
    (track,) = board["tracks"]
    assert track["ranked"] and track["split"] == "long"
    assert {e["name"]: e["rank"] for e in track["products"]} == {"Mem0": 1, "Cognee": 1, "Graphiti": 3}
    assert [e["name"] for e in track["methods"]] == ["Keyword search (BM25)"]  # a reference, never ranked
    assert "rank" not in track["methods"][0]
    clear = {(p["a"], p["b"]): p["separable"] for p in track["comparisons"]}
    assert clear == {("Mem0", "Cognee"): False, ("Mem0", "Graphiti"): True, ("Cognee", "Graphiti"): True}

    graphiti = track["products"][-1]
    assert graphiti["effort"]["context_share_median"] == 0.2
    assert track["references"]["root-only"] == graphiti["score"] == 0.6
    text = render(board)
    assert "| 3 | Graphiti |" in text and "No product is ranked yet" not in text


def test_the_tiebreaker_decides_only_between_the_products_in_it():
    def track(split, scores, clear):
        names = list(scores)
        return {"split": split, "ranked": True, "reader": MEMORY_LLM,
                "products": [{"name": n, "score": s, "run_id": f"{n}-{split}"} for n, s in scores.items()],
                "comparisons": [{"a": a, "b": b, "difference": scores[a] - scores[b], "separable": a + b in clear}
                                for i, a in enumerate(names) for b in names[i + 1:]]}

    long = track("long", {"A": 0.9, "B": 0.85, "C": 0.8, "D": 0.7}, {"AD", "BD"})
    again = track("tiebreak", {"C": 0.88, "A": 0.8, "B": 0.79}, {"CA", "CB"})
    assert [(r["name"], r["rank"]) for r in final_ranking([long])] == [("A", 1), ("B", 1), ("C", 1), ("D", 3)]
    assert [(r["name"], r["rank"], r["split"]) for r in final_ranking([long, again])] == [
        ("C", 1, "tiebreak"), ("A", 2, "tiebreak"), ("B", 2, "tiebreak"), ("D", 3, "long")]
    assert final_ranking([again]) == []


def test_one_product_alone_has_no_rank(tmp_path):
    _publish(tmp_path, "cognee", "long", oracle)
    _publish(tmp_path, "bm25", "long", root_only)
    board = build_board(collect(tmp_path))
    (track,) = board["tracks"]
    assert [(e["name"], e["rank"]) for e in track["products"]] == [("Cognee", None)]
    text = render(board)
    assert "| – | Cognee |" in text and "there is no rank yet" in text


def test_short_conversations_are_never_ranked(tmp_path):
    _publish(tmp_path, "cognee", "mini", oracle)
    _publish(tmp_path, "graphiti", "mini", root_only)
    board = build_board(collect(tmp_path))
    (track,) = board["tracks"]
    assert not track["ranked"] and not track["comparisons"]
    assert all("rank" not in e for e in track["products"])
    text = render(board)
    assert "Not ranked: mini split" in text and "No product is ranked yet" in text


@pytest.mark.parametrize(
    "change,why",
    [
        ({"dataset_version": "0.1"}, "run on dataset v0.1"),
        ({"dataset_version": None}, "run on dataset v0.1"),
        ({"blank_answers": 6}, f"6 of {QUESTIONS} answers came back blank"),
        ({"errors": 1}, "72 of 72 scenarios finished"),
        ({"context_budget": 4000}, "memory budget 4000, not 1000"),
        ({"context_budget": None}, "memory budget off, not 1000"),
        ({"butterfly_score": None}, "no ButterflyScore"),
        ({"provenance": None}, "doesn't record which version ran"),
        ({"provenance": _ran(dataset_sha256="0" * 64)}, "run on different story files"),
        ({"provenance": _ran(llm="openrouter:some/other-model")}, "its memory ran on openrouter:some/other-model"),
        ({"provenance": _ran(llm_host="other/fp4")}, "its LLM was served by other/fp4"),
        ({"provenance": _ran(llm_host=None)}, "its LLM was served by any host"),
    ],
)
def test_runs_that_cannot_be_compared_are_listed_with_the_reason(tmp_path, change, why):
    _publish(tmp_path, "cognee", "long", oracle, **change)
    board = build_board(collect(tmp_path))
    assert board["tracks"] == []
    (run,) = board["not_compared"]
    assert run["name"] == "Cognee" and why in "; ".join(run["why"])
    assert why in render(board)


def test_a_partial_run_is_not_compared(tmp_path):
    _publish(tmp_path, "a-mem", "long", oracle, keep=9)
    (run,) = build_board(collect(tmp_path))["not_compared"]
    assert run["why"][0] == "9 of 72 scenarios finished"


def test_a_few_blank_answers_are_tolerated(tmp_path):
    _publish(tmp_path, "cognee", "long", oracle, blank_answers=5)
    assert build_board(collect(tmp_path))["not_compared"] == []


def test_the_newest_version_of_a_system_counts(tmp_path):
    _publish(tmp_path, "cognee", "long", oracle, run_id="cognee-b", provenance=_ran(versions={"product": "0.9"}))
    _publish(tmp_path, "cognee", "long", root_only, run_id="cognee-a", finished_at="2026-02-01T00:00:00+00:00")
    _publish(tmp_path, "cognee", "long", oracle, run_id="cognee-c", adapter_options={"pipeline": "chunks"})
    board = build_board(collect(tmp_path))
    assert {(e["run_id"], e["variant"]) for e in board["tracks"][0]["products"]} == {
        ("cognee-a", ""), ("cognee-c", "pipeline=chunks")}
    assert [(e["run_id"], e["why"]) for e in board["not_compared"]] == [("cognee-b", ["replaced by a newer version"])]


def test_repeats_of_a_setup_are_averaged(tmp_path):
    _publish(tmp_path, "cognee", "long", oracle, run_id="cognee-1", adapter_usage={"cost_usd": 7.2})
    _publish(tmp_path, "cognee", "long", root_only, run_id="cognee-2", adapter_usage={"cost_usd": 14.4})
    _publish(tmp_path, "graphiti", "long", _mostly(24))
    board = build_board(collect(tmp_path))
    assert board["not_compared"] == []  # a weak repeat can't be dropped
    by_name = {e["name"]: e for e in board["tracks"][0]["products"]}
    cognee = by_name["Cognee"]
    assert cognee["score"] == 0.8 and [r["score"] for r in cognee["runs"]] == [1.0, 0.6]
    assert cognee["ai_use"]["cost_usd"] == round(1000 * 10.8 / SESSIONS, 4) and cognee["n_probes"] == QUESTIONS
    assert cognee["families"]["ripple"] == 0.5
    assert cognee["ci95"] == (0.6, 1.0)  # the interval covers how far apart the runs were
    (pair,) = board["tracks"][0]["comparisons"]
    assert not pair["separable"]  # 98 against runs of 60 and 100
    assert "| 1.0 |" not in render(board) and "100.0, 60.0" in render(board)


def test_cost_and_tokens_are_shown_per_1000_sessions(tmp_path):
    used = {"cost_usd": 7.2, "prompt_tokens": 9_000_000, "completion_tokens": 800_000}
    part = {**used, "n_scenarios": 40, "n_sessions": 1800}
    carried_on = _ran(workflow_runs=["first", "second"])
    _publish(tmp_path, "graphiti", "long", root_only, adapter_usage=used)
    _publish(tmp_path, "cognee", "long", root_only, adapter_usage={**used, "cost_usd": 9.9}, finished_use=part, provenance=carried_on)
    _publish(tmp_path, "langmem", "long", root_only, adapter_usage=used, provenance=carried_on)
    _publish(tmp_path, "zep", "long", root_only, adapter_usage=used)
    _publish(tmp_path, "letta", "long", root_only)
    _publish(tmp_path, "bm25", "long", root_only)
    (track,) = (board := build_board(collect(tmp_path)))["tracks"]
    use = {e["system"]: e["ai_use"] for e in track["products"] + track["methods"]}
    assert use["graphiti"] == {"n_scenarios": 72, "cost_usd": round(7200 / SESSIONS, 4),
                               "tokens_read": round(9e9 / SESSIONS), "tokens_written": round(8e8 / SESSIONS)}
    # Only the stories whose cost is known, not the total with its dropped stories.
    assert use["cognee"] == {"n_scenarios": 40, "cost_usd": 4.0, "tokens_read": 5_000_000, "tokens_written": 444_444}
    assert use["langmem"] is None and use["letta"] is None
    assert use["zep"]["cost_usd"] == use["graphiti"]["cost_usd"]
    assert use["zep"]["tokens_read"] is use["zep"]["tokens_written"] is None
    assert use["bm25"]["cost_usd"] == use["bm25"]["tokens_read"] == 0
    text = render(board)
    assert "| Cognee | self-hosted | **60.0** (60.0–60.0) | $4.00 |" in text
    assert "| 5.0M | 0.4M | 40 of 72 scenarios |" in text


def test_ranking_needs_the_answers(tmp_path):
    for system in ("cognee", "graphiti"):
        (_publish(tmp_path, system, "long", oracle) / "answers.jsonl").unlink()
    with pytest.raises(ValueError, match="butterflybench publish"):
        build_board(collect(tmp_path))


def test_compare_command(tmp_path, capsys):
    a, b = _publish(tmp_path, "cognee", "long", oracle), _publish(tmp_path, "graphiti", "long", root_only)
    assert cli_main(["compare", str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert "Cognee − Graphiti: +40.0 points" in out and "The difference is clear." in out


def test_committed_leaderboard_matches_the_runs():
    """Rebuild with: butterflybench leaderboard --out LEADERBOARD.md --json leaderboard/board.json"""
    board = build_board(collect(ROOT / "leaderboard" / "runs"))
    assert (ROOT / "leaderboard" / "board.json").read_text(encoding="utf-8") == board_json(board)
    assert (ROOT / "LEADERBOARD.md").read_text(encoding="utf-8") == render(board)
