"""Tests for what a run's cost leaves out: stories that were dropped partway."""

from __future__ import annotations

import json

import pytest

from butterflybench.ai_use import measure
from butterflybench.cli import main as cli_main
from butterflybench.runner import _write_records
from butterflybench.schema import DEFAULT_DATA, load_split

STORIES = load_split(DEFAULT_DATA, "long")[:8]
SESSIONS = {s.id: len(s.sessions) for s in STORIES}


def _use(calls):
    return {"calls": calls, "prompt_tokens": 100 * calls, "completion_tokens": 10 * calls, "cost_usd": round(calls / 100, 6)}


def _part(folder, shard, stories, calls, stopped=None, failed="", summary=True):
    """One shard as an artifact holds it: its finished stories and its running total."""
    d = folder / f"repeat-1-shard-{shard}" / f"shard-{shard}"
    d.mkdir(parents=True)
    _write_records(d / "records.jsonl", [{"scenario_id": s.id, "probe_id": s.probes[0].id} for s in stories])
    (d / "run.json").write_text("{}")
    (d / "progress.json").write_text(json.dumps({"adapter_usage": _use(calls)}))
    if summary:
        (d / "summary.json").write_text(json.dumps({"stopped": stopped, "errors": 1 if stopped else 0}))
    if failed:
        (d / "errors.log").write_text(failed)


def _run(tmp_path, stories, calls):
    d = tmp_path / "run-1"
    d.mkdir()
    _write_records(d / "records.jsonl", [{"scenario_id": s.id, "probe_id": s.probes[0].id} for s in stories])
    (d / "summary.json").write_text(json.dumps({"run_id": "run-1", "split": "long", "adapter_usage": _use(calls)}))
    return d


def _expected(stories, calls):
    return {"n_scenarios": len(stories), "n_sessions": sum(SESSIONS[s.id] for s in stories), **_use(calls)}


def test_a_run_that_never_stopped_counts_whole(tmp_path):
    _part(tmp_path / "a", 1, STORIES[:4], 40)
    _part(tmp_path / "a", 2, STORIES[4:], 50)
    assert measure(_run(tmp_path, STORIES, 90), [tmp_path / "a"]) == _expected(STORIES, 90)


def test_dropped_stories_are_left_out(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    _part(first, 1, STORIES[:4], 40)
    _part(second, 1, STORIES[:4], 40)  # nothing left to do
    _part(first, 2, STORIES[4:5], 17, stopped="no credits left")  # one story and part of the next
    _part(second, 2, STORIES[4:], 17 + 30)
    use = measure(_run(tmp_path, STORIES, 87), [first, second])
    assert use == _expected(STORIES[:4] + STORIES[5:], 70)


def test_a_part_that_had_finished_nothing_starts_from_zero(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    _part(first, 1, [], 6, stopped="no credits left")
    _part(second, 1, STORIES[:4], 40)
    assert measure(_run(tmp_path, STORIES[:4], 40), [first, second]) == _expected(STORIES[:4], 40)


def test_a_lost_machine_or_a_second_try_does_not_count(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    _part(first, 1, STORIES[:1], 10, summary=False)  # lost: no summary was written
    _part(second, 1, STORIES[:4], 45)
    _part(first, 2, STORIES[4:], 60, failed="== a story that failed once")
    _part(second, 2, STORIES[4:], 60, failed="== a story that failed once")
    assert measure(_run(tmp_path, STORIES, 105), [first, second]) == _expected(STORIES[1:4], 35)


def test_nothing_is_known_when_every_part_was_interrupted(tmp_path):
    _part(tmp_path / "a", 1, STORIES[:1], 10, stopped="no credits left")
    assert measure(_run(tmp_path, STORIES[:1], 10), [tmp_path / "a"]) is None


@pytest.mark.parametrize("stories, calls", [(STORIES[:4], 41), (STORIES[:3], 40)])
def test_parts_of_another_run_are_refused(tmp_path, capsys, stories, calls):
    _part(tmp_path / "a", 1, STORIES[:4], 40)
    run = _run(tmp_path, stories, calls)
    with pytest.raises(ValueError, match="not the parts of run-1"):
        measure(run, [tmp_path / "a"])
    assert cli_main(["publish", str(run), "--runs", str(tmp_path / "out"), "--parts", str(tmp_path / "a")]) == 2
    assert "not the parts" in capsys.readouterr().err and not (tmp_path / "out").exists()


def test_publish_saves_it_with_the_run(tmp_path):
    _part(tmp_path / "a", 1, STORIES[:4], 40)
    run = _run(tmp_path, STORIES[:4], 40)
    assert cli_main(["publish", str(run), "--runs", str(tmp_path / "out"), "--parts", str(tmp_path / "a"),
                     "--machine", "boat.dev"]) == 0
    saved = json.loads((tmp_path / "out" / "run-1" / "summary.json").read_text())
    assert saved["finished_use"] == _expected(STORIES[:4], 40)
    assert saved["machine"] == "boat.dev"
