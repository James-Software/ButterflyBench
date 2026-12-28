"""The scoring page's worked examples agree with the scorer."""

from __future__ import annotations

import json
from pathlib import Path

from ripplebench.schema import Probe
from ripplebench.scoring import score_answer

MARKS = Path(__file__).resolve().parents[1] / "site" / "marks.json"


def test_worked_examples_are_marked_as_the_scorer_marks_them():
    for group in json.loads(MARKS.read_text(encoding="utf-8")):
        probe = Probe(id="p", question=group["heading"], **group["probe"])
        assert {a: score_answer(probe, a) for a, _ in group["answers"]} == dict(group["answers"])
