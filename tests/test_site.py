"""What the site states by hand agrees with the package."""

from __future__ import annotations

import json
from pathlib import Path

from butterflybench.adapters import ADAPTERS
from butterflybench.leaderboard import BASELINES
from butterflybench.schema import Probe
from butterflybench.scoring import score_answer

SITE = Path(__file__).resolve().parents[1] / "site"
MARKS = SITE / "marks.json"


def test_worked_examples_are_marked_as_the_scorer_marks_them():
    for group in json.loads(MARKS.read_text(encoding="utf-8")):
        probe = Probe(id="p", question=group["heading"], **group["probe"])
        assert {a: score_answer(probe, a) for a, _ in group["answers"]} == dict(group["answers"])


def test_every_product_has_a_link_and_its_logo_file():
    products = json.loads((SITE / "products.json").read_text(encoding="utf-8"))
    assert set(products) == set(ADAPTERS) - BASELINES
    for name, p in products.items():
        assert p["url"].startswith("https://"), name
        assert p["logo"] is None or (SITE / "public" / "logos" / p["logo"]).is_file(), name
