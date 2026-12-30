"""The tiebreak split: new stories from a public random number, the same number for every kind."""

import hashlib
import json
from collections import Counter

import pytest

from butterflybench.generate import tiebreak
from butterflybench.runner import MEMORY_BUDGET, history_tokens
from butterflybench.schema import DEFAULT_DATA, load_split
from butterflybench.validate import validate

SIGNATURE = "ab" * 96
RANDOMNESS = hashlib.sha256(bytes.fromhex(SIGNATURE)).hexdigest()


def test_stories_are_even_valid_and_repeatable():
    stories = tiebreak.build(RANDOMNESS, per_cell=2)
    cells = Counter((s.domain, s.update_style) for s in stories)
    assert len(cells) == 24 and set(cells.values()) == {2}
    assert validate(stories) == []
    assert all(s.id.startswith("tb-") and p.id.startswith("tb-") for s in stories for p in s.probes)
    assert min(history_tokens(s) for s in stories) > 2 * MEMORY_BUDGET
    assert [s.to_dict() for s in tiebreak.build(RANDOMNESS, per_cell=2)] == [s.to_dict() for s in stories]


def test_only_the_announced_round_counts():
    good = {"round": tiebreak.ROUND, "randomness": RANDOMNESS, "signature": SIGNATURE}
    tiebreak.check(good)
    for bad in ({"round": tiebreak.ROUND + 1}, {"randomness": "00" * 32}):
        with pytest.raises(ValueError):
            tiebreak.check({**good, **bad})


@pytest.mark.skipif(not (DEFAULT_DATA / "tiebreak.jsonl").exists(), reason="the number isn't out yet")
def test_shipped_stories_come_from_the_number():
    got = json.loads((DEFAULT_DATA / tiebreak.SEED_FILE).read_text())
    tiebreak.check(got)
    stories = load_split(DEFAULT_DATA, "tiebreak")
    assert len(stories) == 360
    assert [s.to_dict() for s in stories] == [s.to_dict() for s in tiebreak.build(got["randomness"])]
