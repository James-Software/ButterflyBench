"""New stories for the tiebreaker: python -m butterflybench.generate.tiebreak

Builds the ``tiebreak`` split from one public random number, so that nobody can choose the stories.
``docs/TIEBREAKER.md`` has the rules, and was published before the number existed. The number is saved
in ``tiebreak-seed.json`` beside the stories, and with that file in place no network is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from butterflybench.generate.build import build_long_scenario, generate
from butterflybench.schema import DEFAULT_DATA, Scenario, dump_scenarios

BEACON = "https://api.drand.sh/8990e7a9aaed2ffed73dbd7092123d6f289930540d7651336225dc172e51b2ce/public"  # drand's default chain
ROUND = 6772166  # published 2026-12-30 02:00:00 UTC
PER_CELL = 15  # stories per domain x update style: 24 x 15 = 360
SEED_FILE = "tiebreak-seed.json"


def draw(number: int = ROUND) -> dict:
    """One round of the beacon. Its random number is the hash of its signature."""
    with urllib.request.urlopen(f"{BEACON}/{number}", timeout=30) as r:
        got = json.load(r)
    check(got, number)
    return {k: got[k] for k in ("round", "randomness", "signature", "previous_signature")}


def check(got: dict, number: int = ROUND) -> None:
    if got["round"] != number or hashlib.sha256(bytes.fromhex(got["signature"])).hexdigest() != got["randomness"]:
        raise ValueError(f"not round {number} of the beacon: {got}")


def build(randomness: str, per_cell: int = PER_CELL) -> list[Scenario]:
    """The stories for a random number. They are made exactly like the long split, from new base stories."""
    seed = int(randomness, 16)
    bases, _ = generate(seed, per_cell)
    # Their own ids, so that they can't be mixed up with the stories of the dataset.
    renamed = [Scenario.from_dict(json.loads(json.dumps(s.to_dict()).replace('"rb-', '"tb-'))) for s in bases]
    return [build_long_scenario(s, seed) for s in renamed]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the tiebreak split.")
    ap.add_argument("--out", default=str(DEFAULT_DATA))
    out = Path(ap.parse_args().out)
    saved = out / SEED_FILE
    if saved.exists():
        got = json.loads(saved.read_text())
        check(got)
    else:
        got = draw()
        saved.write_text(json.dumps(got, indent=2) + "\n")
    stories = build(got["randomness"])
    dump_scenarios(stories, out / "tiebreak.jsonl")
    print(f"wrote {len(stories)} stories with {sum(len(s.probes) for s in stories):,} questions to {out}")


if __name__ == "__main__":
    main()
