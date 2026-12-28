"""Deterministic generator for RippleBench scenarios.

Entry point: ``python -m ripplebench.generate.build --seed 1234 --out data/ripplebench-v0.3``.

Modules:
    world      hand-checked world-knowledge tables (time zones, cities, countries, companies, diets, shifts)
    templates  utterance templates and filler conversations
    domains    one story builder per domain
    build      assembles stories into validated Scenarios and writes the splits
"""

# build is not imported here so that ``python -m ripplebench.generate.build`` runs cleanly.
from ripplebench.generate.domains import DOMAINS

__all__ = ["DOMAINS"]
