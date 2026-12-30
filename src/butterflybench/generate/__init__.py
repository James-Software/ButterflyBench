"""Deterministic generator for ButterflyBench scenarios.

Entry point: ``python -m butterflybench.generate.build --seed 1234 --out data/butterflybench-v0.3``.

Modules:
    world      hand-checked world-knowledge tables (time zones, cities, countries, companies, diets, shifts)
    templates  utterance templates and filler conversations
    domains    one story builder per domain
    build      assembles stories into validated Scenarios and writes the splits
"""

# build is not imported here so that ``python -m butterflybench.generate.build`` runs cleanly.
from butterflybench.generate.domains import DOMAINS

__all__ = ["DOMAINS"]
