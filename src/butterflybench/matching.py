"""String matching shared by the validator and the scorer.

Both sides must agree on what "the answer mentions X" means, so this is the
one place it is defined: case-folded, punctuation collapsed to spaces, and
an alias counts only as a whole-word sequence.
"""

from __future__ import annotations

import re
from typing import Iterable

_SPLIT = re.compile(r"[\W_]+", re.UNICODE)


def normalize(text: str) -> str:
    """Case-fold and collapse every run of non-word characters to one space."""
    return _SPLIT.sub(" ", text.casefold()).strip()


def contains(text: str, alias: str) -> bool:
    """True when ``alias`` appears in ``text`` as a whole-word sequence."""
    a = normalize(alias)
    if not a:
        return False
    return f" {a} " in f" {normalize(text)} "


def contains_any(text: str, aliases: Iterable[str]) -> list[str]:
    """The aliases that appear in ``text``, in the order given."""
    nt = f" {normalize(text)} "
    hits = []
    for alias in aliases:
        a = normalize(alias)
        if a and f" {a} " in nt:
            hits.append(alias)
    return hits
