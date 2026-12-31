"""Labels of running text that cannot tell two readings apart.

The romanisation of HomoRich seldom writes doubled consonants: of 451 «ماده» in its running training text 450 are "mAde"
(female), and in all 24 looked at, «ماده‌ای» included, the word means substance, "mAdde". Such a label is no evidence against the doubled reading.
"""
from __future__ import annotations

import re
from collections.abc import Sequence


def single(phones: str) -> str:
    return re.sub(r"(.)\1", r"\1", phones)


def undecided(sounds: Sequence[str], lex: Sequence[float], gold: int) -> bool:
    """True where the label is a rarer sound that differs from another one of the word only by a doubling it lacks."""
    g = sounds[gold]
    return any(len(s) > len(g) and single(s) == single(g) for s in sounds) and lex[gold] < max(lex)
