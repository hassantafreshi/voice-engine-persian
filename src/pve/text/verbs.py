"""Is a word a personal verb form that «می» can stand before? «می روم» is "I go", «می مست» is "drunk with wine"."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from .normalize import ZWNJ

_VERBS = Path(__file__).resolve().parent.parent / "data" / "verbs.tsv"
_OBJECT = "(?:م|ت|ش|مان|تان|شان|مون|تون|شون|شو|مو|تو)?"
_PRESENT = re.compile(f"(?:م|ی|ه|یم|ید|ین|ند|ن|اد|د|یی|ییم|یید|یند){_OBJECT}")
_PAST = re.compile(f"(?:م|ی|یم|ید|ین|ند|ن|ه|ه{ZWNJ}?(?:ام|ای|ایم|اید|اند)|)(?:ا|ه)?{_OBJECT}")
_SPOKEN = {"گ", "ر", "ش", "د", "یا", "ی", "آ", "خوا", "شین", "ذار", "زار", "ایست", "یست", "یفت", "وفت", "افت", "وای", "وایس", "تون", "ا", "ار", "نداز"}
_SPOKEN_PAST = {"ومد", "تونست", "دونست", "اومد", "ذاشت", "زاشت"}


@lru_cache(maxsize=1)
def _stems() -> tuple[frozenset[str], frozenset[str]]:
    past: set[str] = set(_SPOKEN_PAST)
    present: set[str] = set(_SPOKEN)
    if not _VERBS.exists():
        return frozenset(), frozenset()
    for line in _VERBS.read_text("utf-8").splitlines():
        if line and line[0] != "#":
            f = line.split("\t")
            past.add(f[0])
            present.add(f[2])
    spoken = {s[:-3] + "ون" if s.endswith("وان") else s[:-2] + "ون" for s in present if s.endswith("ان") and len(s) > 2}
    present |= spoken                                                                   # «می خونم», «می لرزونه»
    past |= {s[:-3] + "وند" for s in past if s.endswith("اند") and len(s) > 3}
    return frozenset(past), frozenset(present)


def is_verb_form(word: str) -> bool:
    """True as well when the table of verbs is not there: then every word may be one."""
    past, present = _stems()
    if not past:                                                                       # no table
        return True
    return any(
        word[:k] in past and _PAST.fullmatch(word, k) or word[:k] in present and _PRESENT.fullmatch(word, k)
        for k in range(1, len(word) + 1)
    )
