"""«موتور سوار», «فوتبال باز», «کتاب فروش», «جمع بندی»: a noun and the present stem of a verb are one word, also with a space inside.

No ezafe can stand between them, and the stem alone is another word: ride, open, sale, an instrument, work, a gallows, on. Which nouns
go with which stem stands in data/agents.tsv, counted in running text by tools/lexicon/agents.py and completed by hand (by an AI model,
no native speaker has checked it); without the file nothing is joined. What stands behind the two can speak against the compound:
«موتور سوار شد», «چتر باز است», «ساز زد», «پول دار و ندارم», «بار کش آمد».
"""
from __future__ import annotations

import re
from functools import cache
from pathlib import Path

from .normalize import ZWNJ

_FILE = Path(__file__).resolve().parent.parent / "data" / "agents.tsv"
_BARE = ("ها", "های", "هایی", "هایش", "هاش", "هامون", "ان", "انی", "تر", "ترین", "تری")


def endings(stem: str) -> tuple[list[str], list[str]]:
    """The forms of a compound with this stem: "who does it", and "the doing of it" with -i. «گو»: «گوی», «گویان», but «گویی»."""
    glide = "ی" if stem[-1] in "او" else ""
    bare = ["", *(mark + e for e in _BARE for mark in ("", ZWNJ) if stem + mark + e not in ("برتر", "برترین", "برتری"))]
    if glide:
        bare += ["ی", "یان", "یانی"]
    ye = glide + "ی"
    return bare, [ye, *(ye + mark + e for e in ("ها", "های") for mark in ("", ZWNJ)), ye + "اش", ye + "ش"]


@cache
def _table() -> dict[str, frozenset[str]]:
    """Stem -> nouns; the form with -i has its own line, «سازی»."""
    if not _FILE.exists():
        return {}
    rows = (line.split("\t") for line in _FILE.read_text("utf-8").splitlines() if line[0] != "#")
    return {stem: frozenset(nouns.split()) for stem, nouns in rows}


@cache
def _forms() -> dict[str, list[tuple[str, str]]]:
    """Written form of a stem -> its stem and "ی" if this is the form with -i, else ""."""
    out: dict[str, list[tuple[str, str]]] = {}
    for stem in {k.removesuffix("+ی") for k in _table()}:
        for ye, forms in zip(("", "ی"), endings(stem), strict=True):
            for e in forms:
                out.setdefault(stem + e, []).append((stem, ye))
    return out


_VERB = "ن?(?:می‌?)?[بن]?"
_IS = "است|هست|هستند|نیست|نیستند|بود|بودند|نبود|باشد|باشه|نباشه"
_BE = f"{_VERB}(?:شد|شو|ش)(?:م|ی|ه|د|یم|ید|ین|ند|ن|ه‌.*)?|{_IS}"
_DO = f"{_VERB}(?:کرد|کن)(?:م|ی|ه|د|یم|ید|ین|ند|ن|ه‌.*)?"
_GO = f"{_VERB}(?:رفت|رو|ر)(?:م|ی|ه|د|یم|ید|ین|ند|ن|ه‌.*)?"
_GIVE = f"{_VERB}(?:داد|ده|د)(?:م|ی|ه|د|یم|ید|ین|ند|ن|ه‌.*)?"
_COME = f"{_VERB}(?:آمد|اومد|یومد|یامد|آی|یا|آ|اد|آد|افتاد|یفتاد|فتاد|افت|فت)(?:م|ی|ه|د|یم|ید|ین|ند|ن|ه‌.*)?"
_HIT = f"{_VERB}(?:زد|زن)(?:م|ی|ه|د|یم|ید|ین|ند|ن|ه‌.*)?"
# What the stem alone does with the word behind it: ride, open, sale, music, work ...
_AGAINST = {stem: re.compile(after) for stem, after in {
    "سوار": f"{_BE}|{_DO}", "باز": f"{_BE}|{_DO}|هم|می|نمی|{_GIVE}|ماند.*|مونده?|گذاشت.*|ذاشت.*|نگه", "فروش": _GO, "ساز": f"{_HIT}|ن?می‌?زن.*|ن?دار.*|ن?داشت.*",
    "کار": f"{_DO}|دار[مید]?|داریم|دارن|دارند|داشت.*|خوبی|بدی|سختی|درستی|پیدا|گیر|مهمی|آسانی|آسونی|راحتی|اشتباهی|زشتی|هر|من|ما|تو|شما",
    "دوز": "دارو|بالا|پایین|اول|دوم|سوم", "پز": f"{_GIVE}|عالی", "دار": "و|زد|زدن", "کش": f"{_COME}|{_GO}|{_GIVE}|شلوار|مو",
    "گیر": f"{_DO}|{_GIVE}|{_COME}|نکن.*|سه|چند", "زن": "و|من|تو|او|ها", "دان": "که", "گذار": "از", "خواه": "ناخواه|و", "ران": "مرغ|و",
    "بند": f"{_COME}|{_DO}|{_BE}|کفش|انگشت", "انداز": "و", "طلب": f"{_DO}|{_BE}|می|نمی", "پسند": f"{_DO}|{_BE}", "گو": "که|تا", "یاب": "و",
}.items()}
_BEHIND_BAR = re.compile(f"{_BE}|را|رو|تر|ترین|و")                 # «هزینه بر است»; else «بر» is "on": «بار بر دوش او»


# «آن را چگونه خواهی یافت», «چه پول داری؟»: with -i these are also a finite verb
_FUTURE = re.compile("بود|داشت|رفت|ماند|یافت|دید|توانست|شنید|گفت|ساخت|گرفت")
_YOU = frozenset(["دار", "بر", "خور", "دان"])


def one_word(noun: str, stem: str, after: str) -> bool:
    """Is «noun stem» one word here? `after`: the word that follows, "" at the end of the sentence or before a mark."""
    for base, ye in _forms().get(stem, ()):
        if noun not in _table().get(base + ("+ی" if ye else ""), ()):
            continue
        if ye:
            if not (base in _YOU and after == "" or base == "خواه" and _FUTURE.fullmatch(after)):
                return True
        elif stem != base:
            return True
        elif base == "بر":
            return not after or _BEHIND_BAR.fullmatch(after) is not None
        else:
            against = _AGAINST.get(base)
            return not (after and against and against.fullmatch(after))
    return False
