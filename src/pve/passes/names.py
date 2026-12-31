"""Names of persons from other languages: «جف بزوس» jef bezos, «بیل گیتس», «جان اف کندی».

`annotate` runs beside `pairs.annotate`, before the scorers. Where a first name stands before what can be a family name, both get the
reading of the name, the first one with the mark `feats["GivenName"] = "Foreign"`, the last one with `feats["Surname"] = "Foreign"`:
grammar.py speaks against an ezafe behind the first, and behind the last where a predicate follows.
What is a name says `pve.lexicon.people`. An ordinary word needs more evidence than a word that is nothing but a name:
«جان مادرت», «پل چوبی», «بیل را بردار», «مارک لباس», «تیم ملی» stay as they are.
"""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

from ..ir import Reading, Word
from ..lexicon import people
from .view import Token, View, loose

GIVEN, SURNAME = "GivenName", "Surname"
SURE, REST = math.log(0.98), math.log(0.02)
_INITIALS = frozenset(["ای", "بی", "سی", "دی", "اف", "جی", "اچ", "کی", "ال", "ام", "ان", "پی", "آر", "ار", "اس", "تی", "یو", "وی", "دبلیو"])


def _free(word: Word) -> bool:
    return not word.marks and bool(word.live) and not any(r.hard for r in word.live)


def _is_name(word: Word) -> bool:
    """Is the word a name by itself, or one that no list has?"""
    best = max(word.live, key=lambda r: r.scores.get("lex", 0.0))
    return best.pos == "PROPN" or best.pos == "" and "W-GUESS" in word.flags        # «دستگیرش» is guessed, but as a form of دستگیر


def _call(word: Word, phones: str, feats: dict[str, str], known: bool) -> None:
    """Put the reading as a name first. What else the word can be keeps a small share, and none in the name of a known person."""
    live = sorted(word.live, key=lambda r: -r.scores.get("lex", 0.0))
    if not phones and len({loose(r.phones) for r in live if r.pos == "PROPN"}) > 1:
        for r in live:                                           # «توماس» is tomAs or tumAs, both a name: the scorers know better
            if r.pos == "PROPN":
                r.feats = r.feats | feats
            else:
                r.scores["lex"] = r.scores.get("lex", 0.0) + REST
        return
    same = [r for r in live if loose(r.phones) == loose(phones)] if phones else live
    old = next((r for r in same if r.pos in ("PROPN", "")), same[0] if same else None)       # "" is a guess
    if old is None:
        name = Reading(phones=phones, pos="PROPN", lemma=word.norm, sources=("people",), scores={"lex": SURE}, feats=dict(feats))
    else:
        named = old.pos == "PROPN"
        kept = old.feats if named else {k: v for k, v in old.feats.items() if k == "VariantOf"}
        name = replace(old, pos="PROPN", lemma=word.norm, sense=old.sense if named else "", feats=kept | feats, scores=old.scores | {"lex": SURE})
    for r in word.live:
        r.scores["lex"] = r.scores.get("lex", 0.0) + REST
    word.readings = [name] if known else [name, *(r for r in word.readings if r is not old or r.pos != "PROPN")]


def _family(ts: list[Token], i: int, who: people.People) -> tuple[int, str] | None:
    """Where the family name after the first name ts[i] stands, and its phones; None when the words are no name."""
    first = who.first(ts[i].form)
    k = i + 1
    if first is None or k >= len(ts) or ts[i].gap:
        return None
    if (known := who.person(ts[i].form, ts[k].form)) is not None:
        return k, known[1]
    if first.kind == people.KNOWN:
        return None
    while k + 1 < len(ts) and k < i + 3 and not ts[k].gap and (ts[k].form in _INITIALS or _middle(ts[k].form, ts[k + 1].form, who)):
        k += 1                                                   # «جان اف کندی», «مارتین لوتر کینگ»
    form = ts[k].form
    if form in who.families:
        return k, who.families[form]
    if first.kind == people.NAME and k == i + 1 and _is_name(ts[k].word):
        return k, ""
    return None


def _middle(word: str, after: str, who: people.People) -> bool:
    first = who.first(word)
    return first is not None and first.kind != people.KNOWN and (after in who.families or after in first.known)


def annotate(view: View, data: Path = people.DATA) -> bool:
    """Mark the persons of a sentence. True when there is one: the view has to be made anew."""
    ts, who, i, found = view.tokens, people.load(data), 0, False
    while i < len(ts) - 1:
        hit = _family(ts, i, who) if _free(ts[i].word) else None
        if hit is None or not _free(ts[hit[0]].word):
            i += 1
            continue
        k, phones = hit
        person = who.person(ts[i].form, ts[k].form) if k == i + 1 else None
        known = person is not None
        for t in ts[i:k]:
            first = who.first(t.form)
            if _free(t.word):
                _call(t.word, person[0] if person else first.phones if first else "", {GIVEN: "Foreign"}, known)
        _call(ts[k].word, phones, {SURNAME: "Foreign"}, known and (phones != "" or _is_name(ts[k].word)))
        i, found = k + 1, True
    return found
