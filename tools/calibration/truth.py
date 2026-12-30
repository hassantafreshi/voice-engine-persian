"""How often the instrument errs, on these very recordings.

A person (or a language model under a person's eye) has read the sentences of the development half and written down,
from the text alone, how each word has to be said. Speakers rarely misread, so where the instrument is sure of another
sound it is mostly the instrument that errs. Format, one JSON object per word:
    {"id": segment, "i": index of the spoken word, "word": spelling, "reading": phones or null, "ezafe": 0, 1 or null}
"""
from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from collect import Row
from compare import EZAFE_YES, KINDS, SURE, differs_from, ezafe_sure
from measure import Said
from pve.passes.view import loose
from stats import Error


def load(path: Path) -> dict[tuple[str, int], dict]:
    return {(g["id"], g["i"]): g for g in map(json.loads, path.read_text("utf-8").splitlines())}


def matched(rows: Iterable[Row], gold: dict) -> Iterable[tuple[Row, int, Said, dict]]:
    for r in rows:
        for i, w in enumerate(r.words):
            g = gold.get((r.segment.id, i))
            if g is not None and g["word"] == w.word:
                yield r, i, w, g


def sound_of(w: Said, phones: str) -> str:
    """The key of these phones among the sounds of the word."""
    k = loose(phones)
    return k if k in w.sounds else next((s for s in w.sounds if loose(s) == k), k)


def errors(rows: Iterable[Row], gold: dict, only=None) -> dict[str, Error]:
    count = {k: [[0, 0], [0, 0]] for k in KINDS}

    def add(kind: str, alike: bool, decided: bool, alarm: bool) -> None:
        if decided:
            c = count[kind][0 if alike else 1]
            c[0] += alarm
            c[1] += 1

    for r, _, w, g in matched([r for r in rows if r.fits], gold):
        if only is not None and not only(r):
            continue
        if g["reading"] is not None:
            true = sound_of(w, g["reading"])
            if w.choices > 1:
                for k in {w.kin[k]: k for k in w.sounds}.values():
                    if true in w.sounds:
                        k = true if w.kin[k] == w.kin[true] else k
                        add("choice", k == true, *differs_from(w, k))
            elif true in w.sounds:
                add("single", True, w.lost <= 0.5, w.open_margin >= SURE)
                for m in w.swaps:                                 # had the lexicon known only this wrong form
                    add("single", False, w.lost <= 0.5, m - 2.0 >= SURE)
            else:
                add("single", False, w.lost <= 0.5, w.open_margin >= SURE)
        if g["ezafe"] is not None and not (w.last or w.blind or w.written):
            add("ezafe absent", not g["ezafe"], ezafe_sure(w), w.ezafe >= EZAFE_YES)
            add("ezafe present", bool(g["ezafe"]), ezafe_sure(w), w.ezafe < EZAFE_YES)
    return {k: Error(tuple(a), tuple(b)) for k, (a, b) in count.items()}
