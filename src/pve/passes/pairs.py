"""Fixed pairs with «و»: «رفت و آمد», «گفت و گوی ما», «خلق و خو» are one noun, raft-o-Amad, whatever their parts are alone.

`annotate` runs before the scorers, for they would see two verbs in «رفت و آمد». It gives the parts the sound that they
have in the pair and makes them nouns, and it marks the «و» (`feats["Pair"]`), so that the search leaves the ezafe to the
last part, prosody puts no pause inside, and postlex says -o-. The pairs are in data/pairs.tsv (tools/passes/pairs.py).

The same words can be two clauses: «علی آمد و رفت», «او این را گفت و گو اینکه نمی‌خواست», «دشمن را کشت و کار تمام شد».
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from ..ir import Reading, Word
from .view import ZWNJ, Token, View, is_stem, loose, person_of

DATA = Path(__file__).resolve().parents[1] / "data"
PAIR = "Pair"
_ENDINGS = ("هایی", "های", "ها", "یی", "ی", "ش", "م", "ت")
_POINTS = frozenset(["این", "آن", "هر", "هیچ", "همه", "یک", "چند", "بدون", "محل", "پر"])


@lru_cache(maxsize=4)
def load(data: Path = DATA) -> dict[tuple[str, str], tuple[str, str]]:
    """(first, second) -> their phones in the pair, "" where the pair says nothing about them."""
    path = data / "pairs.tsv"
    if not path.exists():
        return {}
    rows = (line.split("\t") for line in path.read_text("utf-8").splitlines() if line and line[0] != "#")
    return {(a, b): (p, q) for a, b, p, q in rows}


def bases(word: str) -> list[str]:
    """The word and what it may be an inflected form of: «گوهای» -> گو, «هوایی» -> هوا."""
    bare = word.split(ZWNJ, 1)[0]
    return list(dict.fromkeys([word, bare, *(w[: -len(x)] for w in (word, bare) for x in _ENDINGS if w.endswith(x) and len(w) > len(x) + 1)]))


def find(pairs: dict, first: str, second: str) -> tuple[str, str] | None:
    return next((pairs[first, b] for b in bases(second) if (first, b) in pairs), None)


def _nouns(word: Word, sound: str) -> list[Reading] | None:
    """The readings of the word that begin with this sound, a finite verb among them turned into a noun; None: it has none."""
    if not sound or word.marks or any(r.hard for r in word.live):
        return None
    fit = [r for r in word.live if loose(r.phones).startswith(loose(sound))]
    best = {r.phones: r for r in reversed([r for r in fit if person_of(r)])}
    out = [r for r in fit if not person_of(r)] or [replace(r, pos="NOUN", feats={}, scores=dict(r.scores)) for r in best.values()]
    if out:
        top = max(r.scores.get("lex", 0.0) for r in out)
        for r in out:
            r.scores["lex"] = r.scores.get("lex", 0.0) - top
    return out or None


def _is_pair(ts: list[Token], i: int) -> bool:
    """Is «ts[i] و ts[i + 2]», which can be a fixed pair, one here?"""
    x, y = ts[i], ts[i + 2]
    before = ts[i - 1] if i and not ts[i - 1].gap else None
    after = ts[i + 3] if i + 3 < len(ts) and not y.gap else None
    verbal = [any(person_of(r) and not is_stem(r) for r in t.word.live) for t in (x, y)]
    if not verbal[0]:
        return True
    if after is not None and after.form in ("که", "اینکه", "آنکه"):
        return False
    if before is not None and (before.cls[:1] in "PD" or before.form in _POINTS):
        return True
    if verbal[1]:                                                # «آمد و رفت»: with a verb of its own, or it is two verbs
        return next((bool(t.person) or t.cls == "C" for k, t in enumerate(ts[i + 3 :], i + 3) if not ts[k - 1].gap and _ends(ts, i + 3, k)), False)
    bound = any(is_stem(r) for r in y.word.live)                 # گو، شو، ساز; not کار، گذار
    return bound or before is None or before.form not in ("را", "رو")


def _ends(ts: list[Token], start: int, k: int) -> bool:
    """Is word k the first after `start` that is a finite verb or begins another clause?"""
    stops = lambda t: bool(t.person) or t.cls in ("C", "S") or t.form in ("و", "که")
    return stops(ts[k]) and not any(stops(t) or t.gap for t in ts[start:k])


def annotate(view: View, data: Path = DATA) -> bool:
    """Mark the fixed pairs of a sentence. True when there is one: the view has to be made anew."""
    ts, pairs, found = view.tokens, load(data), False
    for i in range(len(ts) - 2):
        x, o, y = ts[i], ts[i + 1], ts[i + 2]
        if o.form != "و" or x.gap or o.gap:
            continue
        sounds = find(pairs, x.form, y.form)
        if sounds is None or not _is_pair(ts, i):
            continue
        found = True
        for t, sound in ((x, sounds[0]), (y, sounds[1])):
            t.word.readings = _nouns(t.word, sound) or t.word.readings
        for r in o.word.readings:
            r.feats = r.feats | {PAIR: "1"}
    return found
