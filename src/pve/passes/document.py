"""One sense per discourse: what a text has settled in one sentence helps to read the others.

A name or a topic keeps its reading through a text. When «معین» is clearly a surname in the first sentence, the
bare «معین» of the third is the same person. The evidence is soft: occurrences that are sure lend part of their
certainty to those that are not, and only content words take part («مردم» may well be mardom and mordam in one text).
"""
from __future__ import annotations

import math
from collections import defaultdict

from .view import View, tag_of

SURE = 0.80              # from here on an occurrence is a witness
MOST = 3.0               # the whole text cannot weigh more than this, in log-odds


def annotate(views: list[View], posteriors: list[list[dict[str, float]]]) -> bool:
    """`posteriors[s][i]`: probability of each sound of word i of sentence s after a first search.
    Writes Reading.scores["document"]; returns whether anything was written."""
    places: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for s, view in enumerate(views):
        for i, t in enumerate(view.tokens):
            if t.ambiguous and len(t.form) > 1 and any(tag_of(r) in "NEA" for r in t.word.live):
                places[t.stem].append((s, i))
    wrote = False
    for spots in places.values():
        if len(spots) < 2:
            continue
        for s, i in spots:
            t = views[s].tokens[i]
            votes: dict[str, float] = defaultdict(float)
            for s2, i2 in spots:
                if (s2, i2) == (s, i):
                    continue
                for key, p in posteriors[s2][i2].items():
                    if p >= SURE:
                        votes[key] += min(math.log(p / (1 - p + 1e-3)), 3.0) / (1.0 + 0.15 * abs(s2 - s))
            if not votes:
                continue
            for sound in t.sounds:
                v = min(sum(x for k, x in votes.items() if _same(k, sound.key)), MOST)
                for k in sound.readings:
                    r = t.word.readings[k]
                    r.scores["document"] = v if tag_of(r) in "NEA" else 0.0
            wrote = True
    return wrote


def _same(a: str, b: str) -> bool:
    """The same sound, or one an inflected form of the other («کرم» kerm, «کرم‌ها» kermhA)."""
    return a == b or (len(a) > 2 and b.startswith(a)) or (len(b) > 2 and a.startswith(b))
