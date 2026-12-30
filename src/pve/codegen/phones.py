"""Writes the decided phones out: our alphabet, IPA, and JSON with a map back to the text.

`units` is the one list everything else is made from: a unit is one spoken word with what is said after
post-lexical phonology, the pause after it, and the place in the original text it came from.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from .. import phonemes
from ..ir import Break, Utterance, Word
from ..passes.postlex import PLAIN, Style, surface

_MARK = {Break.NONE: "", Break.MINOR: " ,", Break.MAJOR: ""}
_IPA_MARK = {Break.NONE: "", Break.MINOR: " |", Break.MAJOR: ""}


@dataclass(slots=True, frozen=True)
class Unit:
    sentence: int
    word: int                # index in Sentence.words
    phones: str              # as said, ezafe included
    brk: Break
    start: int               # place in Utterance.text
    end: int

    @property
    def ipa(self) -> str:
        return phonemes.to_ipa(self.phones)


def units(utterance: Utterance, style: Style = PLAIN) -> list[Unit]:
    out = []
    for n, s in enumerate(utterance.sentences):
        for i, (w, said) in enumerate(zip(s.words, surface(s, style))):
            if said:
                out.append(Unit(n, i, said, w.brk, w.start, w.end))
    return out


def _lines(utterance: Utterance, style: Style, form, mark: dict[Break, str], end: str) -> str:
    lines: dict[int, list[str]] = {}
    for u in units(utterance, style):
        lines.setdefault(u.sentence, []).append(form(u) + mark[u.brk])
    return "\n".join(" ".join(ws) + (utterance.sentences[n].terminal if end == "." else end) for n, ws in sorted(lines.items()))


def to_phones(utterance: Utterance, style: Style = PLAIN) -> str:
    """One line per sentence, words separated by spaces, " ," for a pause."""
    return _lines(utterance, style, lambda u: u.phones, _MARK, ".")


def to_ipa(utterance: Utterance, style: Style = PLAIN) -> str:
    return _lines(utterance, style, lambda u: u.ipa, _IPA_MARK, " ‖")


def _word(w: Word, said: str, candidates: int) -> dict:
    d: dict = {"text": w.text, "norm": w.norm, "start": w.start, "end": w.end, "kind": w.kind.value, "phones": said}
    if not w.reading:
        return d | {"flags": list(w.flags)}
    r = w.reading
    d |= {"ipa": phonemes.to_ipa(said), "reading": r.phones, "ezafe": w.ezafe.value, "p": round(w.p, 4), "margin": round(w.margin, 4),
          "ezafe_p": round(w.ezafe_p, 4), "pos": r.pos, "sense": r.sense, "hard": r.hard, "break": int(w.brk), "flags": list(w.flags)}
    if w.head >= 0 or w.deprel:
        d |= {"head": w.head, "deprel": w.deprel, "tag": w.pos}
    if candidates:
        ranked = sorted((r for r in w.readings if "posterior" in r.scores), key=lambda r: -r.scores["posterior"])
        d["candidates"] = [{"phones": r.phones, "p": round(math.exp(r.scores["posterior"]), 5), "pos": r.pos, "sense": r.sense, "register": r.register,
                            "sources": list(r.sources), "feats": r.feats} for r in ranked[:candidates]]
    return d


def to_json(utterance: Utterance, style: Style = PLAIN, *, candidates: int = 8, contours: Iterable[str] = (),
            nbest: Iterable[list[dict]] = ()) -> dict:
    """Everything a caller may want to know, as plain data. `contours` and `nbest` run parallel to the sentences."""
    contours, nbest = list(contours), list(nbest)
    sentences: list[dict] = []
    out: dict = {"text": utterance.text, "phones": to_phones(utterance, style), "ipa": to_ipa(utterance, style), "sentences": sentences}
    for n, s in enumerate(utterance.sentences):
        d: dict = {"start": s.start, "end": s.end, "terminal": s.terminal}
        if n < len(contours):
            d["contour"] = contours[n]
        d["words"] = [_word(w, said, candidates) for w, said in zip(s.words, surface(s, style))]
        if n < len(nbest):
            d["nbest"] = nbest[n]
        sentences.append(d)
    out["trace_ms"] = {k: round(v, 3) for k, v in utterance.trace}
    return out


__all__ = ["Unit", "to_ipa", "to_json", "to_phones", "units"]
