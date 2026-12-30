"""Self-checking synthesis: render, listen, and render again in another form where something else was said.

`Checked` wraps any voice. It listens only where a voice is known to go its own way: words with more than one reading,
and the places where an ezafe is or could be. A form that worked is remembered for the word and tried first next time.
It costs one recognition per phrase, and a rendering per retry: the "accurate" mode, off by default.

The recogniser is not part of the engine (see `synth.listen` for its licence and how far to trust it).
"""
from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..codegen.phones_speech import Spoken
from ..ir import Break
from ..phonemes import ezafe_form
from .base import Backend, Phrase, Raw, SynthesisError
from .listen import CONFIDENT, Listener, fold, rivals
from .style import Prosody

RARE = -7.0                                      # log-frequency below which nobody, no voice either, says a reading by habit


@dataclass(frozen=True, slots=True)
class Doubt:
    """One question to the listener: was word `at` said as asked, or as one of `others`? All as said, with ezafe."""
    at: int
    others: tuple[str, ...]


@dataclass(slots=True)
class Verdict:
    margins: dict[int, float]                    # place of a word -> nats, the least of its doubts; below 0: something else was said
    tries: int = 1

    @property
    def worst(self) -> float:
        return min(self.margins.values(), default=float("inf"))


class Checked:
    def __init__(self, voice: Backend, listener: Listener, tries: int = 8, enough: float = CONFIDENT, find: Callable[[Phrase], list[Doubt]] | None = None):
        """`find`: what to listen for; default `doubts`."""
        self.voice, self.listener, self.tries, self.enough, self.find = voice, listener, tries, enough, find or doubts
        self.kind, self.limits, self.first, self.longest = voice.kind, voice.limits, voice.first, voice.longest
        self.known: dict[str, Any] = {}          # phones of a word -> the form that was obeyed
        self.last = threading.local()            # .verdict of the last phrase of this thread, for tools

    def key(self, phrase: Phrase, forms: Mapping[int, Any] = {}) -> str:
        return "checked|" + self.voice.key(phrase, forms)

    def forms(self, word: Spoken):
        return self.voice.forms(word)

    def render(self, phrase: Phrase, p: Prosody, forms: Mapping[int, Any] = {}) -> Raw:
        asked = self.find(phrase)
        now = dict(forms) or {d.at: f for d in asked if (f := self.known.get(phrase.words[d.at].said)) is not None}
        if not asked:
            self.last.verdict = Verdict({})
            return self.voice.render(phrase, p, now)
        raw = self._render(phrase, p, now)
        best = self.judge(raw, phrase, asked) if raw else {d.at: -np.inf for d in asked}
        tried: dict[int, int] = {}
        tries = 1
        while tries < self.tries:
            open_ = [i for i, m in best.items() if m < self.enough and tried.get(i, 0) < len(self.voice.forms(phrase.words[i]))]
            if not open_:
                break
            at = min(open_, key=lambda i: (tried.get(i, 0), best[i]))                 # the worst word first, in turns
            form = self.voice.forms(phrase.words[at])[tried.get(at, 0)]
            tried[at] = tried.get(at, 0) + 1
            tries += 1
            new = self._render(phrase, p, now | {at: form})
            if new is None:
                continue
            margins = self.judge(new, phrase, asked)
            if _score(margins, self.enough) > _score(best, self.enough):
                raw, best, now = new, margins, now | {at: form}
        if raw is None:
            raise SynthesisError("the voice did not reach the end of the phrase")
        for i, form in now.items():
            if best.get(i, -1.0) >= self.enough:
                self.known[phrase.words[i].said] = form
        self.last.verdict = Verdict(best, tries)
        return raw

    def _render(self, phrase: Phrase, p: Prosody, forms: Mapping[int, Any]) -> Raw | None:
        try:
            return self.voice.render(phrase, p, forms)
        except SynthesisError:
            return None

    def judge(self, raw: Raw, phrase: Phrase, asked: list[Doubt]) -> dict[int, float]:
        heard = self.listener.hear(raw.audio, raw.rate)
        words = [w.said for w in phrase.words]
        candidates = [words] + [[*words[: d.at], o, *words[d.at + 1 :]] for d in asked for o in d.others]
        s = self.listener.scores(heard, candidates)
        out: dict[int, float] = {}
        k = 1
        for d in asked:
            out[d.at] = float(s[0] - s[k : k + len(d.others)].max())
            k += len(d.others)
        return out


def _score(margins: Mapping[int, float], enough: float) -> tuple[int, float]:
    """More words right, then more certainty; what is above `enough` does not count twice."""
    return sum(m > 0 for m in margins.values()), sum(min(m, enough) for m in margins.values())


def doubts(phrase: Phrase) -> list[Doubt]:
    out = []
    for i, w in enumerate(phrase.words):
        others = {}
        if w.source is None:
            others = dict.fromkeys(r + w.ezafe for r in rivals(w.phones))
        elif not w.phones.startswith("?ast"):
            others = dict.fromkeys(r.phones + w.ezafe for r in w.source.readings if r.scores.get("lex", 0.0) > RARE)
        if w.phones[-1] != "e":                                                       # after -e nobody hears an ezafe
            after = phrase.words[i + 1] if i + 1 < len(phrase.words) else None
            if w.ezafe:
                others[w.phones] = None
            elif after and w.brk is Break.NONE and w.stress >= 0 and after.stress >= 0:
                others[w.phones + ezafe_form(w.phones)] = None
        mine = fold(w.said)
        if found := tuple(o for o in others if fold(o) != mine):
            out.append(Doubt(i, found))
    return out


__all__ = ["Checked", "Doubt", "Verdict", "doubts"]
