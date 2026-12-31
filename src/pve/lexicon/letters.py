"""The learned guesser: how a word is said that no dictionary knows, from its letters alone.

`letters.onnx` is a small recurrent tagger (made by tools/lexicon/train_letters.py). It gives every letter a score for each
thing the letter may stand for: its consonant with the short vowel after it, or a vowel; a second table scores which may
follow which. The two make a probability over all readings of the spelling, so that `guess` returns the best ones with
probabilities that can be compared with those of other evidence, and `score` judges a reading that somebody else proposes.

`titles.tsv` holds what a second, larger model read in the titles of Wikipedia, where a name stands beside its Latin
spelling: «مارتینزبرگ» = Martinsburg. It saw both, so it knows more than the letters say; where a word is in that table, the
table has most of the say. It is no dictionary: nobody has checked these readings, and the word keeps its W-GUESS.

Without onnxruntime or without the model `guess.RuleGuesser` answers, which only makes sure that something can be said.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ..phonemes import is_valid
from .guess import Guesser, _possible
from .spelling import CONSONANT, ZWNJ, _chunks, alignments, well_formed
from .store import Shard

_OWN = {**CONSONANT, "و": "v", "ی": "y", "ه": "h", "ع": "?", "ء": "?", "ئ": "?"}
LONGEST = 40
WIDTH = 16                 # readings kept while the word is spelled out
FAR = 14.0                 # natural-log units below the whole at which a beginning is given up
TRUST = 0.9                # say of the table of titles beside the letters


def label(letter: str, chunk: str) -> str:
    """What a chunk is called for the model: "1" stands for the letter's own consonant, so «ب» = be and «ت» = te are one label."""
    c = _OWN.get(letter)
    if c and chunk.startswith(c + c):
        return "11" + chunk[2:]
    return "1" + chunk[1:] if c and chunk[:1] == c else chunk


class _Word:
    """The scores of one spelling: `best[i, y]` of label y at letter i, `rest[i, y]` of everything that can follow it."""

    __slots__ = ("best", "rest", "total")

    def __init__(self, best: np.ndarray, follow: np.ndarray, start: np.ndarray, end: np.ndarray):
        self.best = best
        self.rest = np.zeros_like(best)
        self.rest[-1] = end
        for t in range(len(best) - 2, -1, -1):
            self.rest[t] = _logsum(follow + best[t + 1] + self.rest[t + 1])
        self.total = float(_logsum((start + best[0] + self.rest[0])[None])[0])


def _logsum(a: np.ndarray) -> np.ndarray:
    top = a.max(1, keepdims=True)
    return top[:, 0] + np.log(np.exp(a - top).sum(1))


class LetterGuesser:
    def __init__(self, path: Path, inner: Guesser, titles: Shard | None = None):
        import onnxruntime as ort  # type: ignore[import-untyped]

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self._session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        meta = json.loads(self._session.get_modelmeta().custom_metadata_map["pve"])
        self._ids = {c: i for i, c in enumerate(meta["letters"], 1)}
        self._labels = {y: i for i, y in enumerate(meta["labels"])}
        self._follow, self._start, self._end = (np.array(meta[k], np.float32) for k in ("follow", "start", "end"))
        self.inner, self.titles = inner, titles
        self._word = lru_cache(maxsize=2048)(self._scored)

    @classmethod
    def load(cls, path: Path, inner: Guesser, titles: Shard | None = None) -> Guesser:
        """The learned guesser when its model is there and can run, else `inner`."""
        if not path.exists():
            return inner
        try:
            return cls(path, inner, titles)
        except Exception:  # noqa: BLE001 - no onnxruntime, or a file that it cannot read: its errors share no narrower class
            return inner

    def _scored(self, word: str) -> _Word | None:
        if not 0 < len(word) <= LONGEST or any(c not in self._ids for c in word):
            return None
        out: Any = self._session.run(None, {"letters": np.array([[self._ids[c] for c in word]], np.int64)})[0]
        return _Word(out[0], self._follow, self._start, self._end)

    def _titled(self, word: str) -> dict[str, float]:
        """What the table of titles says; its shares leave room for what the other model was not sure of."""
        return {e.phones: TRUST * e.weight for e in self.titles.get(word)} if self.titles else {}

    def score(self, word: str, phones: str) -> float | None:
        """Natural-log probability of a reading; None: the letters do not fit."""
        w = self._word(word)
        if w is None:
            judge = getattr(self.inner, "score", None)
            return judge(word, phones) if judge else None
        found = [s for al in alignments(word, phones, 6) if (s := self._along(word, w, al)) is not None]
        if not found:
            return None
        told = self._titled(word)
        p = sum(math.exp(max(s, -700.0)) for s in found)
        return max(math.log(told.get(phones, 0.0) + (1.0 - sum(told.values())) * p + 1e-300), -40.0)

    def _along(self, word: str, w: _Word, chunks: tuple[str, ...]) -> float | None:
        total, before = -w.total, -1
        for i, chunk in enumerate(chunks):
            y = self._labels.get(label(word[i], chunk))
            if y is None:
                return None
            total += float(w.best[i, y]) + float(self._start[y] if before < 0 else self._follow[before, y])
            before = y
        return total + float(self._end[before])

    def guess(self, word: str, n: int = 5) -> list[tuple[str, float]]:
        w = self._word(word)
        found = self._spell(word, w) if w is not None else {}
        told = self._titled(word)
        if not found and not told:
            return self.inner.guess(word, n)
        left = 1.0 - sum(told.values())
        out = {ph: told.get(ph, 0.0) + left * found.get(ph, 0.0) for ph in told.keys() | found.keys()}
        best = sorted(out.items(), key=lambda x: (-x[1], x[0]))[:n]
        total = sum(out.values())
        return [(ph, math.log(max(p / total, 1e-300))) for ph, p in best]

    def _spell(self, word: str, w: _Word) -> dict[str, float]:
        """The probable readings that make Persian syllables, with their probabilities."""
        beam: list[tuple[float, float, str, int]] = [(0.0, 0.0, "", -1)]           # so far, with what follows, phones, last label
        for i, letter in enumerate(word):
            options = [(self._labels[name], c) for c in dict.fromkeys(_chunks(letter, i, word)) if (name := label(letter, c)) in self._labels]
            grown: dict[tuple[str, int], tuple[float, float, str, int]] = {}
            rest = w.rest[i]
            for so_far, _, ph, before in beam:
                step = w.best[i] + (self._start if before < 0 else self._follow[before])
                for y, chunk in options:
                    s = so_far + float(step[y])
                    whole = s + float(rest[y])
                    if whole < w.total - FAR:
                        continue
                    new = ph + chunk
                    if letter != ZWNJ and not _possible(new, chunk, ph, letter):
                        continue
                    old = grown.get((new, y))
                    if old is None or old[0] < s:
                        grown[new, y] = (s, whole, new, y)
            beam = sorted(grown.values(), key=lambda x: -x[1])[:WIDTH]
        out: dict[str, float] = {}
        for _, whole, ph, _ in beam:
            if well_formed(ph) and is_valid(ph):
                out[ph] = out.get(ph, 0.0) + math.exp(whole - w.total)
        return out
