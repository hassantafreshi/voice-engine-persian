"""Readings for words no dictionary and no morphology knows.

`RuleGuesser` writes the short vowels into the letters. Each letter becomes one chunk (its consonant with
the vowel after it, or a vowel); the chunk is scored from the letters around it with statistics of the CC0
word list (`data/guess.tsv`, made by tools/lexicon/train_guess.py), and only sequences that make Persian
syllables (CV, CVC, CVCC) survive. The Arabic word patterns are a second, independent opinion: a word
that has the letters of مفاعله or استفعال gets a bonus for being read that way.

Any other guesser with the same `guess` method can take its place or stand behind it (`NeuralGuesser`).
"""
from __future__ import annotations

import math
import mmap
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..phonemes import is_valid
from .spelling import ZWNJ, _chunks, alignments, consistent, well_formed


class Guesser(Protocol):
    def guess(self, word: str, n: int = 5) -> list[tuple[str, float]]:
        """Up to `n` (phones, natural-log probability) for a folded spelling, best first."""


V = "aeoAiu"
# Letters of a pattern: digits are the root consonants (1 2 3), everything else stands for itself.
PATTERNS = [(re.compile("^" + "".join("([بتثجحخدذرزسشصضطظعغفقکلمنهوی])" if c in "123" else c for c in let) + "$"), ph) for let, ph in (
    ("م1ا2ه3", "mo1A2e3e"), ("م1ا23ه", "mo1A2e3e"), ("م1ا23ات", "mo1A2e3At"), ("ت12ی3", "ta12i3"), ("ت12ی3ات", "ta12i3At"),
    ("ا1ت2ا3", "?e1te2A3"), ("ا1ت2ا3ی", "?e1te2A3i"), ("ا1ت2ا3ات", "?e1te2A3At"), ("است12ا3", "?este12A3"),
    ("است1ا2ه", "?este1A2e"), ("ان1 2ا3".replace(" ", ""), "?en1e2A3"), ("ا12ا3", "?e12A3"), ("ا12ا3", "?a12A3"),
    ("م12و3", "ma12u3"), ("م12و3ه", "ma12u3e"), ("م12و3ی", "ma12u3i"), ("ت1ا23", "ta1A2o3"), ("مت1ا23", "mota1A2e3"),
    ("مست123", "mosta12e3"), ("م1ت23", "mo1ta2e3"), ("مت123", "mota1a22e3"), ("من123", "mon1a2e3"),
    ("م123", "mo1a22e3"), ("م123", "ma12a3"), ("م123", "mo12e3"), ("1ا23", "1A2e3"), ("1ا23ه", "1A2e3e"),
    ("12ی3", "1a2i3"), ("12ی3ه", "1a2i3e"), ("1و2 3".replace(" ", ""), "1ow2a3"), ("م1ا2ی3", "ma1A2i3"), ("1وا23", "1avA2e3"),
    ("ت123", "ta1a22o3"), ("12ا3", "1e2A3"), ("12و3", "1o2u3"), ("م12 3ه".replace(" ", ""), "ma12a3e"), ("12ا3ت", "1e2A3at"),
)]
_ROOT = {"ب": "b", "ت": "t", "ث": "s", "ج": "j", "ح": "h", "خ": "x", "د": "d", "ذ": "z", "ر": "r", "ز": "z", "س": "s", "ش": "S",
         "ص": "s", "ض": "z", "ط": "t", "ظ": "z", "ع": "?", "غ": "q", "ف": "f", "ق": "q", "ک": "k", "ل": "l", "م": "m", "ن": "n",
         "ه": "h", "و": "v", "ی": "y"}


def by_pattern(word: str) -> list[str]:
    """Readings of the Arabic patterns whose letters `word` has."""
    out = []
    for rx, ph in PATTERNS:
        m = rx.match(word)
        if m:
            root = [_ROOT[c] for c in m.groups()]
            out.append("".join(root[int(c) - 1] if c in "123" else c for c in ph))
    return out


def contexts(word: str, i: int, prev: str) -> list[str]:
    """Keys from the most specific to the least: letters around i, with the shape of the chunk before it."""
    w = f"  ^{word}$   "
    j = i + 3
    before = "-" if i == 0 else "V" if prev[-1:] in tuple(V) else "C"
    return [f"5{w[j - 2 : j + 4]}{before}{prev[-1:]}", f"4{w[j - 2 : j + 3]}{before}", f"3{w[j - 1 : j + 3]}{before}",
            f"2{w[j - 1 : j + 2]}{before}", f"1{w[j]}{w[j + 1]}{before}", f"0{w[j]}"]


class RuleGuesser:
    BONUS = 1.5            # natural-log units for a reading that follows an Arabic pattern

    def __init__(self, path: Path):
        with path.open("rb") as f:
            self._data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self._ends = np.flatnonzero(np.frombuffer(self._data, dtype=np.uint8) == 10).astype(np.uint32)
        self._row = lru_cache(maxsize=20_000)(self._read)
        self._p = lru_cache(maxsize=50_000)(self._chunk_logp)

    def _read(self, key: str) -> dict[str, int] | None:
        k = key.encode() + b"\t"
        lo, hi, n, data, ends = 0, len(self._ends), len(k), self._data, self._ends
        while lo < hi:
            mid = (lo + hi) >> 1
            s = int(ends[mid - 1]) + 1 if mid else 0
            if data[s : s + n] < k:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(ends):
            return None
        s = int(ends[lo - 1]) + 1 if lo else 0
        if data[s : s + n] != k:
            return None
        out = {}
        for item in data[s + n : int(ends[lo])].decode().split(" "):
            chunk, count = item.split(":")
            out[chunk] = int(count)
        return out

    def _chunk_logp(self, keys: tuple[str, ...], options: tuple[str, ...]) -> dict[str, float]:
        """Interpolated from the general to the specific context (Witten-Bell)."""
        p = {c: 1.0 / len(options) for c in options}
        for key in reversed(keys):
            row = self._row(key)
            if not row:
                continue
            total, kinds = sum(row.values()), len(row)
            lam = total / (total + kinds)
            for c in options:
                p[c] = (1 - lam) * p[c] + lam * row.get(c, 0) / total
        return {c: math.log(x) for c, x in p.items() if x > 1e-6}

    def score(self, word: str, phones: str) -> float | None:
        """Natural-log probability of a reading that somebody else proposes, before `guess` normalises; None: the letters do not fit."""
        best = None
        for al in alignments(word, phones, 6):
            total, prev = 0.0, ""
            for i, chunk in enumerate(al):
                if word[i] == ZWNJ:
                    continue
                p = self._p(tuple(contexts(word, i, prev)), _chunks(word[i], i, word))
                total += p.get(chunk, -12.0)
                prev = chunk or prev
            best = total if best is None or total > best else best
        return best

    def guess(self, word: str, n: int = 5) -> list[tuple[str, float]]:
        beam: list[tuple[float, str, str]] = [(0.0, "", "")]
        for i, letter in enumerate(word):
            if letter == ZWNJ:
                continue
            options = _chunks(letter, i, word)
            grown: dict[str, tuple[float, str, str]] = {}
            for score, ph, prev in beam:
                for chunk, lp in self._p(tuple(contexts(word, i, prev)), options).items():
                    new = ph + chunk
                    if not _possible(new, chunk, ph, letter):
                        continue
                    s = score + lp
                    if new not in grown or grown[new][0] < s:
                        grown[new] = (s, new, chunk or prev)
            beam = sorted(grown.values(), reverse=True)[:24]
            if not beam:
                return _spelled(word)
        good = {ph: s for s, ph, _ in beam if well_formed(ph) and is_valid(ph)}
        for ph in by_pattern(word):
            if consistent(word, ph) and well_formed(ph):
                good[ph] = good.get(ph, min(good.values(), default=0.0) - 1.0) + self.BONUS
        if not good:
            return _spelled(word)
        best = sorted(good.items(), key=lambda x: -x[1])[:n]
        total = best[0][1] + math.log(sum(math.exp(s - best[0][1]) for _, s in best))
        return [(ph, s - total) for ph, s in best]


def _spelled(word: str) -> list[tuple[str, float]]:
    """The last resort for a string that is no word («خخخخ», «دئوهآجح»): something that can be said."""
    out = ""
    for i, letter in enumerate(word):
        options = () if letter == ZWNJ else _chunks(letter, i, word)
        after = [c for c in options if c and not _unsayable(out + c) and c != "w"]
        out += next((c for c in after if c[-1] == "e"), after[0] if after else "")
    return [(out or "?e", 0.0)]


_BAD, _ONSET = re.compile(r"[aeoAiu]{2}|[^aeoAiu]{4}"), re.compile(r"[^aeoAiu]{2}")


def _unsayable(phones: str) -> bool:
    """No Persian word goes on from here: two vowels or four consonants in a row at the end, or two consonants at the start."""
    return bool(_BAD.search(phones[-6:]) or _ONSET.match(phones))


def _possible(new: str, chunk: str, before: str, letter: str) -> bool:
    if chunk == "" and letter == "ه" and before[-1:] not in ("e", "a"):
        return False
    if letter == "و" and chunk == "w" and before[-1:] != "o":
        return False
    return not _unsayable(new)


class NeuralGuesser:
    """A character-level sequence model (persian-g2p-tiny, MIT, or any ByT5 fine-tune with its output format).

    Slow (hundreds of milliseconds a word on a small CPU), so it is off unless it is asked for; `inner` answers
    when the model's reading does not fit the spelling. Needs `transformers` and `torch`, imported on first use.
    """

    def __init__(self, model_dir: Path | str, inner: Guesser, beams: int = 4):
        self.model_dir, self.inner, self.beams = str(model_dir), inner, beams
        self._model: Any = None
        self._tokenizer: Any = None

    def guess(self, word: str, n: int = 5) -> list[tuple[str, float]]:
        if self._model is None:
            from transformers import AutoTokenizer, T5ForConditionalGeneration

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
            self._model = T5ForConditionalGeneration.from_pretrained(self.model_dir, local_files_only=True).eval()
        enc = self._tokenizer([word], return_tensors="pt")
        out = self._model.generate(**enc, num_beams=self.beams, num_return_sequences=min(n, self.beams), max_new_tokens=64,
                                   output_scores=True, return_dict_in_generate=True)
        texts = self._tokenizer.batch_decode(out.sequences, skip_special_tokens=True)
        found: dict[str, float] = {}
        for text, score in zip(texts, out.sequences_scores.tolist()):
            ph = re.sub(r"[-\s]", "", text)
            ph = "?" + ph if ph[:1] in tuple(V) else ph
            if is_valid(ph) and consistent(word, ph):
                found.setdefault(ph, score * max(1, len(ph)))
        if not found:
            return self.inner.guess(word, n)
        best = max(found.values())
        total = math.log(sum(math.exp(s - best) for s in found.values())) + best
        return sorted(((p, s - total) for p, s in found.items()), key=lambda x: -x[1])[:n]
