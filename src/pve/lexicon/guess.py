"""Readings for words no dictionary and no morphology knows.

The guesser of the engine is `letters.LetterGuesser`. `RuleGuesser` stands behind it for what the model cannot read (letters of
other scripts, very long strings): the Arabic word patterns, so that a word with the letters of مفاعله or استفعال is read that way,
and at the very end something that can be said.

Any other guesser with the same `guess` method can take its place or stand behind it (`NeuralGuesser`).
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Protocol

from ..phonemes import is_valid
from .spelling import ZWNJ, _chunks, consistent, well_formed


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


class RuleGuesser:
    """Without any statistics: the patterns that have the letters of the word, else something that can be said."""

    def guess(self, word: str, n: int = 5) -> list[tuple[str, float]]:
        good = list(dict.fromkeys(p for p in by_pattern(word) if consistent(word, p) and well_formed(p) and is_valid(p)))[:n]
        return [(p, -math.log(len(good))) for p in good] or _spelled(word)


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
