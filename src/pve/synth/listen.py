"""Listens to a rendered phrase and tells which of several readings was said. A development tool, not part of the engine.

A phoneme recogniser (CTC) gives for every 20 ms the probability of every phone. The score of a candidate is the
probability of the WHOLE phrase with that candidate in it; two candidates share everything but the word in question,
so the difference of their scores, in nats, is evidence about that word alone ("margin").

The recogniser is loaded from a directory that the caller names ($PVE_VERIFIER); none is shipped or downloaded:
    model.onnx + tokens.txt    a ZIPA zipformer (one token per IPA letter; weights CC-BY-NC-SA: for research and tests only)
    m.int8.onnx + vocab.json   wav2vec2-xlsr-53-espeak-cv-ft exported to ONNX (Apache-2.0; weaker on a against e)

Trust: on human speech the right reading wins in 84 % of single-vowel choices, in 97 % when the margin is at least
CONFIDENT; an ezafe is told from none in 92 to 94 %, 98 % when confident; after a word that ends in -e it cannot be heard.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..phonemes import VOWELS, ezafe_form
from .audio import resample

CONFIDENT = 2.0
_IPA = {"a": "a æ ɐ aː ä a. a.ː æː", "e": "e ɛ ɪ eː e̞ ɛː e:", "o": "o ɔ ʊ oː o̞ oʊ o: əʊ", "A": "ɑ ɒ ɑː ɒː ɑ:", "i": "i iː i: ɨ", "u": "u uː u: ʉ ʉː", "p": "p pʰ pː", "b": "b bː",
        "t": "t tʰ t̪ tː t̪ʰ", "d": "d d̪ dː ð", "k": "k kʰ c kː cʰ", "g": "g ɡ ɡː ɟ", "q": "ɣ q ɢ ʁ qː", "?": "ʔ ʕ", "f": "f fː", "v": "v ʋ", "s": "s sː θ", "z": "z zː", "S": "ʃ ʃː ɕ ʂ",
        "Z": "ʒ", "x": "x χ xʲ", "h": "h ħ ɦ", "C": "tʃ tʃʰ tɕ tʃː", "j": "dʒ dʒː dʑ ɟʝ", "m": "m mː", "n": "n ŋ n̪ nː ɲ", "l": "l lː ɫ", "r": "ɾ r ɹ rː r̝", "y": "j ʲ jː"}


def fold(phones: str) -> str:
    """What a recogniser can hear: no doubled consonants, "ow" as o, no glottal stop where a word begins."""
    p = phones.replace("w", "")
    if p[:1] == "?" and p[1:2] in tuple(VOWELS):
        p = p[1:]
    return re.sub(r"(.)\1+", r"\1", p)


class Listener:
    def __init__(self, folder: Path | str, intra: int = 1):
        from .base import session

        folder = Path(folder)
        self.letters = (folder / "tokens.txt").exists()
        if self.letters:
            rows = [x.split() for x in (folder / "tokens.txt").read_text("utf-8").splitlines()]
            table = {r[0]: int(r[1]) for r in rows if len(r) == 2}
            model = next(p for p in (folder / "model.onnx", folder / "model.int8.onnx") if p.exists())
        else:
            table = json.loads((folder / "vocab.json").read_text("utf-8"))
            model = next(p for p in (folder / "m.int8.onnx", folder / "model.onnx", folder / "m.onnx") if p.exists())
        self.session = session(model, intra=intra)
        self.blank = 0 if self.letters else table["<pad>"]
        self.groups: list[list[int]] = []
        self.column: dict[str, tuple[int, ...]] = {}
        spell = {"C": ("t", "S"), "j": ("d", "Z")} if self.letters else {}
        for phone, names in _IPA.items():
            if phone not in spell:
                self.column[phone] = (len(self.groups) + 1,)
                self.groups.append([table[x] for x in names.split() if x in table])
        for phone, parts in spell.items():
            self.column[phone] = tuple(self.column[x][0] for x in parts)
        self.column["A?"] = (len(self.groups) + 1,)            # /A/ is [ɒ] and is often written o by a recogniser: either counts

    def hear(self, audio: np.ndarray, rate: int) -> np.ndarray:
        """[frames, 1 + phones + 1] probabilities: blank, each phone, "A or o"."""
        x = resample(audio, rate, 16000)
        if self.letters:
            f = fbank(x)
            raw = self.session.run(None, {"x": f[None], "x_lens": np.array([len(f)], np.int64)})[0][0].astype(np.float64)
            p = np.exp(raw)
        else:
            x = (x - x.mean()) / (x.std() + 1e-7)
            raw = self.session.run(None, {self.session.get_inputs()[0].name: x[None].astype(np.float32)})[0][0].astype(np.float64)
            p = np.exp(raw - raw.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
        cols = [p[:, self.blank]] + [p[:, g].sum(1) for g in self.groups]
        cols.append(cols[self.column["A"][0]] + cols[self.column["o"][0]])
        return np.stack(cols, 1) + 1e-9

    def _spell(self, words: Sequence[str]) -> list[int]:
        out: list[int] = []
        for w in words:
            for c in fold(w):
                for k in self.column["A?" if c == "A" else c]:
                    if not out or out[-1] != k:                # a sound that ends one word and begins the next is one sound
                        out.append(k)
        return out

    def scores(self, heard: np.ndarray, candidates: Sequence[Sequence[str]]) -> np.ndarray:
        """Log-probability of each candidate, a candidate being the words of the whole phrase as said."""
        seqs = [self._spell(c) for c in candidates]
        size = 2 * max(map(len, seqs)) + 1
        state = np.zeros((len(seqs), size), np.int64)
        skip = np.zeros((len(seqs), size), bool)
        for k, s in enumerate(seqs):
            state[k, 1 : 2 * len(s) : 2] = s
            skip[k, 3 : 2 * len(s) : 2] = [a != b for a, b in zip(s, s[1:])]
        a = np.zeros((len(seqs), size))
        a[:, :2] = heard[0][state[:, :2]]
        total = np.zeros(len(seqs))
        for row in heard[1:]:
            b = a.copy()
            b[:, 1:] += a[:, :-1]
            b[:, 2:] += np.where(skip[:, 2:], a[:, :-2], 0.0)
            a = b * row[state]
            norm = a.sum(1, keepdims=True) + 1e-300
            a /= norm
            total += np.log(norm[:, 0])
        ends = np.array([2 * len(s) for s in seqs])
        last = a[np.arange(len(seqs)), ends] + a[np.arange(len(seqs)), ends - 1]
        return total + np.log(last + 1e-300)

    def choose(self, heard: np.ndarray, words: Sequence[str], at: int, readings: Sequence[str]) -> tuple[int, float]:
        """(which of `readings` was said as word `at`, margin to the next best). `words` holds the phrase as asked for."""
        s = self.scores(heard, [[*words[:at], r, *words[at + 1 :]] for r in readings])
        order = np.argsort(-s)
        return int(order[0]), float(s[order[0]] - s[order[1]]) if len(s) > 1 else float("inf")

    def ezafe(self, heard: np.ndarray, words: Sequence[str], at: int, bare: str) -> float:
        """Log-odds that an ezafe follows the word `bare` at place `at`."""
        s = self.scores(heard, [[*words[:at], x, *words[at + 1 :]] for x in (bare + ezafe_form(bare), bare)])
        return float(s[0] - s[1])

    def decode(self, heard: np.ndarray) -> str:
        names = {v[0]: k for k, v in self.column.items() if len(v) == 1 and k != "A?"}
        best = heard[:, :-1].argmax(1)
        out = "".join(names[k] for k, before in zip(best, [-1, *best[:-1]]) if k != before and k)
        return out.replace("tS", "C").replace("dZ", "j")


def rivals(phones: str) -> list[str]:
    """The word with each of its short vowels exchanged: what a voice says instead when it guesses."""
    return [phones[:i] + v + phones[i + 1 :] for i, c in enumerate(phones) if c in "aeo" and phones[i + 1 : i + 2] != "w" for v in "aeo" if v != c]


def errors(want: str, got: str) -> int:
    row = list(range(len(got) + 1))
    for i, a in enumerate(want, 1):
        before, row[0] = row[0], i
        for j, b in enumerate(got, 1):
            before, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, before + (a != b))
    return row[-1]


# ------------------------------------------------------------------------------------------------ features
@lru_cache(maxsize=1)
def _mel(bins: int = 80, low: float = 20.0, high: float = 7600.0, size: int = 512, rate: int = 16000) -> np.ndarray:
    mel = lambda f: 1127.0 * np.log1p(np.asarray(f) / 700.0)                          # noqa: E731
    edges = mel(low) + np.arange(bins + 2) * (mel(high) - mel(low)) / (bins + 1)
    m = mel(np.arange(size // 2) * rate / size)
    up = (m[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - m[None]) / (edges[2:] - edges[1:-1])[:, None]
    return np.maximum(0, np.minimum(up, down))


def fbank(x: np.ndarray) -> np.ndarray:
    """Kaldi's 80-bin log-mel features at 16 kHz: 25 ms Povey window every 10 ms, reflected edges, no dither."""
    width, hop = 400, 160
    n = (len(x) + hop // 2) // hop
    at = np.arange(n)[:, None] * hop + hop // 2 - width // 2 + np.arange(width)[None]
    at = np.where(at < 0, -at - 1, at)
    at = np.where(at >= len(x), 2 * len(x) - 1 - at, at)
    f = x.astype(np.float64)[np.clip(at, 0, len(x) - 1)]
    f -= f.mean(1, keepdims=True)
    f = np.concatenate([f[:, :1] * (1 - 0.97), f[:, 1:] - 0.97 * f[:, :-1]], 1)
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(width) / (width - 1))) ** 0.85
    power = np.abs(np.fft.rfft(f * window, 512)[:, :256]) ** 2
    return np.log(np.maximum(power @ _mel().T, 1.1920928955078125e-07)).astype(np.float32)


__all__ = ["CONFIDENT", "Listener", "errors", "fbank", "fold", "rivals"]
