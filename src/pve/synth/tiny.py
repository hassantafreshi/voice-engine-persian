"""tiny-ava v2 (CC-BY-4.0): 34 MB, 24 kHz, the voices parisa and mana.

Speed, pitch and size of the melody are inputs of the published graph; the length of every phone and a bend of the
melody on every phone are opened by `graph.open_tiny`. Everything is decided before the one run of the model.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..codegen.phones_speech import Spoken
from ..codegen.phones_tiny import MARKS, Tokens, Variant, forms, tokens
from ..phonemes import VOWELS
from .base import Phrase, Raw, SynthesisError, fixed_noise, read_variants, session, threads
from .graph import open_tiny
from .style import SEMITONE, Limits, Prosody

_VOWEL = {"ɑ" if c == "A" else c for c in VOWELS}


@lru_cache(maxsize=2)
def _model(path: Path, intra: int):
    """One session serves both voices."""
    return session(open_tiny(path.read_bytes()), intra=intra)


class TinyAva:
    kind = "tiny-ava"
    first, longest = 9, 24
    limits = Limits()

    def __init__(self, model: Path, speaker: str, variants: Mapping[str, Variant] | None = None):
        self.speaker = speaker
        table = json.loads(model.with_suffix(".json").read_text("utf-8"))
        self.ids = {s: i for i, s in enumerate(table["symbols"])}
        self.voice, self.rate, self.hop = table["voices"].index(speaker), int(table["sample_rate"]), int(table["hop"])
        self.max_tokens, self.max_frames = int(table["max_tokens"]), int(table["max_frames"])
        self.session = _model(model, threads())
        self.noise = fixed_noise(self.max_frames * self.hop)
        self.variants = dict(variants) if variants is not None else read_variants(speaker, Variant)

    def key(self, phrase: Phrase, forms: Mapping[int, Variant] = {}) -> str:
        t = tokens(phrase.words, phrase.mark, self.variants, forms)
        stressed = [n for n, w in enumerate(phrase.words) if w.emphasis]
        return f"{' '.join(t.symbols)}|{''.join(map(str, t.stress))}|{t.silent}{t.hold or ''}|{stressed}|{phrase.rises}"

    def forms(self, word: Spoken) -> list[Variant]:
        return forms(word)

    def render(self, phrase: Phrase, p: Prosody, forms: Mapping[int, Variant] = {}) -> Raw:
        t = tokens(phrase.words, phrase.mark, self.variants, forms)
        n = len(t.symbols)
        if n > self.max_tokens:
            raise SynthesisError(f"a phrase of {n} phones is too long for this voice")
        length, start, end = self._plan(t, phrase, p)
        one = lambda x: np.array([x], np.float32)                                      # noqa: E731
        audio, frames = self.session.run(["audio", "durations"], {
            "tokens": np.array([[self.ids[s] for s in t.symbols]], np.int64), "stress": np.array([t.stress], np.int64), "voice": np.array([self.voice], np.int64),
            "speed": one(p.speed), "pitch_shift": one(p.pitch * SEMITONE), "pitch_range": one(p.range), "dur_mul": length[None], "f0_from": start[None],
            "f0_to": end[None], "noise": self.noise})
        frames = frames.reshape(-1)
        if frames.sum() >= self.max_frames:
            raise SynthesisError("the phrase is longer than this voice can say in one piece")
        at = np.concatenate([[0], np.cumsum(frames)]) * self.hop / self.rate
        spans = [(0.0, 0.0)] * len(phrase.words)
        for w in range(len(spans)):
            mine = [i for i, x in enumerate(t.word) if x == w]
            if mine:
                spans[w] = (float(at[mine[0]]), float(at[mine[-1] + 1]))
        return Raw(audio.reshape(-1), self.rate, spans)

    def _plan(self, t: Tokens, phrase: Phrase, p: Prosody) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(length factor, offset of log F0 at the start, at the end) of every token."""
        n = len(t.symbols)
        length, start, end = np.ones(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32)
        vowels = [i for i, s in enumerate(t.symbols) if s in _VOWEL]
        for i, s in enumerate(t.symbols):
            if i in t.silent:
                length[i] = 0.0
            elif s in MARKS:
                length[i] = p.pause
            elif t.stress[i] == 1 and s in _VOWEL:
                length[i] = p.vowel
            length[i] *= t.hold.get(i, 1.0)
        if vowels and phrase.last:
            for i in range(vowels[-1], n - 1):
                if t.symbols[i] not in MARKS and i not in t.silent:
                    length[i] *= p.final
        for w, word in enumerate(phrase.words):
            if word.emphasis:
                self._accent(t, w, p, length, start, end)
        if phrase.rises and vowels:                           # up through the last vowel, and held
            i = vowels[-1]
            length[i] *= 1.25
            end[i] += p.rise * SEMITONE
            start[i + 1 :] += p.rise * SEMITONE
            end[i + 1 :] += p.rise * SEMITONE
        elif p.tail and phrase.last:                          # the last quarter of the sentence leans up or down
            place = np.clip((np.arange(n + 1) / n - 0.75) * 4, 0, 1).astype(np.float32) * p.tail * SEMITONE
            start += place[:-1]
            end += place[1:]
        return length, start, end

    @staticmethod
    def _accent(t: Tokens, w: int, p: Prosody, length: np.ndarray, start: np.ndarray, end: np.ndarray) -> None:
        mine = [i for i, x in enumerate(t.word) if x == w]
        peak = next((i for i in mine if t.stress[i] == 1), mine[-1])
        up = p.accent * SEMITONE
        for i in mine:                                        # up to the stressed vowel, down after it
            length[i] *= 1.2 if i == peak else 1.05
            if i < peak:
                start[i] += up * (i - mine[0]) / (peak - mine[0] + 1)
                end[i] += up * (i + 1 - mine[0]) / (peak - mine[0] + 1)
            elif i == peak:
                start[i] += up * (peak - mine[0]) / (peak - mine[0] + 1)
                end[i] += up
            else:
                start[i] += up * (mine[-1] + 1 - i) / (mine[-1] + 1 - peak)
                end[i] += up * (mine[-1] - i) / (mine[-1] + 1 - peak)


__all__ = ["TinyAva"]
