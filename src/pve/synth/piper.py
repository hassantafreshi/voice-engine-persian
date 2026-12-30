"""Persian voices exported by Piper (VITS), given phoneme ids. Neither Piper nor espeak-ng is needed.

The length of every phone is opened by `graph.open_piper`. The melody is the voice's own: such a graph has no F0
input, and changing the pitch afterwards with a vocoder cost 0.6 MOS, so `pitch` is made by resampling (the length is
corrected beforehand) and kept within 1.5 semitones, because the timbre moves along. `range`, `tail` and the rise of a question do
nothing here; the question mark itself lifts the end by about 1.4 semitones.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ..codegen.phones_piper import Form, forms, ids, symbols
from ..codegen.phones_speech import Spoken
from .audio import resample
from .base import Phrase, Raw, SynthesisError, fixed_noise, read_variants, session
from .graph import open_piper
from .style import Limits, Prosody

MARKS = ",.?!;:"
MAX_FRAMES = 3000                        # 35 s at 22.05 kHz


class Piper:
    kind = "piper"
    first, longest = 6, 18
    limits = Limits(speed=(0.8, 1.15), pitch=(-1.5, 1.5), range=(1.0, 1.0))

    def __init__(self, model: Path, speaker: int | None = None, name: str = "", variants: Mapping[str, Form] | None = None):
        table = json.loads(model.with_name(model.name + ".json").read_text("utf-8"))
        self.table, self.rate, self.hop = table["phoneme_id_map"], int(table["audio"]["sample_rate"]), int(table.get("hop_length", 256))
        self.noise_scale, self.noise_w = min(0.5, table["inference"]["noise_scale"]), min(0.333, table["inference"]["noise_w"])
        self.session = session(open_piper(model.read_bytes()))
        self.speaker = speaker if any(i.name == "sid" for i in self.session.get_inputs()) else None
        self.noise = fixed_noise(MAX_FRAMES * 192 + 8)
        self.variants = dict(variants) if variants is not None else read_variants(name, Form)

    def key(self, phrase: Phrase, forms: Mapping[int, Form] = {}) -> str:
        s = symbols(phrase.words, phrase.mark, self.variants, forms)
        return f"{''.join(s.symbols)}|{s.silent}{s.hold or ''}|{[n for n, w in enumerate(phrase.words) if w.emphasis]}|{self._seed(forms)}"

    def forms(self, word: Spoken) -> list[Form]:
        return forms(word)

    @staticmethod
    def _seed(forms: Mapping[int, Form]) -> int:
        return max((f.seed for f in forms.values()), default=0)

    def render(self, phrase: Phrase, p: Prosody, forms: Mapping[int, Form] = {}) -> Raw:
        s = symbols(phrase.words, phrase.mark, self.variants, forms)
        x, origin = ids(s, self.table)
        shift = 2.0 ** (p.pitch / 12)
        length = np.array([self._length(s, k, phrase, p) for k in origin], np.float32)
        feed = {"input": np.array([x], np.int64), "input_lengths": np.array([len(x)], np.int64), "noise": self.noise[self._seed(forms) :], "dur_mul": length[None, None],
                "scales": np.array([self.noise_scale, shift / p.speed, self.noise_w], np.float32)}
        if self.speaker is not None:
            feed["sid"] = np.array([self.speaker], np.int64)
        audio, frames = self.session.run(["output", "frames"], feed)
        frames = frames.reshape(-1)
        if frames.sum() >= MAX_FRAMES:
            raise SynthesisError("the phrase is longer than this voice can say in one piece")
        at = np.concatenate([[0], np.cumsum(frames)]) * self.hop / self.rate / shift
        spans = []
        for w in range(len(phrase.words)):
            mine = [i for i, k in enumerate(origin) if k >= 0 and s.word[k] == w]
            spans.append((float(at[mine[0]]), float(at[mine[-1] + 1])))
        audio = audio.reshape(-1)
        if shift != 1.0:
            audio = resample(audio, self.rate, self.rate, 1 / shift)
        return Raw(audio, self.rate, spans)

    @staticmethod
    def _length(s, k: int, phrase: Phrase, p: Prosody) -> float:
        if k < 0:
            return 1.0
        if k in s.silent:
            return 0.0
        if s.symbols[k] in MARKS:
            return p.pause
        w, i = s.word[k], s.phone[k]
        if w < 0:
            return 1.0
        word = phrase.words[w]
        at = word.stress if word.stress >= 0 else -2
        x = s.hold.get(k, 1.0) * (p.vowel if i == at else 1.0)
        if word.emphasis:
            x *= 1.3 if i == at else 1.1
        if phrase.last and w == len(phrase.words) - 1 and i >= max((n for n, c in enumerate(word.said) if c in "aeoAiu"), default=0):
            x *= p.final
        return x


__all__ = ["Piper"]
