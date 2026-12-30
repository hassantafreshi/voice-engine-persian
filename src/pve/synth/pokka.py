"""Pokka Mini (Apache-2.0), an autoregressive voice that reads marked spelling. Needs the package `pokka-tts`.

It sounds livelier than its size, and it is the least obedient voice: what it says is decided by the letters it was
given (codegen.phones_pokka) and by its own habits, so use it with `accurate` when a reading matters. Speed, pitch and
range cannot be asked of it.
"""
from __future__ import annotations

import os
import threading
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ..codegen.phones_pokka import Spelling, forms, text
from ..codegen.phones_speech import Spoken
from .base import Phrase, Raw, SynthesisError, threads
from .style import Limits, Prosody

SEED = 470


class Pokka:
    kind = "pokka"
    first, longest = 7, 24
    limits = Limits(speed=(1.0, 1.0), pitch=(0.0, 0.0), range=(1.0, 1.0))

    def __init__(self, folder: Path, voice: str = "fa", temperature: float = 0.25):
        os.environ.setdefault("RAYON_NUM_THREADS", str(threads()))
        try:
            from pokka import PokkaTTS  # type: ignore[import-untyped]
        except ImportError:
            raise SynthesisError('this voice needs the package pokka-tts: pip install "persian-voice-engine[pokka]"') from None
        self.tts = PokkaTTS.from_pretrained(str(folder), variant="mini", backend="cpu")
        self.voice, self.temperature = self.tts.load_voice(voice), temperature
        self._lock = threading.Lock()                         # one generation at a time: the runtime uses all its threads for it

    def key(self, phrase: Phrase, forms: Mapping[int, Spelling] = {}) -> str:
        t = text(phrase.words, phrase.mark, forms)
        return f"{t.text}|{t.seed}"

    def forms(self, word: Spoken) -> list[Spelling]:
        return forms(word)

    def render(self, phrase: Phrase, p: Prosody, forms: Mapping[int, Spelling] = {}) -> Raw:
        t = text(phrase.words, phrase.mark, forms)
        with self._lock:
            audio, info = self.tts.generate(t.text, lang="fa", voice=self.voice, temp=self.temperature, seed=SEED + 101 * t.seed, timestamps=True, max_pause_seconds=0.6 * p.pause)
        if any(c.get("hit_cap") for c in info.get("chunks", ())):
            raise SynthesisError("the voice did not reach the end of the phrase")
        audio = np.asarray(audio, np.float32).reshape(-1)
        return Raw(audio, 24000, _spans(t.spans, info.get("words") or [], len(audio) / 24000))


def _spans(chars: list[tuple[int, int]], heard: list[dict], seconds: float) -> list[tuple[float, float]]:
    """The model's own word times, by characters; a word without one lies between its neighbours."""
    out, at = [], 0.0
    for a, b in chars:
        mine = [w for w in heard if w["char_start"] < b and w["char_end"] > a]
        start = max(at, float(mine[0]["start_s"])) if mine else at
        at = min(seconds, max(start, float(mine[-1]["end_s"]))) if mine else start
        out.append((min(start, seconds), at))
    return out


__all__ = ["Pokka"]
