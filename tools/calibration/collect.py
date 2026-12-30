"""Runs the three measurements: the human recording, the engine's reading of the text, the engine's voices."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from acoustic import Listener
from corpus import Segment
from measure import Said, measure
from pve.compiler import Compiler, Options
from pve.ir import Utterance

COST = 5.5             # nats per phone: a recording that fits its text worse than this is not used (see run.py fit)
LOST = 0.35            # share of words of which no known pronunciation fits


@dataclass(slots=True)
class Row:
    segment: Segment
    words: list[Said]
    cost: float
    utterance: Utterance | None = None

    @property
    def lost(self) -> float:
        return sum(w.lost > 0.5 for w in self.words) / max(len(self.words), 1)

    @property
    def fits(self) -> bool:
        return bool(self.words) and self.cost < COST and self.lost <= LOST


def read_wav(path: str) -> np.ndarray:
    import soundfile as sf
    x, rate = sf.read(path, dtype="float32")
    return resample(x if x.ndim == 1 else x.mean(1), rate)


def resample(x: np.ndarray, rate: int) -> np.ndarray:
    if rate == 16000:
        return np.asarray(x, np.float32)
    from math import gcd

    from scipy.signal import resample_poly
    g = gcd(rate, 16000)
    return resample_poly(x, 16000 // g, rate // g).astype(np.float32)


def human(segments: list[Segment], compiler: Compiler, listener: Listener, options: Options | None = None, tick: Callable[[int], None] = lambda n: None) -> list[Row]:
    out = []
    for n, s in enumerate(segments):
        u = compiler.compile(s.text, options)
        words, cost = measure(u, listener.hear(s.id, lambda: read_wav(s.audio)))
        out.append(Row(s, words, cost, u))
        tick(n)
    return out


def engine(rows: list[Row], say: Callable[[Utterance], tuple[np.ndarray, int]], listener: Listener, key: Callable[[Utterance], str],
           tick: Callable[[int], None] = lambda n: None) -> list[Row]:
    """The voice speaks what the compiler decided; the same instrument listens."""
    out = []
    for n, r in enumerate(rows):
        words, cost = measure(r.utterance, listener.hear(key(r.utterance), lambda: resample(*say(r.utterance))))
        out.append(Row(r.segment, words, cost, r.utterance))
        tick(n)
    return out
