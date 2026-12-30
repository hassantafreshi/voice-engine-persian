"""From lines of phones to sound in chunks: what to say in one go, the output stage, the cache, and working ahead.

The first chunk of a long sentence ends at the first break that gives a short phrase, so the sound of a long text starts
as soon as that of a short one. A cut falls only where the IR has a break, never inside an ezafe chain or a compound
verb. While one chunk is played the next ones are made in a thread. `say` uses the very same chunks: one text has one
sound, streamed or not.
"""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict, deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np

from ..codegen.phones_speech import Line, Spoken
from ..ir import Break
from . import audio as dsp
from .base import Backend, Phrase
from .style import Prosody, Style

NEUTRAL = Style()
COMMA, STOP, PARAGRAPH, TAIL = 0.18, 0.35, 0.70, 0.10       # seconds of silence after a chunk; TAIL ends the whole


@dataclass(frozen=True, slots=True)
class WordTime:
    text: str
    phones: str
    start: float                     # seconds from the beginning of the speech
    end: float
    char_start: int
    char_end: int


@dataclass(slots=True)
class Chunk:
    audio: np.ndarray                # float32, 24 kHz, mono; its pause is included
    words: list[WordTime]
    start: float                     # seconds from the beginning of the speech
    last: bool = False


@dataclass(slots=True)
class Speech:
    """A finished piece of speech."""
    audio: np.ndarray
    words: list[WordTime] = field(default_factory=list)
    rate: int = dsp.RATE

    @property
    def seconds(self) -> float:
        return len(self.audio) / self.rate

    def encode(self, form: str = "wav", rate: int = dsp.RATE) -> bytes:
        return dsp.encode(self.audio, form, rate)

    def save(self, path, rate: int = dsp.RATE) -> None:
        """The format follows the ending of the name: .wav .mp3 .opus .pcm"""
        from pathlib import Path
        path = Path(path)
        form = {"": "wav", "ogg": "opus", "raw": "pcm"}.get(e := path.suffix.lstrip(".").lower(), e)
        path.write_bytes(self.encode(form, rate))


class Cache:
    """Finished phrases, the least recently used thrown out first. Shared by all voices and threads."""

    def __init__(self, megabytes: float = 64):
        self.limit = int(megabytes * 1e6)
        self.size = self.hits = self.misses = 0
        self._d: OrderedDict[bytes, tuple[np.ndarray, list[tuple[float, float]]]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: bytes):
        with self._lock:
            v = self._d.get(key)
            if v is None:
                self.misses += 1
                return None
            self.hits += 1
            self._d.move_to_end(key)
            return v

    def put(self, key: bytes, audio: np.ndarray, spans: list[tuple[float, float]]) -> None:
        if audio.nbytes > self.limit:
            return
        audio.setflags(write=False)
        with self._lock:
            if key in self._d:
                return
            self._d[key] = (audio, spans)
            self.size += audio.nbytes
            while self.size > self.limit:
                _, (old, _) = self._d.popitem(last=False)
                self.size -= old.nbytes

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
            self.size = 0


def phrases(lines: Sequence[Line], first: int, longest: int) -> list[Phrase]:
    """What is said in one go. `first`: words of the first chunk, `longest`: words of any other, both only a wish: where
    the IR allows no break there is none."""
    out: list[Phrase] = []
    for line in lines:
        words, limit = list(line.words), longest if out else first
        while words:
            n = len(words) if len(words) <= limit else _cut(words, limit)
            out.append(Phrase(tuple(words[:n]), line.contour, n == len(words), line.paragraph and n == len(words)))
            words, limit = words[n:], longest
    return out


def _cut(words: list[Spoken], limit: int) -> int:
    """Words up to the best break: the last one within the limit, else the first one after it."""
    breaks = [i + 1 for i, w in enumerate(words[:-1]) if w.brk is not Break.NONE]
    return max((i for i in breaks if i <= limit), default=min(breaks, default=len(words)))


class Speaker:
    """One voice, ready to speak. Safe to use from several threads."""

    def __init__(self, voice_id: str, backend: Backend, gain_db: float = 0.0, cache: Cache | None = None):
        self.id, self.backend, self.gain_db = voice_id, backend, gain_db
        self.cache = cache if cache is not None else Cache()

    def plan(self, lines: Sequence[Line]) -> list[Phrase]:
        return phrases(lines, self.backend.first, self.backend.longest)

    # --------------------------------------------------------------------------------- one phrase
    def render(self, phrase: Phrase, p: Prosody) -> tuple[np.ndarray, list[tuple[float, float]]]:
        """Finished sound of one phrase without its pause, and the seconds of every word in it."""
        key = hashlib.sha256(f"{self.id}|{self.gain_db}|{p}|{self.backend.key(phrase)}".encode()).digest()
        if hit := self.cache.get(key):
            return hit
        raw = self.backend.render(phrase, p)
        a, b = dsp.bounds(raw.audio, raw.rate)
        x = dsp.resample(raw.audio[a:b], raw.rate, dsp.RATE)
        x = dsp.tilt(x, p.tilt) * np.float32(10 ** ((self.gain_db + p.energy) / 20))
        x = dsp.fade(dsp.limit(x))
        lead, seconds = a / raw.rate, len(x) / dsp.RATE
        spans = [(min(max(s - lead, 0.0), seconds), min(max(e - lead, 0.0), seconds)) for s, e in raw.spans]
        self.cache.put(key, x, spans)
        return x, spans

    # --------------------------------------------------------------------------------- a text
    def stream(self, lines: Sequence[Line], style: Style = NEUTRAL, ahead: int = 2) -> Iterator[Chunk]:
        """Chunks in order. The first is made in the calling thread, `ahead` more while the caller plays (0: none)."""
        plan, p = self.plan(lines), style.prosody(self.backend.limits)
        if not plan:
            return
        at = 0.0
        pool = ThreadPoolExecutor(1, "pve-ahead") if len(plan) > 1 and ahead > 0 else None
        waiting: deque[Future] = deque()
        try:
            for n, phrase in enumerate(plan):
                done = waiting.popleft().result() if waiting else self.render(phrase, p)
                while pool and len(waiting) < ahead and n + len(waiting) + 1 < len(plan):
                    waiting.append(pool.submit(self.render, plan[n + len(waiting) + 1], p))
                chunk = self._finish(phrase, done, p, at, n + 1 == len(plan))
                at += len(chunk.audio) / dsp.RATE
                yield chunk
        finally:                     # also when the caller stops listening
            if pool:
                pool.shutdown(wait=False, cancel_futures=True)

    def _finish(self, phrase: Phrase, done: tuple[np.ndarray, list[tuple[float, float]]], p: Prosody, at: float, last: bool) -> Chunk:
        x, spans = done
        pause = TAIL if last else p.pause * (PARAGRAPH if phrase.paragraph else STOP if phrase.last else COMMA)
        words = [WordTime(w.text, w.said, round(at + s, 3), round(at + e, 3), w.start, w.end) for w, (s, e) in zip(phrase.words, spans)]
        return Chunk(np.concatenate([x, dsp.silence(pause)]), words, round(at, 3), last)

    def say(self, lines: Sequence[Line], style: Style = NEUTRAL) -> Speech:
        chunks = list(self.stream(lines, style, ahead=1))
        if not chunks:
            return Speech(dsp.silence(TAIL))
        return Speech(np.concatenate([c.audio for c in chunks]), [w for c in chunks for w in c.words])


def with_emphasis(lines: Sequence[Line], wanted: Sequence[int | str]) -> list[Line]:
    """Mark words by their place among the spoken words, or by their text."""
    if not wanted:
        return list(lines)
    out, n = [], 0
    for line in lines:
        words = []
        for w in line.words:
            words.append(replace(w, emphasis=True) if n in wanted or w.text in wanted else w)
            n += 1
        out.append(replace(line, words=tuple(words)))
    return out


__all__ = ["Cache", "Chunk", "Speaker", "Speech", "WordTime", "phrases", "with_emphasis"]
