"""Persian text in, speech out.

    from pve.engine import Engine
    engine = Engine.load(voice="mana")
    engine.say("علی سوار کشتی شد.").save("out.wav")
    for chunk in engine.stream(long_text, style="calm"):
        play(chunk.audio)                      # float32, 24 kHz; chunk.words: what is said when
    engine.phonemes("علی سوار کشتی شد.")       # ?al'i sav'Ar-e kaSt'i S'od .
    engine.say("?al'i sav'Ar-e koSt'i S'od .", notation=True)      # exactly these phones

One engine serves any number of voices and threads. The same request gives the same bytes. Nothing is downloaded here.
"""
from __future__ import annotations

import os
import threading
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path

from .codegen.phones_speech import Line, lines, read_notation, write_notation
from .compiler import Compiler
from .ir import Utterance
from .models import DEFAULT_VOICE, Registry, Voice
from .synth.speaker import Cache, Chunk, Speaker, Speech, with_emphasis
from .synth.style import Style


class Engine:
    def __init__(self, compiler: Compiler, registry: Registry, voice: str = DEFAULT_VOICE, *, corrections: Path | str | None = None, verifier: Path | str | None = None,
                 accurate: bool = False, cache_mb: float = 64):
        """`corrections`: directory of reported mistakes; accepted ones are obeyed. `verifier`: directory of a phoneme
        recogniser, needed for `accurate` (synth.listen); default $PVE_VERIFIER."""
        self.compiler, self.registry, self.voice = compiler, registry, voice
        self.corrections = Path(corrections) if corrections else None
        self.verifier = verifier or os.environ.get("PVE_VERIFIER", "").split(os.pathsep)[0]
        self.accurate, self.cache = accurate, Cache(cache_mb)
        self._speakers: dict[tuple[str, bool], Speaker] = {}
        self._lock = threading.RLock()
        self._listener = None
        self._overrides: tuple[int, object] | None = None

    @classmethod
    def load(cls, voice: str = DEFAULT_VOICE, *, models: Path | str | None = None, structure: Path | str | None = None, compiler: Compiler | None = None, **more) -> Engine:
        """Loads the text side and one voice; other voices are loaded when they are first asked for."""
        registry = Registry(Path(models)) if models else Registry()
        registry.voice(voice)                                          # a wrong name fails before anything is loaded
        engine = cls(compiler or Compiler.load(structure=structure), registry, voice, **more)
        engine.speaker(voice)
        return engine

    # --------------------------------------------------------------------------------- speech
    def say(self, text: str, *, voice: str | None = None, style: Style | str | Mapping | None = None, emphasis: Iterable[int | str] = (), notation: bool = False,
            colloquial: bool = False, accurate: bool | None = None) -> Speech:
        """`style`: a preset, or {"preset", "speed", "pitch", "range", "energy", "pause"}. `emphasis`: words, as written
        or by their place among the spoken words."""
        speaker = self.speaker(voice, accurate)
        speech = speaker.say(self.lines(text, emphasis=emphasis, notation=notation, colloquial=colloquial), Style.of(style))
        self._account(speaker.id, len(text), speech.seconds)
        return speech

    def stream(self, text: str, *, voice: str | None = None, style: Style | str | Mapping | None = None, emphasis: Iterable[int | str] = (), notation: bool = False,
               colloquial: bool = False, accurate: bool | None = None, ahead: int = 2) -> Iterator[Chunk]:
        """The chunks of `say`, each as soon as it is ready. Wrong arguments are refused here, not at the first chunk."""
        speaker, how = self.speaker(voice, accurate), Style.of(style)
        what = self.lines(text, emphasis=emphasis, notation=notation, colloquial=colloquial)
        return self._stream(speaker, what, how, ahead, len(text))

    def _stream(self, speaker: Speaker, what: list[Line], how: Style, ahead: int, characters: int) -> Iterator[Chunk]:
        seconds = 0.0
        try:
            for chunk in speaker.stream(what, how, ahead):
                seconds += len(chunk.audio) / 24000
                yield chunk
        finally:
            self._account(speaker.id, characters, seconds)

    def speaker(self, voice: str | None = None, accurate: bool | None = None) -> Speaker:
        """The loaded voice. Raises ModelMissing or UnknownVoice."""
        voice, accurate = voice or self.voice, self.accurate if accurate is None else accurate
        with self._lock:
            v = self.registry.voice(voice)                             # first: a clone may have lost its consent meanwhile
            if found := self._speakers.get((voice, accurate)):
                return found
            backend = self.registry.backend(voice)
            if accurate:
                from .synth.check import Checked
                backend = Checked(backend, self._ear())
            self._speakers[voice, accurate] = made = Speaker(voice, backend, v.gain_db, self.cache)
            return made

    def _ear(self):
        if self._listener is None:
            if not self.verifier:
                raise ValueError("accurate needs a phoneme recogniser: set PVE_VERIFIER to its directory (see pve.synth.listen)")
            from .synth.listen import Listener
            self._listener = Listener(self.verifier, intra=2)
        return self._listener

    # --------------------------------------------------------------------------------- pronunciation
    def compile(self, text: str) -> Utterance:
        return self.compiler.compile(text, self._options())

    def lines(self, text: str, *, emphasis: Iterable[int | str] = (), notation: bool = False, colloquial: bool = False) -> list[Line]:
        """What the voice is told. With `notation` the text is not Persian but phones (codegen.phones_speech)."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        found = read_notation(text) if notation else lines(self.compile(text), replace(self.compiler.options.style, colloquial=colloquial), self.compiler.grammar)
        return with_emphasis(found, list(emphasis))

    def phonemes(self, text: str, *, colloquial: bool = False) -> str:
        """The pronunciation in the notation that `say(..., notation=True)` reads."""
        return write_notation(self.lines(text, colloquial=colloquial))

    def analyse(self, text: str, *, nbest: int = 0, candidates: int = 8) -> dict:
        """Every word with its reading, probabilities, other candidates and flags."""
        u = self.compile(text)
        return self.compiler.json(u, nbest=nbest, candidates=candidates) | {"notation": write_notation(lines(u, self.compiler.options.style, self.compiler.grammar))}

    def explain(self, text: str, word: str | None = None) -> str:
        return self.compiler.explain(self.compile(text), word)

    # --------------------------------------------------------------------------------- corrections
    def report(self, text: str, word: str | int, reading: str = "", ezafe: bool | None = None, *, accept: bool = False):
        """Record a mistake: (diagnosis, golden sentences that the correction would break). With `accept` and nothing
        broken, the engine obeys it from now on. `accept` on a mistake that no correction can repair only records it."""
        from .calibrate import Calibrator
        if self.corrections is None:
            raise ValueError("no directory for corrections was given")
        with self._lock:
            c = Calibrator(self.compiler, self.corrections)
            d = c.report(text, word, reading, ezafe)
            return d, c.accept(d) if accept and d.override is not None else []

    def _options(self):
        o = self.compiler.options
        path = self.corrections / "overrides.jsonl" if self.corrections else None
        if path is None or not path.exists():
            return o
        stamp = path.stat().st_mtime_ns
        if self._overrides is None or self._overrides[0] != stamp:
            from .lexicon import Overrides
            self._overrides = (stamp, Overrides.load(path))
        return replace(o, overrides=self._overrides[1])

    # --------------------------------------------------------------------------------- voices
    def voices(self) -> list[Voice]:
        return [*self.registry.voices.values(), *self.registry.cloned().values()]

    def clone(self, clip: bytes, name: str, consent: Mapping, gender: str = "", base: str = "") -> tuple[Voice, tuple[str, ...]]:
        """(the new voice, advice about the clip). `consent`: {"granted": True, "speaker": ..., "statement": ...}."""
        return self._store().create(clip, name, consent, gender, base)

    def delete_voice(self, voice_id: str) -> None:
        self._store().delete(voice_id)
        with self._lock:
            for key in [k for k in self._speakers if k[0] == voice_id]:
                del self._speakers[key]
            self.cache.clear()                                         # nothing of the person stays in memory

    def _store(self):
        from .synth.clone import CloneStore
        return CloneStore(self.registry)

    def _account(self, voice: str, characters: int, seconds: float) -> None:
        if voice not in self.registry.voices:
            self._store().audit("speak", voice, characters=characters, seconds=round(seconds, 2))


__all__ = ["Engine"]
