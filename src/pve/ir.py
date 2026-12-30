"""The intermediate representation shared by every pass of the compiler.

Text -> Utterance (sentences of Words) -> each Word holds ALL its candidate Readings with scores and
provenance -> passes add, score and prune readings and ezafe links -> `passes/search` decides ->
`codegen/` writes the phones for a backend.

Rules that keep the passes independent of one another:
* A pass never deletes another pass's evidence: it adds to `Reading.scores` (log-probabilities,
  natural log) or sets `Reading.pruned_by`. Only `search` sets `Word.chosen` and `Word.ezafe`.
* A model scores readings that are in the lattice. It never invents one; adding readings is the job of
  the lexicon, the morphology and the unknown-word guesser, and each says so in `Reading.sources`.
* Whatever the user fixed (diacritics in the input, inline phonemes, an override) is HARD: `Reading.hard`
  or `Word.ezafe_hard`. No score outweighs it.
* `Word.start/end` are offsets in the ORIGINAL text, so every phone can be traced to what was typed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Kind(str, Enum):
    WORD = "word"        # Persian script
    PUNCT = "punct"
    LATIN = "latin"
    NUMBER = "number"    # digits; the verbaliser replaces them by WORDs that keep the span
    SYMBOL = "symbol"


class Ezafe(str, Enum):
    NONE = ""
    E = "e"
    YE = "ye"


class Break(int, Enum):
    NONE = 0     # inside a phrase: no pause may be put here (ezafe chain, light-verb compound)
    MINOR = 1    # phrase or comma
    MAJOR = 2    # sentence end


@dataclass(slots=True)
class Reading:
    phones: str                              # phonemes.PHONES, without ezafe
    pos: str = ""                            # UD tag: NOUN ADJ VERB PROPN ADP ... ("" = unknown)
    lemma: str = ""
    sense: str = ""                          # short gloss, tells true homographs apart
    feats: dict[str, str] = field(default_factory=dict)   # Person, Number, Tense, Polarity, Clitic ...
    sources: tuple[str, ...] = ()            # "lex:core", "morph:verb", "guess", "user" ...
    scores: dict[str, float] = field(default_factory=dict)  # pass name -> log-probability
    register: str = ""                       # "" | "formal" | "colloquial" | "literary"
    hard: bool = False
    pruned_by: str = ""


@dataclass(slots=True)
class Word:
    text: str                                # as typed
    norm: str                                # normalised, diacritics removed
    start: int
    end: int
    kind: Kind = Kind.WORD
    marks: str = ""                          # the typed form when it carried diacritics, for the hard filter
    readings: list[Reading] = field(default_factory=list)
    ezafe_logit: dict[str, float] = field(default_factory=dict)  # pass name -> log-odds of an ezafe
    ezafe_hard: Ezafe | None = None
    pos: str = ""                            # filled by the structural model
    head: int = -1                           # index of the syntactic head in the sentence, -1 unknown
    deprel: str = ""
    brk: Break = Break.NONE                  # the break AFTER this word
    # decisions, set by search only
    chosen: int = -1
    ezafe: Ezafe = Ezafe.NONE
    p: float = 0.0                           # calibrated probability of the chosen reading
    margin: float = 0.0                      # to the runner-up
    ezafe_p: float = 0.0
    flags: list[str] = field(default_factory=list)   # diagnostic codes, see diagnostics.py

    @property
    def live(self) -> list[Reading]:
        return [r for r in self.readings if not r.pruned_by]

    @property
    def reading(self) -> Reading | None:
        return self.readings[self.chosen] if self.chosen >= 0 else None

    @property
    def phones(self) -> str:
        r = self.reading
        return (r.phones + self.ezafe.value) if r else ""


@dataclass(slots=True)
class Sentence:
    words: list[Word]
    start: int
    end: int
    terminal: str = "."                      # "." "?" "!" or "" when the text just ended


@dataclass(slots=True)
class Utterance:
    text: str                                # original input
    sentences: list[Sentence]
    trace: list[tuple[str, float]] = field(default_factory=list)   # (pass, milliseconds)

    @property
    def words(self) -> list[Word]:
        return [w for s in self.sentences for w in s.words]
