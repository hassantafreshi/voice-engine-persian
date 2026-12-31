"""Our phones -> the symbols of a Persian Piper voice trained on espeak-ng labels. No espeak is used or needed.

What espeak-ng 1.52 writes for Persian was read off its output once and is a fixed table (30 000 symbols checked against
the counts published with the voices): /q/ is "q1", /u/ and "ow" are long "uː" "oː", an /e/ that ends a word is "eː".
Every symbol is one id, with the blank id after each, between ^ and $. The stress mark stands before the last vowel of
every word, as in the labels: with the mark on the true place of verb stress the prefix came out no higher
(tools/synth/measure.py stress: 2.5 semitones above the rest of the verb either way, about 20 verbs).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields

from ..phonemes import CONSONANTS, VOWELS
from .phones_speech import Spoken, last_vowel, special

SYMBOL = {c: c for c in VOWELS + CONSONANTS} | {"A": "ɑ", "?": "ʔ", "S": "ʃ", "Z": "ʒ", "C": "tʃ", "j": "dʒ", "y": "j", "g": "ɡ", "u": "uː", "q": "q1", "w": "ː"}
PAD, START, END, STRESS, LONG = "_", "^", "$", "ˈ", "ː"


@dataclass(frozen=True, slots=True)
class Form:
    """Another way to write one word for the voice, for a word that it does not say as asked. Places count from the start
    of the phones, negative ones from their end."""
    stress: int | None = None        # place of the stress mark; None = the last vowel
    bare: bool = False               # no stress mark at all
    cut: tuple[int, ...] = ()        # silent word gaps before these phones
    seam: str = ""                   # "," = a silent comma before the next word (never after an ezafe): no ezafe is heard, and
                                     # the clitic -aS stays -aS before «را», which otherwise draws it to -eS
    hold: float = 1.0                # length of the last phone
    seed: int = 0                    # another draw of the noise (for the whole phrase)

    @classmethod
    def of(cls, d: Mapping) -> Form:
        return cls(**{**d, "cut": tuple(d.get("cut", ()))})

    def json(self) -> dict:
        return {f.name: list(v) if isinstance(v, tuple) else v for f in fields(self) if (v := getattr(self, f.name)) != f.default}


@dataclass(slots=True)
class Symbols:
    symbols: list[str] = field(default_factory=list)
    word: list[int] = field(default_factory=list)
    phone: list[int] = field(default_factory=list)
    silent: list[int] = field(default_factory=list)         # symbols that must take no time
    hold: dict[int, float] = field(default_factory=dict)    # symbol -> length factor

    def add(self, text: str, word: int = -1, phone: int = -1) -> None:
        for c in text:
            self.symbols.append(c)
            self.word.append(word)
            self.phone.append(phone)


def symbols(words: Sequence[Spoken], end: str = ".", variants: Mapping[str, Form] = {}, forms: Mapping[int, Form] = {}) -> Symbols:
    """`variants`: by phones or ending, for every occurrence of a word. `forms`: by place in the phrase, above them."""
    s = Symbols()
    for n, w in enumerate(words):
        if n:
            s.add(" ")
        f = forms.get(n) or special(variants, w.phones) or Form()
        size = len(w.phones)
        at = -1 if f.bare else last_vowel(w.phones) if f.stress is None else f.stress % size
        cuts = {c % size for c in f.cut}
        for i, c in enumerate(w.phones):
            if i in cuts:
                s.silent.append(len(s.symbols))
                s.add(" ")
            if i == at:
                s.add(STRESS, n, i)
            s.add(SYMBOL[c], n, i)
        if w.phones[-1] == "e" and len(w.phones) > 1 and not w.ezafe:
            s.add(LONG, n, len(w.phones) - 1)
        for i, c in enumerate(w.ezafe, len(w.phones)):
            s.add(SYMBOL[c], n, i)
        if f.hold != 1.0:
            s.hold[len(s.symbols) - 1] = f.hold
        if n + 1 < len(words) and (w.brk or f.seam and not w.ezafe or _open(w, words[n + 1])):
            if not w.brk:
                s.silent.append(len(s.symbols))
            s.add(",")
    s.add(end)
    return s


def ids(s: Symbols, table: Mapping[str, Sequence[int]]) -> tuple[list[int], list[int]]:
    """(ids, index of the symbol each id came from, -1 for start and end). A blank belongs to the symbol before it."""
    out, origin = [table[START][0], table[PAD][0]], [-1, -1]
    for k, c in enumerate(s.symbols):
        for x in table[c]:
            out.append(x)
            origin.append(k)
        out.append(table[PAD][0])
        origin.append(k)
    return out + [table[END][0]], origin + [-1]


def _open(w: Spoken, after: Spoken) -> bool:
    """Where this voice likes to add an ezafe that nobody asked for: between two full words. Of 56 such places it did so
    in 16; with a comma of length zero in 2 (tools/synth/measure.py ezafe). The asked-for ones and the quality stay."""
    return not w.ezafe and w.stress >= 0 and after.stress >= 0 and w.phones[-1] != "e"


def forms(w: Spoken) -> list[Form]:
    """Other ways to write the same phones, the least intrusive first."""
    vowels = [i for i, c in enumerate(w.phones) if c in VOWELS]
    first = 2 if w.phones[:1] == "?" else 1
    cuts = [c for v in vowels if w.phones[v] in "aeo" for c in (v + 1, v, v + 2) if first <= c < len(w.phones)]
    return [Form(bare=True), *(Form(v) for v in vowels[:-1]), *(Form(cut=(c,)) for c in dict.fromkeys(cuts)), Form(seed=1), Form(seed=2), *(Form(v, seed=1) for v in vowels[:-1])]


__all__ = ["SYMBOL", "Form", "Symbols", "forms", "ids", "symbols"]
