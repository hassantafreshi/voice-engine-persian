"""Our phones -> the token ids of tiny-ava v2.

The conventions are those of its training labels (github.com/mallahyari/tiny-ava, PersianPhonemeMapper.kt): one token
per phone, `<sp>` between words but not after a mark, no glottal stop at the start of a word, the vowel /o/ alone for
"ow", a stress id for every token: 1 on one vowel of every word, 2 on the vowel of an ezafe. Its labels put the 1 on the
last vowel always; the true place is given here, which made the prefix of a verb 1.1 semitones higher with parisa and
hardly changed it (0.2) with mana (tools/synth/measure.py stress, about 20 verbs). A word
without stress of its own keeps the label the model was trained with.

The voice sometimes says the usual reading of a frequent word whatever the phones say. `Variant` is the cure that was
found by trying (tools/synth/calibrate.py): the same phones with the stress id elsewhere, or with a word gap of length
zero inside the word, which nobody hears but which stops the encoder from recognising the word. An entry holds for one
word or, as "~aS", for an ending: the voice parisa says the clitic -aS as Tehrani -eS unless it is told so.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ..phonemes import CONSONANTS, VOWELS
from .phones_speech import Spoken, last_vowel, special

SYMBOL = {c: c for c in VOWELS + CONSONANTS} | {"A": "ɑ", "?": "ʔ", "S": "ʃ", "Z": "ʒ", "C": "tʃ", "j": "dʒ", "y": "j", "g": "ɡ", "w": ""}
BOS, EOS, GAP = "<bos>", "<eos>", "<sp>"
MARKS = ",.?!;:"


@dataclass(frozen=True, slots=True)
class Variant:
    """Places count from the start of the phones, negative ones from their end."""
    stress: tuple[tuple[int, int], ...] | None = None     # (place, stress id); None = as the grammar says
    cut: tuple[int, ...] = ()                             # silent word gaps before these phones
    seam: str = ""                                        # "," = a silent comma before the next word, so that no ezafe is heard
    hold: float = 1.0                                     # length of the last phone

    @classmethod
    def of(cls, d: Mapping) -> Variant:
        s = d.get("stress")
        return cls(None if s is None else tuple((int(a), int(b)) for a, b in s), tuple(int(x) for x in d.get("cut", ())), d.get("seam", ""), float(d.get("hold", 1.0)))

    def json(self) -> dict:
        return ({} if self.stress is None else {"stress": [list(x) for x in self.stress]}) | ({"cut": list(self.cut)} if self.cut else {}) | ({"seam": self.seam} if self.seam else {}) \
            | ({"hold": self.hold} if self.hold != 1.0 else {})


@dataclass(slots=True)
class Tokens:
    symbols: list[str] = field(default_factory=list)
    stress: list[int] = field(default_factory=list)
    word: list[int] = field(default_factory=list)         # index of the word a token belongs to, -1 for marks and gaps
    phone: list[int] = field(default_factory=list)        # place in Spoken.said, -1 for marks and gaps
    silent: list[int] = field(default_factory=list)       # tokens that must take no time
    hold: dict[int, float] = field(default_factory=dict)  # token -> length factor

    def add(self, symbol: str, stress: int = 0, word: int = -1, phone: int = -1) -> None:
        self.symbols.append(symbol)
        self.stress.append(stress)
        self.word.append(word)
        self.phone.append(phone)


def tokens(words: Sequence[Spoken], end: str = ".", variants: Mapping[str, Variant] = {}, forms: Mapping[int, Variant] = {}) -> Tokens:
    """`variants`: by phones, for every occurrence of a word. `forms`: by place in the phrase, above them."""
    t = Tokens()
    t.add(BOS)
    for n, w in enumerate(words):
        if t.symbols[-1] not in MARKS and n:
            t.add(GAP)
        v = forms.get(n) or special(variants, w.phones) or Variant()
        size = len(w.phones)
        cuts = {c % size for c in v.cut}
        marks = {i % size: k for i, k in v.stress} if v.stress is not None else {w.stress if w.stress >= 0 else last_vowel(w.phones): 1}
        skip = len(w.phones) >= 2 and w.phones[0] == "?" and w.phones[1] in VOWELS
        for i, c in enumerate(w.phones):
            if i == 0 and skip or not SYMBOL[c]:
                continue
            if i in cuts:
                t.silent.append(len(t.symbols))
                t.add(GAP)
            t.add(SYMBOL[c], marks.get(i, 0) if c in VOWELS else 0, n, i)
        for i, c in enumerate(w.ezafe, len(w.phones)):
            t.add(SYMBOL[c], 2 if c in VOWELS else 0, n, i)
        if v.hold != 1.0:
            t.hold[len(t.symbols) - 1] = v.hold
        if n + 1 < len(words) and (w.brk or v.seam):
            if not w.brk:
                t.silent.append(len(t.symbols))
            t.add(",")
    for c in end:
        t.add(c)
    t.add(EOS)
    return t


def forms(w: Spoken) -> list[Variant]:
    """Other labellings of the same phones, the least intrusive first. Used by the search for a form that is obeyed."""
    vowels = [i for i, c in enumerate(w.phones) if c in VOWELS]
    short = [i for i in vowels if w.phones[i] in "aeo"] or vowels
    last = last_vowel(w.phones)
    out = [Variant(()), Variant(((last, 2),))]
    for v in short:
        out += [Variant(((v, 1),)), Variant(((v, 1), (last, 1)))]
        out += [Variant(None, (c,)) for c in (v + 1, v + 2, v, v - 1)]
        out += [Variant(((v, 1),), (v + 1,)), Variant((), (v + 1,)), Variant(None, (v, v + 1)), Variant(None, (v + 1, v + 2))]
    first = 2 if w.phones[:1] == "?" else 1                   # a gap before the first sound would do nothing
    usual = (Variant(), Variant(((w.stress if w.stress >= 0 else last, 1),)))
    return [x for x in dict.fromkeys(out) if all(first <= c < len(w.phones) for c in x.cut) and x not in usual]


__all__ = ["BOS", "EOS", "GAP", "MARKS", "SYMBOL", "Tokens", "Variant", "forms", "tokens"]
