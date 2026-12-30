"""Decided readings -> the marked spelling that makes Pokka say them.

Pokka was trained on letters, so this is the one voice that gets text. It is written here from the decision, never
taken from the input: a word whose usual reading is meant stays without marks (marks that are not needed make some
words worse); otherwise ONE mark goes on the vowel that tells the reading from the usual one, with a sukun after a
damma that ends in a closed syllable. The ezafe is always written: kasra after a consonant, ی after ا and و, a
separate ی after a silent ه (never هٔ, which it reads as h). Respelling with و ی ا, joints and shadda do not work.
The right reading was heard at the first try in 88 % of 128 marked words, in 99 % after up to 8 tries with the forms
below and a check by ear (`synth.check`).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ..ir import Break
from ..lexicon.spelling import alignments
from ..phonemes import SHORT_VOWELS, VOWELS
from .phones_speech import Spoken

FATHA, DAMMA, KASRA, SUKUN = "\u064e", "\u064f", "\u0650", "\u0652"
MARK = {"a": FATHA, "o": DAMMA, "e": KASRA}
CLOSE = 1.0                          # nats: a reading that much rarer than another is not the usual one for sure
_LETTER = dict(zip("pbtdkgqfvszSZxhCjmnlryAiu", "پبتدکگقفوسزشژخهچجمنلریایو"))
_END = {".": ".", "?": "؟", "!": "!", ",": "،"}


@dataclass(frozen=True, slots=True)
class Spelling:
    """How to write one word. mode: "auto" = one mark when the reading is not the usual one, "one", "full", "bare"."""
    mode: str = "auto"
    seed: int = 0                    # another draw, for the whole phrase


@dataclass(slots=True)
class Text:
    text: str = ""
    spans: list[tuple[int, int]] = field(default_factory=list)       # characters of every word
    seed: int = 0


def text(words: Sequence[Spoken], end: str = ".", forms: Mapping[int, Spelling] = {}) -> Text:
    t = Text(seed=max((f.seed for f in forms.values()), default=0))
    for n, w in enumerate(words):
        if n:
            t.text += " "
        start = len(t.text)
        t.text += spell(w, forms.get(n, Spelling()).mode)
        t.spans.append((start, len(t.text)))
        if w.brk is not Break.NONE and n + 1 < len(words):
            t.text += "،"
    t.text += _END[end]
    return t


def forms(w: Spoken) -> list[Spelling]:
    return [Spelling("one"), Spelling("full"), Spelling("one", 1), Spelling("full", 1), Spelling("bare", 1), Spelling("one", 2), Spelling("full", 2)]


def spell(w: Spoken, mode: str = "auto") -> str:
    letters, chunks = _letters(w)
    if not chunks:                                                    # written by hand, or said otherwise than spelled
        return _from_phones(w.phones) + _ezafe(_from_phones(w.phones), w)
    at: set[int] = set()
    vowels = [i for i, c in enumerate(chunks) if c[-1:] in tuple(SHORT_VOWELS)]
    if mode == "full":
        at = set(vowels)
    elif mode != "bare":
        at = {i for i in vowels if i in _different(w, letters, chunks, mode == "one")}
        if mode == "one" and not at:
            at = set(vowels[:1])
    out = ""
    for i, (c, chunk) in enumerate(zip(letters, chunks)):
        out += c
        if i in at and not (i + 1 < len(letters) and chunk[-1] in "ea" and letters[i + 1] == "ه" and chunks[i + 1] == ""):      # the silent ه says it already
            out += MARK[chunk[-1]]
        elif i and i - 1 in at and chunks[i - 1][-1:] == "o" and _closes(chunks, i):
            out += SUKUN
    return out + _ezafe(letters, w)


def _closes(chunks: tuple[str, ...], i: int) -> bool:
    """Letter i is a consonant that ends the syllable: another consonant follows, not a vowel letter."""
    after = chunks[i + 1] if i + 1 < len(chunks) else ""
    return chunks[i] != "w" and bool(chunks[i]) and chunks[i][-1] not in VOWELS and bool(after) and after[0] not in VOWELS


def _letters(w: Spoken) -> tuple[str, tuple[str, ...]]:
    """(spelling without the ezafe, the phones of each letter), or ("", ()) when the spelling does not give the phones."""
    if w.source is None or w.source.reading is None:
        return "", ()
    word, phones = w.source.norm, w.source.reading.phones
    if len(phones) != len(w.phones):                                  # a colloquial style says another word than is written
        return "", ()
    for form in (word, word[:-1].rstrip("\u200c") if w.ezafe and word[-1:] == "ی" else ""):
        if form and (cut := alignments(form, phones, 1)):
            return form, cut[0]
    return "", ()


def _different(w: Spoken, letters: str, chunks: tuple[str, ...], always: bool) -> set[int]:
    """Letters whose vowel tells the chosen reading from a more or equally usual one."""
    if w.source is None or (chosen := w.source.reading) is None:
        return set()
    lex = lambda r: r.scores.get("lex", -20.0)
    others = sorted((r for r in w.source.readings if r.phones != chosen.phones), key=lex, reverse=True)
    out: set[int] = set()
    for r in others:
        if not always and lex(r) < max(lex(x) for x in w.source.readings if x.phones == chosen.phones) - CLOSE:
            break
        if cut := alignments(letters, r.phones, 1):
            out |= {i for i, (a, b) in enumerate(zip(chunks, cut[0])) if a[-1:] != b[-1:] and a[-1:] in tuple(SHORT_VOWELS)}
        if always and out:
            break
    return out


def _ezafe(written: str, w: Spoken) -> str:
    if not w.ezafe:
        return ""
    if w.ezafe == "e":
        return KASRA
    return "\u200cی" if written.endswith("ه") else "ی"


def _from_phones(phones: str) -> str:
    out = ""
    for i, c in enumerate(phones):
        first, last = i == 0, i == len(phones) - 1
        if c == "?" or first and c in VOWELS:
            after = phones[i + 1 : i + 2] if c == "?" else c
            if first:
                out += "آ" if after == "A" else "ا"
            elif c == "?":
                out += "ع"
            if c == "?":
                continue
        if c in SHORT_VOWELS:
            out += MARK[c] if not last else {"e": "ه", "o": "و", "a": "ه"}[c]
        elif c == "A":
            out += "" if out == "آ" else "ا"
        elif c == "w":
            out += "و"
        else:
            out += _LETTER[c]
    return out


__all__ = ["Spelling", "Text", "forms", "spell", "text"]
