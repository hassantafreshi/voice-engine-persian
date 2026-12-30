"""The front of the compiler: text -> ir.Utterance.

    normalize   one spelling per character, with a map back to the original
    lexer       tokens; affixes typed apart; sentences
    verbalize   numbers, dates, money, codes, signs, abbreviations, Latin -> words with their phones
    parse       the three in a row, and the ir.Word objects

Readings stay empty except on words from a closed set (source "verbalizer") and Latin words (source
"latin"): those of the verbaliser are hard, because «۹» can only be /noh/.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..ir import Break, Ezafe, Kind, Reading, Sentence, Utterance, Word
from .lexer import Token, join_affixes, sentences, speaks, tokenize
from .normalize import HAMZA, KASRA, Normalized, normalize
from .numbers import Said, read_typed
from .split import split_sentence
from .verbalize import verbalize
from .vocabulary import MONTHS

__all__ = ["TextOptions", "normalize", "parse", "split_sentence"]


@dataclass(frozen=True, slots=True)
class TextOptions:
    colloquial: bool = False   # register: «تومان» is said «تومن», «پانصد» «پونصد»
    join_affixes: bool = True  # «می روم», «کتاب ها» are one word
    max_words: int = 60        # a longer sentence is divided at a safe place; 0 never divides


def parse(text: str, *, options: TextOptions | None = None) -> Utterance:
    """Sentences and words of `text`. Never raises on a string; the same text gives the same result."""
    o = options or TextOptions()
    n = normalize(text)
    tokens = tokenize(n.text)
    if o.join_affixes:
        tokens = join_affixes(n.text, tokens)
    tokens = verbalize(n.text, tokens)
    out = Utterance(text, [])
    for group, terminal in sentences(n.text, tokens):
        out.sentences += split_sentence(_sentence(n, group, terminal, o), o.max_words)
    return out


def _sentence(n: Normalized, tokens: list[Token], terminal: str, o: TextOptions) -> Sentence:
    words: list[Word] = []
    for i, t in enumerate(tokens):
        if t.said is not None:
            words += _spoken(n, t)
        elif t.kind is Kind.WORD:
            words.append(_written(n, t, _something_follows(tokens, i)))
        elif t.cls == "abbreviation" and words:
            words[-1].end = n.span(t.start, t.end)[1]
            words[-1].text = n.original[words[-1].start : words[-1].end]
        else:
            words.append(_silent(n, t, words))
    read_typed(words)
    _read_months(words)
    if o.colloquial:
        _speak_colloquially(words)
    last = next((w for w in reversed(words) if w.kind not in (Kind.PUNCT, Kind.SYMBOL)), words[-1])
    last.brk = Break.MAJOR
    return Sentence(words, min(w.start for w in words), max(w.end for w in words), terminal)


# --------------------------------------------------------------------------------- ir.Word objects

_PAUSING = set("،؛:…-/()")


def _silent(n: Normalized, t: Token, before: list[Word]) -> Word:
    """Punctuation, emoji and signs: no reading, but a comma or a bracket marks a break before it."""
    tight = t.norm == "-" and before and n.text[t.start - 1 : t.end + 1].strip() == n.text[t.start - 1 : t.end + 1]
    if t.norm in _PAUSING and before and before[-1].brk is Break.NONE and not tight:  # «GPT-4» has no pause
        before[-1].brk = Break.MINOR
    start, end = n.span(t.start, t.end)
    return Word(n.original[start:end], t.norm, start, end, t.kind)


def _spoken(n: Normalized, t: Token) -> list[Word]:
    words = [_word_of(n, t, s) for s in t.said or ()]
    if words:
        words[0].flags += t.flags
    return words


def _word_of(n: Normalized, t: Token, s: Said) -> Word:
    start, end = n.span(*(s.at or (t.start, t.end)))
    latin = s.kind is Kind.LATIN
    reading = Reading(s.phones, s.pos, s.norm, sources=("latin" if latin else "verbalizer",), hard=not latin and t.cls != "letter")
    return Word(n.original[start:end], s.norm, start, end, s.kind, readings=[reading] if s.phones else [], ezafe_hard=s.ezafe, brk=s.brk)


def _written(n: Normalized, t: Token, followed: bool) -> Word:
    """A Persian word as typed. A written ezafe goes to `ezafe_hard` and out of `marks`: it is not part of
    the word's own reading, which `marks` is matched against."""
    start, end = n.span(t.start, t.end)
    typed = n.marks.get(t.end - 1, "")
    ezafe = _written_ezafe(t.norm, typed, followed)
    marks = ""
    if any(i in n.marks for i in range(t.start, t.end)):
        marks = n.marked(t.start, t.end).replace(" ", "\u200c")
        if ezafe:
            marks = marks[: len(marks) - len(typed)] + typed.replace(HAMZA, "").replace(KASRA, "")
        marks = marks if marks != t.norm else ""
    return Word(n.original[start:end], t.norm, start, end, marks=marks, ezafe_hard=ezafe)


def _something_follows(tokens: list[Token], i: int) -> bool:
    following = tokens[i + 1] if i + 1 < len(tokens) else None
    return following is not None and (speaks(following) or following.norm in ("«", '"', "("))


# Words that end in a sounded «ه» which the spelling does not show («توجهِ», not «توجه‌ی»).
_SOUNDED_HE = ("توجه", "وجه", "فقه", "مشابه", "تشابه", "اشتباه", "فرمانده", "گروه", "کوه", "انبوه", "شکوه", "اندوه", "ستوه", "نستوه",
               "ده", "یازده", "دوازده", "سیزده", "چهارده", "پانزده", "شانزده", "هفده", "هجده", "نوزده", "نه", "مه", "شه", "ره",
               "مرفه", "موجه", "متوجه")


def _written_ezafe(norm: str, typed: str, followed: bool) -> Ezafe | None:
    """The ezafe the writer marked: «خانهٔ» (also ۀ, ه‌ی), «کتابِ». A kasra with nothing after it is a vowel."""
    if HAMZA in typed:
        return Ezafe.E if _ends_in_sounded_he(norm) else Ezafe.YE
    if KASRA not in typed or not followed:
        return None
    if norm.endswith("ه"):
        return Ezafe.E if _ends_in_sounded_he(norm) else Ezafe.YE
    # «هایِ», «صدایِ»: the «ی» after a long vowel is the glide of the ezafe itself.
    return Ezafe.YE if norm.endswith(("ا", "ای", "وی")) else Ezafe.E


def _ends_in_sounded_he(norm: str) -> bool:
    return norm.endswith(("اه", "یه")) and norm not in ("گریه", "قافیه", "ناحیه") or norm in _SOUNDED_HE


# -------------------------------------------------------------------------- words with one reading here

def _read_months(words: list[Word]) -> None:
    """«بیستم مهر», «دی ماه»: beside an ordinal or «ماه» these are the months, not «مُهر» or "yesterday"."""
    for i, w in enumerate(words):
        if w.norm not in MONTHS or w.readings or w.marks or w.kind is not Kind.WORD:
            continue
        before = words[i - 1] if i else None
        after = words[i + 1].norm if i + 1 < len(words) else ""
        ordinal = before is not None and before.kind is Kind.WORD and any(r.pos == "ADJ" and r.hard for r in before.readings)
        if ordinal or after == "ماه":
            w.readings = [Reading(MONTHS[w.norm], "NOUN", w.norm, sources=("verbalizer",), hard=True)]


_COLLOQUIAL = {
    "تومان": ("تومن", "toman", "NOUN"), "تومانی": ("تومنی", "tomani", "ADJ"), "تومانه": ("تومنه", "tomane", "NOUN"),
    "شش": ("شیش", "SiS", "NUM"), "پانزده": ("پونزده", "punzdah", "NUM"), "شانزده": ("شونزده", "Sunzdah", "NUM"),
    "پانصد": ("پونصد", "punsad", "NUM"), "ششصد": ("شیشصد", "SiSsad", "NUM"),
}


def _speak_colloquially(words: list[Word]) -> None:
    for w in words:
        if w.norm in _COLLOQUIAL and w.kind is Kind.WORD and not w.marks:
            lemma = w.norm
            w.norm, phones, pos = _COLLOQUIAL[lemma]
            w.readings = [Reading(phones, pos, lemma, sources=("verbalizer",), register="colloquial", hard=True)]
