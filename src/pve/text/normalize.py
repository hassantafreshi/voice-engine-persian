"""Unicode normalisation with a map back to what was typed.

`normalize(text)` gives one spelling per letter, ASCII digits, single spaces and only meaningful
half-spaces, so that every rule after it knows one form. Nothing is lost: each character of the clean
text remembers its span in the original, diacritics are kept beside the letter they were typed on, and
every way of writing an ezafe on «ه» (هٔ ۀ ه‌ی «ه ی» هء) becomes one mark.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

ZWNJ = "\u200c"
TATWEEL = "ـ"
KASRA = "\u0650"
HAMZA = "\u0654"  # on a final «ه»: a written ezafe
DIACRITICS = frozenset("\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u0670")

# Letters of the Arabic script as they stand in the clean text (for character classes).
LETTERS = "ء-غف-ي\u066e-\u066f\u0671-\u06d3\u06d5\u06ee\u06ef\u06fa-\u06ff\u0750-\u077f\u0870-\u0887\u0889-\u088e\u08a0-\u08c9"
_LETTER = re.compile(f"[{LETTERS}]")

_LETTER_MAP = {
    "ي": "ی", "ى": "ی", "ې": "ی", "ۍ": "ی", "ێ": "ی", "ؠ": "ی", "ے": "ی", "ۓ": "ی", "ۑ": "ی",
    "ك": "ک", "ڪ": "ک", "ګ": "گ", "ہ": "ه", "ھ": "ه", "ە": "ه", "ۃ": "ة", "ٱ": "ا", "ں": "ن",
    "ٹ": "ت", "ڈ": "د", "ڑ": "ر", "ڕ": "ر", "ڵ": "ل", "ۆ": "و", "ۇ": "و", "ۋ": "و", "ۉ": "و",
}
_PUNCT_MAP = {
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2212": "-",
    "٪": "%", "\u2044": "/", "\u2215": "/", "\u2236": ":", "“": '"', "”": '"', "„": '"', "‟": '"',
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "٭": "*", "۔": ".", "。": ".", "､": "،", "⁏": "؛", "‹": "«", "›": "»", "⅟": "1/", "↉": "0",
}
_LATIN_MAP = {"ß": "ss", "ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "ı": "i", "đ": "d", "Đ": "D", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE"}
_COMPOSED = {("ا", "\u0653"): "آ", ("ا", HAMZA): "أ", ("ا", "\u0655"): "إ", ("و", HAMZA): "ؤ", ("ی", HAMZA): "ئ"}

_MARK, _DROP, _HALF = "\x01", "\x02", "\x03"  # what _map() says about a character that is no letter of the text
_HE_YE = re.compile(f"(?<=[{LETTERS}])ه(?:[{ZWNJ} ]ی|ء)(?![{LETTERS}{ZWNJ}])")
_LONG_RUN = re.compile(f"([{LETTERS}])\\1{{2,}}")


@dataclass(slots=True)
class Normalized:
    original: str
    text: str
    starts: list[int]
    ends: list[int]
    marks: dict[int, str] = field(default_factory=dict)  # index in `text` -> what was typed on that letter

    def span(self, a: int, b: int) -> tuple[int, int]:
        """The place in the original of text[a:b]."""
        return (self.starts[a], self.ends[b - 1]) if b > a else (0, 0)

    def marked(self, a: int, b: int) -> str:
        """text[a:b] with the diacritics that were typed on it."""
        return "".join(self.text[i] + self.marks.get(i, "") for i in range(a, b))


@lru_cache(maxsize=8192)
def _map(c: str) -> str:
    """The clean form of one character, or a marker: _MARK, _DROP, _HALF (a half-space)."""
    if c.isascii():
        return c if c.isprintable() else ("\n" if c in "\n\r\v\f" else " ")
    for table in (_LETTER_MAP, _PUNCT_MAP, _LATIN_MAP):
        if c in table:
            return table[c]
    if c in (ZWNJ, "\u200b", "\u00ad"):  # old texts use the soft hyphen and the zero-width space as half-space
        return _HALF
    if c in DIACRITICS or c in "\u0653\u0654\u0655":
        return _MARK
    if c == "﷼":
        return c
    cat = unicodedata.category(c)
    if cat in ("Zl", "Zp") or c == "\x85":
        return "\n"
    if cat[0] == "Z" or cat == "Cc":
        return " "
    if c == TATWEEL or cat[0] in "MC":
        return _DROP
    if cat == "Nd":
        return str(unicodedata.decimal(c))
    return _compatible(c, cat)


def _compatible(c: str, cat: str) -> str:
    """Presentation forms, wide letters, circled digits and accented letters in their plain form."""
    kind = unicodedata.decomposition(c)
    if kind.startswith("<fraction>") or (kind.startswith("<super>") and cat == "No"):
        return c  # said by the verbaliser: ½, m²
    if cat in ("Nl", "No"):
        value = unicodedata.numeric(c, -1.0)
        return str(int(value)) if value >= 0 and value.is_integer() else c
    if cat[0] != "L" and not "\ufe50" <= c <= "\uff5e" and not "\ufb50" <= c <= "\ufdff":
        return c
    plain = unicodedata.normalize("NFKC", c)
    if plain != c:
        return "".join(m for x in plain.strip() for m in _map(x) if m not in (_MARK, _DROP, _HALF)) or _DROP
    base = unicodedata.normalize("NFD", c)[0]
    return base if base.isascii() and base.isalpha() else c


def _is_letter(c: str) -> bool:
    return bool(_LETTER.match(c))


class _Builder:
    """Collects the clean characters; a dropped character widens the span of the one before it."""

    __slots__ = ("chars", "starts", "ends", "marks", "half", "lead")

    def __init__(self) -> None:
        self.chars: list[str] = []
        self.starts: list[int] = []
        self.ends: list[int] = []
        self.marks: dict[int, str] = {}
        self.half = -1  # where a half-space was typed that may turn out to be meaningful
        self.lead = -1  # where a tatweel started that no letter stands before

    def add(self, c: str, i: int) -> None:
        if self.half >= 0:
            if self.chars and _is_letter(self.chars[-1]) and _is_letter(c):
                at = max(self.half, self.ends[-1])
                self._put(ZWNJ, at, max(at, self.half + 1))
            self.half = -1
        start = i
        if self.lead >= 0:
            if _is_letter(c):
                start = self.lead
            else:
                self._put("-", self.lead, i)  # «سلام ـ خوبی»: a tatweel on its own is a dash
            self.lead = -1
        if c in " \n" and self.chars and self.chars[-1] in " \n":
            if c == "\n":
                self.chars[-1] = c
            self.ends[-1] = i + 1
            return
        self._put(c, start, i + 1)

    def _put(self, c: str, start: int, end: int) -> None:
        self.chars.append(c)
        self.starts.append(start)
        self.ends.append(end)

    def drop(self, c: str, i: int) -> None:
        if self.chars and self.chars[-1] not in " \n" and (c != TATWEEL or _is_letter(self.chars[-1])):
            self.ends[-1] = i + 1
        elif c == TATWEEL and self.lead < 0:
            self.lead = i

    def mark(self, c: str, i: int) -> None:
        if not self.chars or not _is_letter(self.chars[-1]):
            return
        last = self.chars[-1]
        self.ends[-1] = i + 1
        if (last, c) in _COMPOSED:
            self.chars[-1] = _COMPOSED[last, c]
        elif c in DIACRITICS or (c == HAMZA and last == "ه"):
            k = len(self.chars) - 1
            if c not in self.marks.get(k, ""):
                self.marks[k] = self.marks.get(k, "") + c

    def finish(self, original: str) -> Normalized:
        if self.lead >= 0:
            self._put("-", self.lead, len(original))
        while self.chars and self.chars[-1] in " \n":
            self._pop()
        return Normalized(original, "".join(self.chars), self.starts, self.ends, self.marks)

    def _pop(self) -> None:
        self.chars.pop()
        self.starts.pop()
        self.ends.pop()


def _without(n: Normalized, cut: list[tuple[int, int]], ezafe: set[int]) -> Normalized:
    """`n` without the character ranges `cut`, each merged into the character before it."""
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    marks: dict[int, str] = {}
    edges = iter(cut)
    a, b = next(edges)
    for i, c in enumerate(n.text):
        if i >= b:
            a, b = next(edges, (len(n.text), len(n.text)))
        if a <= i < b:
            ends[-1] = n.ends[i]
            continue
        typed = n.marks.get(i, "") + (HAMZA if i in ezafe and HAMZA not in n.marks.get(i, "") else "")
        if typed:
            marks[len(chars)] = typed
        chars.append(c)
        starts.append(n.starts[i])
        ends.append(n.ends[i])
    return Normalized(n.original, "".join(chars), starts, ends, marks)


def _fold_repeats(n: Normalized) -> Normalized:
    """«سلاااام» is «سلام»: no Persian word has a letter three times. «ههه» and «خخخ» are laughter and stay."""
    cut = [(m.start() + 1, m.end()) for m in _LONG_RUN.finditer(n.text) if m.group(1) not in "هخ"]
    return _without(n, cut, set()) if cut else n


def _fold_ezafe(n: Normalized) -> Normalized:
    """«خانه‌ی», «خانه ی», «خانهء» become «خانه» with the ezafe mark that «خانهٔ» carries."""
    found = [m for m in _HE_YE.finditer(n.text) if n.text[m.start() + 1] != " " or _word_follows(n.text, m.end())]
    if not found:
        return n
    return _without(n, [(m.start() + 1, m.end()) for m in found], {m.start() for m in found})


def _word_follows(text: str, at: int) -> bool:
    return bool(re.match(r" [^\W_]| [«\"(]", text[at : at + 2]))


def normalize(text: str) -> Normalized:
    b = _Builder()
    for i, c in enumerate(text):
        clean = _map(c)
        if c == "¬" and b.chars and _is_letter(b.chars[-1]):  # the half-space of old Word files
            clean = _HALF
        if clean == _HALF:
            b.half = i if b.half < 0 else b.half
        elif clean == _DROP:
            b.drop(c, i)
        elif clean == _MARK:
            b.mark(c, i)
        elif c == "ۀ" or c == "ۂ":
            b.add("ه", i)
            b.mark(HAMZA, i)
        else:
            for x in clean:
                b.add(x, i)
    return _fold_ezafe(_fold_repeats(b.finish(text)))
