"""The hard filter for diacritics the writer typed: «کُشتی» keeps koSti and drops kaSti.

Marks may be partial: a letter without a mark says nothing. Every reading is cut into one chunk per
letter (`spelling.alignments`) and the vowel after each marked letter is compared with the mark. The old
habits of vocalising are accepted: a fatha before و is /ow/, before ی is /ey/, before ا is /A/, before a
silent ه is /e/; a damma before و is /u/, a kasra before ی is /i/.
"""
from __future__ import annotations

from .spelling import (
    DAGGER,
    DAMMA,
    FATHA,
    FATHATAN,
    KASRA,
    MARKS,
    SHADDA,
    SUKUN,
    ZWNJ,
    alignments,
    fold,
)

_VOWELS = "aeoAiu"


def split_marks(marked: str) -> tuple[str, list[str]]:
    """The folded letters of a typed form and the marks on each of them."""
    letters: list[str] = []
    marks: list[str] = []
    for c in marked:
        if c in MARKS:
            if marks:
                marks[-1] += c
        elif c != "ـ":
            letters.append(c)
            marks.append("")
    word = fold("".join(letters))
    if len(word) != len(letters):                   # a doubled or trailing ZWNJ was folded away
        kept = [(a, b) for i, (a, b) in enumerate(zip(letters, marks))
                if not (a == ZWNJ and (i in (0, len(letters) - 1) or letters[i - 1] == ZWNJ))]
        marks = [b for _, b in kept]
        if len(marks) != len(word):
            marks = [""] * len(word)
    return word, marks


def _fits(word: str, marks: list[str], al: tuple[str, ...], shadda: bool, last: bool) -> bool:
    n = len(word)
    for i, m in enumerate(marks):
        if not m or (i == n - 1 and not last):
            continue
        chunk = al[i]
        nxt = word[i + 1] if i + 1 < n else ""
        after = al[i + 1] if i + 1 < n else ""
        vowel = chunk[-1:] if chunk[-1:] in tuple(_VOWELS) else ""
        if FATHATAN in m:
            if not (chunk.endswith("an") or (vowel == "a" and after == "n") or after == "an"):
                return False
        elif FATHA in m:
            if not (vowel == "a" or (not vowel and (nxt in ("ا", "آ") and after[:1] == "A" or nxt == "و" and after == "ow"))
                    or (vowel == "e" and (nxt == "ی" and after[:1] == "y" or nxt == "ه" and after == ""))):
                return False
        elif DAMMA in m:
            if not (vowel == "o" or (nxt == "و" and after in ("u", "ow", "o")) or (word[i] == "و" and vowel == "u")):
                return False
        elif KASRA in m:
            if not (vowel == "e" or (nxt == "ی" and after[:1] == "i") or (word[i] == "ی" and vowel == "i")):
                return False
        elif SUKUN in m:
            if vowel and not (word[i] in "ویا" and len(chunk) == 1):
                return False
        elif DAGGER in m and vowel != "A" and after[:1] != "A":
            return False
        if SHADDA in m and shadda:
            body = chunk.rstrip(_VOWELS)
            if not (len(body) > 1 and body[0] == body[1]):
                return False
    return True


def compatible(marked: str, readings: list[str]) -> list[bool]:
    """Which readings agree with the typed form. A mark no known reading can satisfy is relaxed in this order:
    the shadda (sources often drop gemination), then the mark on the last letter (a final kasra is an ezafe)."""
    word, marks = split_marks(marked)
    if not any(marks):
        return [True] * len(readings)
    cut = [alignments(word, p) for p in readings]
    for shadda, last in ((True, True), (False, True), (True, False), (False, False)):
        ok = [any(_fits(word, marks, al, shadda, last) for al in als) for als in cut]
        if any(ok):
            return ok
    return [False] * len(readings)


def geminate(marked: str, phones: str) -> str:
    """The reading with the consonants doubled that carry a typed shadda."""
    word, marks = split_marks(marked)
    if not any(SHADDA in m for m in marks):
        return phones
    for al in alignments(word, phones):
        if _fits(word, marks, al, False, False):
            return "".join(c[0] + c if SHADDA in m and c[:1] not in ("", *_VOWELS) and c[1:2] != c[0] else c
                           for c, m in zip(al, marks))
    return phones
