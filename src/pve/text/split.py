"""Dividing a long sentence at a safe place, so that its beginning can be spoken while the rest is made."""
from __future__ import annotations

from bisect import bisect_right
from itertools import accumulate

from ..ir import Break, Ezafe, Kind, Sentence, Word
from .lexer import CLOSING, OPENING
from .numbers import CARDINAL_WORDS

MIN_BEFORE, MIN_AFTER = 4, 3  # words a part has at least

_CONJUNCTIONS = {"و", "که", "اما", "ولی", "چون", "زیرا", "تا", "یا", "اگر", "وقتی", "بلکه", "سپس", "پس"}


def _speakable(w: Word) -> bool:
    return w.kind not in (Kind.PUNCT, Kind.SYMBOL)


def _inseparable(left: Word, right: Word) -> bool:
    """One expression, a word and its punctuation, or two words linked by a written ezafe."""
    same = (left.start, left.end) == (right.start, right.end)
    return same or right.kind is Kind.PUNCT or left.ezafe_hard in (Ezafe.E, Ezafe.YE)


def cuts(words: list[Word]) -> list[tuple[int, int]]:
    """Places where a sentence may be divided: (words before it, quality 1..3).

    3 after «؛» or «:» or an ellipsis, 2 after «،» or a dash, 1 before a conjunction. Never inside a
    number, a quotation or a bracket, nor after a written ezafe.
    """
    out: list[tuple[int, int]] = []
    depth = 0
    for i in range(1, len(words)):
        left, right = words[i - 1], words[i]
        if left.kind is Kind.PUNCT:
            depth = max(0, depth + (left.norm in OPENING) - (left.norm in CLOSING))
        if depth or _inseparable(left, right):
            continue
        quality = _after_mark(words, i) if left.kind is Kind.PUNCT else _before_conjunction(left, right)
        if quality:
            out.append((i, quality))
    return out


def _after_mark(words: list[Word], i: int) -> int:
    mark = words[i - 1].norm
    before = next((words[k] for k in range(i - 2, max(-1, i - 6), -1) if _speakable(words[k])), None)
    if before is not None and before.norm in CARDINAL_WORDS and words[i].norm in CARDINAL_WORDS:
        return 0  # a number read in groups, or two amounts side by side
    return 3 if mark in "؛:…" else 2 if mark in "،-/" else 0


def _before_conjunction(left: Word, right: Word) -> int:
    return int(right.norm in _CONJUNCTIONS and not right.readings and left.norm not in CARDINAL_WORDS)


def split_sentence(sentence: Sentence, max_words: int) -> list[Sentence]:
    """The sentence in parts of at most `max_words` words, cut at the best place in reach.

    Where no safe place is in reach the cut falls between two words that belong to no number and no
    written ezafe. The parts keep their spans; only the last keeps the terminal.
    """
    words = sentence.words
    spoken = list(accumulate((_speakable(w) for w in words), initial=0))  # words with a sound before each place
    if max_words <= 0 or spoken[-1] <= max_words:
        return [sentence]
    parts: list[Sentence] = []
    at = 0
    while spoken[-1] - spoken[at] > max_words:
        cut = _best_cut(words, spoken, at, max_words)
        head = words[at:cut]
        head[-1].brk = max(head[-1].brk, Break.MINOR)
        parts.append(Sentence(head, min(w.start for w in head), max(w.end for w in head), ""))
        at = cut
    rest = words[at:]
    parts.append(Sentence(rest, min(w.start for w in rest), sentence.end, sentence.terminal))
    return parts


def _best_cut(words: list[Word], spoken: list[int], at: int, max_words: int) -> int:
    """The place of the best cut after `at`: a stronger mark wins, then the later place."""
    limit = bisect_right(spoken, spoken[at] + max_words) - 1  # the last place with no more than max_words before it
    best, best_score = 0, 0.0
    for offset, quality in cuts(words[at : limit + 1]):
        before = spoken[at + offset] - spoken[at]
        after = spoken[-1] - spoken[at + offset]
        score = quality + before / max_words
        if before >= min(MIN_BEFORE, max_words) and after >= MIN_AFTER and score >= best_score:
            best, best_score = at + offset, score
    if best:
        return best
    return next((i for i in range(limit, at, -1) if not _inseparable(words[i - 1], words[i])), limit)
