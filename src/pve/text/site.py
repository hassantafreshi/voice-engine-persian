"""What a rule of the verbaliser sees (`Site`) and what it answers (`Expr`)."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from .normalize import LETTERS
from .numbers import Said

AMBIG = "W-AMBIG"

LETTER = f"[{LETTERS}\u200c]"
NOT_IN_WORD = f"(?!{LETTER})"
WORD_START = f"(?<!{LETTER})"

_MONEY = "تومان|تومن|ریال|میلیون|میلیارد|هزار|دلار|یورو"
_COUNTER = f"(?:تا|برگ|ماه|روز)(?:یی|ی|ه|ش|ست|ها|های)?{NOT_IN_WORD}"
UNITS = (
    f"{_MONEY}|درجه|گرم|مثقال|سوت|درصد|درهم|سکه|قلم|عدد|فقره|نفر|مشتری|دقیقه|ثانیه|ساعت|واحد|قطعه|برابر|ریشتر|هکتار|اینچ|سانت"
    f"|کیلو|متر(?!و)|لیتر|تن{NOT_IN_WORD}|{_COUNTER}"
)
BEFORE_UNIT = re.compile(rf" ?(?:{UNITS}|%|[$€£¥₺₽₹₿﷼])")
BEFORE_MONEY = re.compile(rf" ?(?:{_MONEY})")
BEFORE_RIAL = re.compile(" ?(?:تومان|تومن|ریال|ت(?!\\w))")
_ENDS_CLAUSE = frozenset(".!?؟\n0123456789")
_LEFT_REACH = 80


@dataclass(slots=True)
class Site:
    """Where a rule is tried: the clean text, the position, and what was said just before it."""

    text: str
    pos: int
    last_cls: str = ""      # the class of the expression before this one
    last_end: int = -1
    last_digits: int = 0    # how many digits it had
    _left: str | None = None

    @property
    def left(self) -> str:
        """The clause before the expression: back to a digit or the end of a sentence."""
        if self._left is None:
            k = self.pos
            floor = max(0, self.pos - _LEFT_REACH)
            while k > floor and self.text[k - 1] not in _ENDS_CLAUSE:
                k -= 1
            self._left = self.text[k : self.pos]
        return self._left

    @property
    def before(self) -> str:
        """The character right before the expression."""
        return self.text[self.pos - 1 : self.pos]

    def match(self, pattern: re.Pattern[str], at: int | None = None) -> re.Match[str] | None:
        return pattern.match(self.text, self.pos if at is None else at)

    def follows(self, *classes: str) -> bool:
        """Is this one more of the same: «... یا ۹۱۲...», «فاکتورهای ۱۲۰، ۱۲۵ و ۱۳۰»?"""
        return self.last_cls in classes and bool(_AND_ANOTHER.fullmatch(self.text, self.last_end, self.pos))

    def line_start(self) -> bool:
        return self.before in ("", "\n")


@dataclass(slots=True)
class Expr:
    end: int
    said: list[Said]
    cls: str
    flags: list[str] = field(default_factory=list)


Rule = Callable[[Site], "Expr | None"]
_AND_ANOTHER = re.compile(r"\s?(?:یا|و|،|,|/|-|یا به|و به)\s?")


def digits_of(s: str) -> str:
    return re.sub(r"\D", "", s)
