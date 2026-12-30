"""Two or more numbers with a sign between them: scores, ratios, ranges, versions, list numbers."""
from __future__ import annotations

import re
from dataclasses import replace

from . import numbers
from .dates import CLOCK, clock
from .numbers import cardinal, groups, number
from .quantities import (
    PERCENT,
    THOUSANDS_DOTS,
    Amount,
    after_number,
    amount_at,
    slash_grouped,
)
from .site import AMBIG, BEFORE_UNIT, NOT_IN_WORD, WORD_START, Expr, Site
from .vocabulary import pause, say

_PAIR = re.compile(r"(\d{1,3}) ?([-:]) ?(\d{1,3})(?![\d/%]|[.٫:]\d)")
_SPORT = re.compile(
    f"{WORD_START}(?:نتیجه|بازی|مسابقه|برد|باخت|شکست|پیروز|مساوی|گل{NOT_IN_WORD}|ست{NOT_IN_WORD}|گیم|پنالتی|دربی|فینال|تیم|امتیاز"
    "|برنده|بازنده|پرسپولیس|استقلال|سپاهان|رئال|بارسلونا)")
_RATIO = re.compile(r"(\d{1,3}):(\d{1,3})(?![\d:.])")


def _is_score(s: Site, end: int) -> bool:
    after = re.split("[.!?؟\n]", s.text[end : end + 40], maxsplit=1)[0]
    return not s.match(BEFORE_UNIT, end) and bool(_SPORT.search(s.left) or _SPORT.search(after))


def score(s: Site) -> Expr | None:
    """«۳-۱» in a sentence about a match is «سه بر یک»; «۳:۱» elsewhere «سه به یک»."""
    time = s.match(CLOCK)
    if time and int(time[1]) <= 24:
        return None
    m = s.match(_PAIR)
    if m and s.before not in tuple("-:/.") and not (m[1][0] == "0" and len(m[1]) > 1) and _is_score(s, m.end()):
        return Expr(m.end(), cardinal(int(m[1])) + say("بر", "ADP") + cardinal(int(m[3])), "score")
    m = s.match(_RATIO)
    if m and s.before not in tuple(":/."):
        return Expr(m.end(), number(m[1]) + say("به", "ADP") + number(m[2]), "ratio", [AMBIG])
    return None


_DOTTED = re.compile(r"\d+(?:\.\d+){2,}(?!\d)")
_VERSION_LEAD = re.compile("(?:نسخه|ورژن|اندروید|ویندوز|پایتون|آی\u200c?او\u200c?اس|[A-Za-z]-?)[^0-9]{0,2}$")
_ONE_DOT = re.compile(r"(\d+)\.(\d+)(?![\d.])")


def dotted(s: Site) -> Expr | None:
    """Versions, addresses and section numbers: «یک نقطه دو نقطه سه». «۱.۲۵۰.۰۰۰» is an amount."""
    m = s.match(_DOTTED)
    if m and (not s.match(THOUSANDS_DOTS) or is_address(m.group())):
        parts = m.group().split(".")
    else:
        m = s.match(_ONE_DOT)
        if not m or not _VERSION_LEAD.search(s.left) or s.match(BEFORE_UNIT, m.end()):
            return None
        parts = [m[1], m[2]]
    out = number(parts[0])
    for p in parts[1:]:
        out += say("نقطه") + number(p)
    return Expr(m.end(), out, "version")


def is_address(dots: str) -> bool:
    parts = dots.split(".")
    return len(parts) == 4 and all(len(p) <= 3 and p == str(int(p)) and int(p) <= 255 for p in parts)


_BULLET = re.compile(r"(\d{1,2})(?:[.)]| ?-)(?= ?[^\s\d])")


def list_item(s: Site) -> Expr | None:
    """«۱. طلا» at the start of a line: the number and a pause, not a sentence of its own."""
    m = s.match(_BULLET)
    if m and s.line_start() and (s.text[m.end() : m.end() + 1] == " " or m.group()[-1] == ")"):
        return Expr(m.end(), pause(cardinal(int(m[1]))), "item")
    return None


_DASH = re.compile(" ?- ?")
_RANGE_LEAD = re.compile("صفحه|صفحات|سال|بین|از|ساعت|سن|قیمت|حدود|طبقه|ماده|فصل|دوره|تاریخ")


def span_of_values(s: Site) -> Expr | None:
    """«۵-۱۰ گرم», «۱۳۹۸-۱۴۰۲», «۱۰%-۱۵%», «۸:۰۰-۱۲:۳۰»: from the smaller to the larger with «تا»."""
    if s.before in tuple("-/.:"):
        return None
    low = clock(s)
    if low is None:
        return _span_of_amounts(s)
    dash = s.match(_DASH, low.end)
    high = clock(_beyond(s, dash.end())) if dash else None
    return Expr(high.end, low.said + say("تا", "ADP") + high.said, "range") if high else None


_MORE_PARTS = re.compile(r"[-/]\d")


def _beyond(s: Site, pos: int) -> Site:
    """The same clause read on from `pos`, for the second half of a range."""
    return replace(s, pos=pos, last_cls="", last_end=-1, _left=s.left)


def _span_of_amounts(s: Site) -> Expr | None:
    low = amount_at(s, s.pos)
    if low is None or low.value is None or _has_leading_zero(s, s.pos):
        return None
    percent = s.match(PERCENT, low.end)
    dash = s.match(_DASH, percent.end() if percent else low.end)
    high = amount_at(s, dash.end()) if dash else None
    if dash is None or high is None or high.value is None or _has_leading_zero(s, dash.end()) or low.value >= high.value:
        return None
    sure = bool(s.match(BEFORE_UNIT, high.end) or _RANGE_LEAD.search(s.left) or _are_years(low, high))
    if low.value >= 10_000 and not sure:
        return None  # two long numbers with a hyphen are a code
    right = after_number(_beyond(s, dash.end()), high, high.end, high.said, [])
    if s.match(_MORE_PARTS, right.end):
        return None
    flags = [] if sure or right.cls != "number" else [AMBIG]
    return Expr(right.end, low.said + say("تا", "ADP") + right.said, "range", flags)


def _are_years(low: Amount, high: Amount) -> bool:
    """«(۱۲۸۱-۱۳۳۰)»"""
    a, b = low.value or 0, high.value or 0
    return 1200 <= a < b <= 1500 or 1500 <= a < b <= 2100


def _has_leading_zero(s: Site, at: int) -> bool:
    return s.text[at] == "0" and s.text[at + 1 : at + 2].isdigit()


_RUN = re.compile(r"\d+(?:[-/]\d+)+")


def parts(s: Site) -> Expr | None:
    """Digits with hyphens or slashes that fit no class: one group after another."""
    m = s.match(_RUN)
    if m and not slash_grouped(s, s.pos) and (len(re.split("[-/]", m.group())) > 2 or "-" in m.group()):
        return Expr(m.end(), groups(numbers.split_document(re.split("[-/]", m.group()))), "parts", [AMBIG])
    return None
