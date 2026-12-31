"""Dates and clock times. The day, the month and the year are linked: «دوازدهِ مردادِ ۱۴۰۳»."""
from __future__ import annotations

import re

from . import numbers
from .lexer import takes_mi
from .numbers import Said, cardinal, joined, ordinal
from .site import AMBIG, BEFORE_UNIT, LETTER, NOT_IN_WORD, UNITS, Expr, Site
from .vocabulary import (
    GREGORIAN_NAMES,
    JALALI_NAMES,
    MONTHS,
    MONTHS_WITH_OTHER_SENSE,
    linked,
    pause,
    placed,
    say,
)

_YMD = re.compile(r"(\d{4}|\d{2})([/.\-])(\d{1,2})\2(\d{1,2})(?![\d/]|[.\-]\d)")
_DMY = re.compile(r"(\d{1,2})([/.\-])(\d{1,2})\2(\d{4}|\d{2})(?![\d/]|[.\-]\d)")
_YEAR_MONTH = re.compile(r"(1[234]\d{2})/(0?[1-9]|1[0-2])(?![\d/.]|-\d)")
_MONTH_DAY = re.compile(r"(\d{1,2})/(\d{1,2})(?![\d/])")
_DATE_LEAD = re.compile("(?:تاریخ|مورخ|مورخه|سررسید)\\s*:?\\s*$")
_WEEKDAY = re.compile("(?:شنبه|جمعه)\\s*[،:]?\\s*$")
_STAMP = re.compile(r"-(?=\d\d:\d\d(?!\d))")  # «05/12-14:22», the way banks write the time of a payment
_MONTH_NAMES = "|".join(sorted(MONTHS, key=len, reverse=True))
DAY_MONTH = re.compile(
    rf"(\d{{1,2}}) ?(ا?م)? ?({_MONTH_NAMES}){NOT_IN_WORD}( ?ماه{NOT_IN_WORD})?"
    rf"(?: ?،? ?(?:(سال) )?(\d{{4}}|[04-9]\d)(?![\d/:]|[.,]\d|\s?(?:{UNITS})))?")


def _year(raw: str) -> int:
    """«۰۳» is 1403; «۹۸» is said as typed."""
    n = int(raw)
    return 1400 + n if len(raw) == 2 and n <= 15 else n


def _is_date(year: int, month: int, day: int) -> bool:
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return False
    if 80 <= year <= 99 or 1200 <= year <= 1499:  # Jalali: only the first six months have 31 days
        return day <= 30 or month <= 6
    return 1700 <= year <= 2199


def _day(n: int) -> list[Said]:
    """«پنجِ مهر»; the first of a month is «اول»."""
    return [Said("اول", "?avval", "ADJ")] if n == 1 else cardinal(n)


def _date(day: int, month: int, year: int, end: int, flags: list[str]) -> Expr:
    names = JALALI_NAMES if year < 1700 else GREGORIAN_NAMES
    out = linked(_day(day)) + linked(say(names[month - 1])) + cardinal(year)
    out[-1].ezafe = None
    return Expr(end, out, "date", flags)


def numeric_date(s: Site) -> Expr | None:
    if s.before in tuple("/.:"):
        return None
    for pattern in (_YMD, _DMY):
        m = s.match(pattern)
        if not m:
            continue
        first, middle, last = m.group(1), m.group(3), m.group(4)
        raw_year, raw_day = (first, last) if pattern is _YMD else (last, first)
        if len(raw_year) == 2 and m.group(2) != "/":
            continue
        year = _year(raw_year)
        month, day = int(middle), int(raw_day)
        flags = [AMBIG] if len(raw_year) == 2 else []
        if pattern is _DMY and year >= 1700:
            if month > 12 >= day:
                month, day = day, month  # 05/23/2024, the American order
            elif day <= 12 and day != month:
                flags = [AMBIG]
        if _is_date(year, month, day):
            return _date(day, month, year, m.end(), flags)
    return _partial_date(s)


def _partial_date(s: Site) -> Expr | None:
    m = s.match(_MONTH_DAY)
    if m and 1 <= int(m[1]) <= 12 and 1 <= int(m[2]) <= 31:
        named, stamped = _DATE_LEAD.search(s.left), s.match(_STAMP, m.end())
        if named or stamped or _WEEKDAY.search(s.left):
            end = stamped.end() if stamped else m.end()
            said = linked(_day(int(m[2]))) + say(JALALI_NAMES[int(m[1]) - 1])
            return Expr(end, pause(said) if stamped else said, "date", [] if named or stamped else [AMBIG])
    m = s.match(_YEAR_MONTH)
    if m and not s.match(BEFORE_UNIT, m.end()):
        return Expr(m.end(), linked(say(JALALI_NAMES[int(m[2]) - 1])) + cardinal(int(m[1])), "date", [AMBIG])
    return None


def day_and_month(s: Site) -> Expr | None:
    """«۱۲ مرداد ۱۴۰۳», «۵ام مهر ماه»: the day and the month are linked, and «مهر» can only be the month."""
    m = s.match(DAY_MONTH)
    if not m or not 1 <= int(m[1]) <= 31 or s.before in tuple("/.:-"):
        return None
    name = m[3]
    if name == "می" and not m[6] and _verb_follows(s.text, m.end(3)):
        return None
    if name == "صفر" and not (m[4] or m[6]):
        return None  # «۵ صفر» is five zeros
    day = ordinal(m[1]) if m[2] else _day(int(m[1]))
    out = placed(linked(day), m.start(1), m.end(2) if m[2] else m.end(1))
    month = placed([Said(name, MONTHS[name], "NOUN")], *m.span(3))
    tail = [month]
    if m[4]:
        tail.append(placed(say("ماه"), m.end(4) - 3, m.end(4)))
    if m[5]:
        tail.append(placed(say("سال"), *m.span(5)))
    if m[6]:
        for i, part in enumerate(tail):  # «مرداد ماهِ ۱۴۰۳»: no ezafe between the name and «ماه»
            if not (m[4] and i == 0):
                linked(part)
        tail.append(placed(cardinal(_year(m[6])), *m.span(6)))
    for part in tail:
        out += part
    out[-1].ezafe = None
    unsure = name in MONTHS_WITH_OTHER_SENSE and not (m[4] or m[6] or re.search("تاریخ|روز|شنبه|جمعه|تا|از", s.left))
    end = max(m.end(k) for k in (3, 4, 5, 6) if m[k])
    return Expr(end, out, "date", [AMBIG] if unsure else [])


_MONTH_AND_YEAR = re.compile(
    rf"({_MONTH_NAMES})( ماه)? (1[234]\d\d|19\d\d|20\d\d|[89]\d)(?![\d/:]|[.,]\d|\s?(?:{UNITS}))")


def month_and_year(s: Site) -> Expr | None:
    """«مهر ۱۴۰۳», «دی ماه ۹۸»."""
    m = s.match(_MONTH_AND_YEAR)
    if not m or m[1] in ("می", "مه") and int(m[3]) < 1900:
        return None
    name = placed([Said(m[1], MONTHS[m[1]], "NOUN")], *m.span(1))
    if m[2]:
        name += placed(say("ماه"), m.end(2) - 3, m.end(2))
    year = placed(cardinal(int(m[3])), *m.span(3))
    year[-1].ezafe = None
    return Expr(m.end(), linked(name) + year, "date")


def _verb_follows(text: str, at: int) -> bool:
    m = re.compile(f"[ \u200c]({LETTER}+)").match(text, at)
    return bool(m and takes_mi(m[1], "یکم"))


CLOCK = re.compile(r"(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\d:])")
_HALF_DAY = re.compile(r" ?(AM|PM|am|pm|a\.m\.|p\.m\.|ق\.ظ|ب\.ظ)(?![A-Za-z])")
PART_OF_DAY = re.compile(f" (?:صبح|شب|عصر|ظهر|بعد ?از ?ظهر|بامداد|غروب|نیمه\u200cشب|سحر|امروز|فردا|دیروز|امشب|دیشب|پس\u200cفردا){NOT_IN_WORD}")
OCLOCK = re.compile("ساعت(?:\u200cهای)?\\s*:?\\s*$")


def clock(s: Site) -> Expr | None:
    """«ده و نیم», «چهارده و سی دقیقه»."""
    m = s.match(CLOCK)
    if not m or s.before in tuple(":/.") or int(m[1]) > 24 or int(m[2]) > 59 or int(m[3] or 0) > 59:
        return None
    parts = [cardinal(int(m[1]))]
    if m[2] == "30" and int(m[1]) <= 12 and not m[3]:
        parts.append([numbers.said("نیم")])
    elif int(m[2]):
        parts.append(cardinal(int(m[2])) + say("دقیقه"))
    if int(m[3] or 0):
        parts.append(cardinal(int(m[3])) + say("ثانیه"))
    out, end = joined(parts), m.end()
    half = s.match(_HALF_DAY, end)
    if half:
        morning = half[1][0] in "aAق"
        name = "صبح" if morning else "ظهر" if int(m[1]) == 12 else "بعدازظهر" if int(m[1]) < 7 else "شب"
        out, end = linked(out) + say(name), half.end()
    elif s.match(PART_OF_DAY, end):
        linked(out)
    return Expr(end, out, "time")
