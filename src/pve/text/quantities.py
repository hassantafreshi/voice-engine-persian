"""Amounts with their sign, currency, unit or ending: «-۵ درجه», «$1.5M», «۳/۵ درصد», «۵ام»."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace

from ..phonemes import VOWELS
from . import numbers
from .dates import OCLOCK, PART_OF_DAY
from .numbers import Said, decimal, groups, joined, number
from .site import (
    AMBIG,
    BEFORE_MONEY,
    BEFORE_RIAL,
    BEFORE_UNIT,
    LETTER,
    NOT_IN_WORD,
    Expr,
    Site,
    digits_of,
)
from .vocabulary import AFTER_YEAR, linked, placed, say

THOUSANDS_DOTS = re.compile(r"\d{1,3}(?:\.\d{3}){2,}(?![.\d])")

CURRENCY = {"$": "دلار", "€": "یورو", "£": "پوند", "¥": "ین", "₺": "لیر", "₽": "روبل", "₹": "روپیه", "₿": "بیت‌کوین", "﷼": "ریال",
             "USD": "دلار", "EUR": "یورو", "GBP": "پوند", "IRR": "ریال", "IRT": "تومان", "AED": "درهم", "TRY": "لیر", "CNY": "یوان",
             "USDT": "تتر", "BTC": "بیت‌کوین"}
_MAGNITUDES = {"K": "هزار", "k": "هزار", "M": "میلیون", "B": "میلیارد", "million": "میلیون", "billion": "میلیارد",
               "هزار": "هزار", "میلیون": "میلیون", "میلیارد": "میلیارد"}
_UNIT_NAMES = {
    "km/h": "کیلومتر بر ساعت", "m/s": "متر بر ثانیه", "km": "کیلومتر", "m²": "مترِ مربع", "m2": "مترِ مربع", "m³": "مترِ مکعب",
    "m3": "مترِ مکعب", "km²": "کیلومترِ مربع", "km2": "کیلومترِ مربع", "cm²": "سانتی‌مترِ مربع", "cm2": "سانتی‌مترِ مربع",
    "cm³": "سانتی‌مترِ مکعب", "m": "متر", "cm": "سانتی‌متر", "mm": "میلی‌متر", "kg": "کیلوگرم", "Kg": "کیلوگرم", "KG": "کیلوگرم",
    "gr": "گرم", "g": "گرم", "mg": "میلی‌گرم", "μg": "میکروگرم", "mcg": "میکروگرم", "l": "لیتر", "L": "لیتر", "lit": "لیتر",
    "ml": "میلی‌لیتر", "mL": "میلی‌لیتر", "cc": "سی‌سی", "kWh": "کیلووات ساعت", "kwh": "کیلووات ساعت", "kW": "کیلووات", "kw": "کیلووات",
    "MW": "مگاوات", "W": "وات", "w": "وات", "V": "ولت", "v": "ولت", "A": "آمپر", "mAh": "میلی‌آمپر ساعت", "mah": "میلی‌آمپر ساعت",
    "Hz": "هرتز", "kHz": "کیلوهرتز", "MHz": "مگاهرتز", "GHz": "گیگاهرتز", "KB": "کیلوبایت", "kb": "کیلوبایت", "MB": "مگابایت",
    "mb": "مگابایت", "GB": "گیگابایت", "gb": "گیگابایت", "Gb": "گیگابایت", "TB": "ترابایت", "tb": "ترابایت", "Mbps": "مگابیت بر ثانیه",
    "Mb/s": "مگابیت بر ثانیه", "Gbps": "گیگابیت بر ثانیه", "MB/s": "مگابایت بر ثانیه", "°C": "درجهِ سانتی‌گراد", "℃": "درجهِ سانتی‌گراد",
    "°F": "درجهِ فارنهایت", "℉": "درجهِ فارنهایت", "°": "درجه", "px": "پیکسل", "inch": "اینچ", "in": "اینچ", "ft": "فوت", "ton": "تن",
    "cal": "کالری", "kcal": "کیلوکالری", "h": "ساعت", "hr": "ساعت", "min": "دقیقه", "s": "ثانیه", "sec": "ثانیه", "ms": "میلی‌ثانیه",
}


def _alternatives(names: dict[str, str]) -> str:
    return "|".join(re.escape(k) for k in sorted(names, key=len, reverse=True))


_AFTER_UNIT = r"(?![A-Za-z0-9²³/])"
_UNIT = re.compile(rf" ?({_alternatives(_UNIT_NAMES)}){_AFTER_UNIT}")
_CURRENCY_AFTER = re.compile(rf" ?({_alternatives(CURRENCY)})(?![A-Za-z])")
_CURRENCY_BEFORE = re.compile(rf"({_alternatives(CURRENCY)}) ?(?=[+-]?\d)")
_TOMAN_SHORT = re.compile(rf" ?ت(?!{LETTER}|[.،]?\d| \d)")
_MAGNITUDE = re.compile(rf" ?(?:({_alternatives({k: v for k, v in _MAGNITUDES.items() if len(k) > 1})}){NOT_IN_WORD}|([KkMB])(?![A-Za-z]))")
PERCENT = re.compile(" ?%")
_MINUS_BEHIND = re.compile("-(?= ?درجه)")  # «۵- درجه», as a right-to-left editor shows it
_PERCENT_BEFORE = re.compile(r"% ?(?=\d)")
_CURRENT = re.compile("فیوز|جریان|برق|باتری|باطری|شارژر|آداپتور|ولت|آمپر|[Vv] ?$")  # else «کلاس ۱۰A» is a letter
_SIGN = re.compile(r"([+\-]|±|~|≈|<=|>=|[<>≤≥]) ?(?=[\d$€£¥])")
_ABOUT = re.compile("(?:حدود|حدوداً?|تقریباً?) ?$")
_SIGNS = {"+": "مثبت", "-": "منفی", "±": "مثبت منفی", "~": "حدود", "≈": "حدود", "<": "کمتر از", ">": "بیشتر از",
          "≤": "کمتر یا مساوی", "<=": "کمتر یا مساوی", "≥": "بیشتر یا مساوی", ">=": "بیشتر یا مساوی"}

_GROUPED = re.compile(r"\d{1,3}(?:[,٬']\d{3})+(?!\d)")
_GROUPED_FA = re.compile(r"\d{1,3}(?:،\d{3})+(?!\d)")
_GROUPED_SLASH = re.compile(r"\d{1,3}(?:/\d{3})+(?![/\d])")
_POINT = re.compile(r"[.٫](\d+)(?![.\d])")
_SLASH = re.compile(r"(\d+)/(\d+)(?![/\d])")
_INTEGER = re.compile(r"\d+")
_ONE_DOTTED_GROUP = re.compile(r"([1-9]\d{0,2})\.(\d{3})(?![.\d])")
_VULGAR = re.compile(r"(\d*) ?([¼-¾⅐-⅞])")
_CUPS = re.compile(" (?:لیوان|فنجان|پیمانه|قاشق|استکان|بسته|راه|ساعت)")
_KITCHEN_WEIGHT = re.compile(f" کیلو{NOT_IN_WORD}")  # «۱/۲ کیلو» is half a kilo, «۲/۵ کیلو» two and a half
_MARKS_LEAD = re.compile("نمره|معدل|میانگین")
_ADDRESS_LEAD = re.compile("(?:پلاک|واحد|ماده|بند|ردیف|بخشنامه|مصوبه|نامه|اصل|آیه|سوره)[^0-9]{0,12}$")
_PRESSURE = re.compile("فشار")
_FRACTION_BOTTOMS = {2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 32, 100, 1000}


@dataclass(slots=True)
class Amount:
    end: int
    said: list[Said]
    whole: bool = False          # a plain whole number, which may take an ordinal ending
    value: float | None = None
    flags: list[str] = field(default_factory=list)


def _whole(raw: str, end: int) -> Amount:
    d = digits_of(raw)
    # Typed with separators it is an amount however long it is.
    words = number(d, typed_as_amount=len(raw) > len(d))
    return Amount(end, words, True, float(d))


def amount_at(s: Site, at: int) -> Amount | None:
    """The number that starts at `at`, in any of its spellings, without sign or unit."""
    m = s.match(_VULGAR, at)
    if m:
        part = _part(*_vulgar_parts(m[2]))
        return Amount(m.end(), joined([number(m[1]), part]) if m[1] else part)
    m = s.match(_GROUPED, at) or persian_grouped(s, at) or s.match(THOUSANDS_DOTS, at)
    if m:
        point = None if "." in m.group() else s.match(_POINT, m.end())
        if point:
            whole = digits_of(m.group())
            words = number(whole, typed_as_amount=True) + decimal("0", point[1])[1:]
            return Amount(point.end(), words, value=float(f"{whole}.{point[1]}"))
        return _whole(m.group(), m.end())
    m = s.match(_ONE_DOTTED_GROUP, at)
    if m and s.match(BEFORE_RIAL, m.end()):
        return _whole(m.group(), m.end())
    m = slash_grouped(s, at)
    if m:
        return _whole(m.group(), m.end())
    m = s.match(_SLASH, at)
    if m:
        return _slashed(s, m)
    m = s.match(_INTEGER, at)
    if not m:
        return None
    point = s.match(_POINT, m.end())
    if point:
        unsure = s.text[m.end()] == "." and len(point[1]) == 3 and not s.match(BEFORE_UNIT, point.end())
        value = float(f"{m.group()}.{point[1]}")
        return Amount(point.end(), decimal(m.group(), point[1]), value=value, flags=[AMBIG] if unsure else [])
    return _whole(m.group(), m.end())


def _vulgar_parts(c: str) -> tuple[str, str]:
    top, _, bottom = unicodedata.normalize("NFKC", c).partition("\u2044")
    return top, bottom


def _part(top: str, bottom: str) -> list[Said]:
    """A half is «نیم», the rest «سه چهارم»."""
    return [numbers.said("نیم")] if (top, bottom) == ("1", "2") else numbers.fraction(top, bottom)


def persian_grouped(s: Site, at: int) -> re.Match[str] | None:
    """«۲۵۰،۰۰۰» is an amount and «۱۲۰،۱۲۵» a list: the comma alone does not say which."""
    m = s.match(_GROUPED_FA, at)
    if m and (m.group().count("،") > 1 or m.group().endswith("000") or s.match(BEFORE_UNIT, m.end())):
        return m
    return None


def slash_grouped(s: Site, at: int) -> re.Match[str] | None:
    """«۲/۵۰۰/۰۰۰», the thousands of a handwritten invoice; with one slash only before money."""
    m = s.match(_GROUPED_SLASH, at)
    if m and (s.match(BEFORE_RIAL, m.end()) or (m.group().count("/") > 1 and m.group().endswith("/000"))):
        return m
    return None


def _slashed(s: Site, m: re.Match[str]) -> Amount:
    """A slash is the decimal mark of Persian typing («۳/۵ درصد»), a fraction bar, or just a slash between
    two numbers."""
    top, bottom, end = m[1], m[2], m.end()
    cooking = s.match(_CUPS, end) or (m.group() in ("1/2", "1/4", "3/4") and s.match(_KITCHEN_WEIGHT, end))
    unit = s.match(BEFORE_UNIT, end) and not cooking
    if _PRESSURE.search(s.left):
        return Amount(end, number(top) + say("روی", "ADP") + number(bottom))
    if m.group() == "24/7" or _ADDRESS_LEAD.search(s.left) or len(bottom) > 3 or len(top) > 3 or (len(top) > 1 and top[0] == "0"):
        return Amount(end, groups([top, bottom]))
    fraction = 0 < int(top) < int(bottom) and int(bottom) in _FRACTION_BOTTOMS and bottom[0] != "0"
    if fraction and not unit and not _MARKS_LEAD.search(s.left):
        return Amount(end, _part(top, bottom) if cooking else numbers.fraction(top, bottom), flags=[AMBIG])
    return Amount(end, decimal(top, bottom), flags=[] if unit or _MARKS_LEAD.search(s.left) else [AMBIG])


def quantity(s: Site) -> Expr | None:
    """A number with whatever stands before it (sign, currency, «%») and after it (ending, unit, currency)."""
    at, out, flags = s.pos, [], []
    m = s.match(_SIGN)
    if m:
        if m[1] in "+-" and not _is_sign(s):
            return None
        said_already = m[1] in "~≈" and _ABOUT.search(s.left)
        out, at = [] if said_already else say(_SIGNS[m[1]], "ADJ"), m.end()
    money = s.match(_CURRENCY_BEFORE, at)
    if money:
        at = money.end()
        late = s.match(_SIGN, at)
        if late and late[1] in "+-":
            out, at = say(_SIGNS[late[1]], "ADJ"), late.end()
    percent = None if money else s.match(_PERCENT_BEFORE, at)
    amount = amount_at(s, percent.end() if percent else at)
    if amount is None:
        return None
    out, end = out + amount.said, amount.end
    flags += amount.flags
    if percent:
        return Expr(end, out + say("درصد"), "percent", flags)
    if money:
        end = _add_magnitude(s, end, out, after_symbol=True)
        return Expr(end, out + say(CURRENCY[money[1]]), "money", flags)
    return after_number(s, amount, end, out, flags)


_LEADING_POINT = re.compile(r"[.٫](\d+)(?![.\d])")


def leading_point(s: Site) -> Expr | None:
    """«.5» is «صفر ممیز پنج»."""
    m = s.match(_LEADING_POINT)
    if m is None or s.before.isalnum():
        return None
    return after_number(s, Amount(m.end(), []), m.end(), decimal("0", m[1]), [])


def _is_sign(s: Site) -> bool:
    """A hyphen is a minus only with nothing before it: not after a word, a number or in «- ۵ عدد»."""
    before = s.before
    if before and (before.isalnum() or before in "\u200c)%"):
        return False
    spaced = s.text[s.pos + 1 : s.pos + 2] == " "
    if s.text[s.pos] == "-" and spaced:
        return False
    return not (before == " " and s.last_end == s.pos - 1 and spaced)


def after_number(s: Site, amount: Amount, end: int, out: list[Said], flags: list[str]) -> Expr:
    if amount.whole:
        ending = _ending(s, end, out)
        if ending:
            return Expr(ending, out, "ordinal" if out[-1].pos == "ADJ" else "number", flags)
    m = s.match(PERCENT, end)
    if m:
        return Expr(m.end(), out + say("درصد"), "percent", flags)
    if s.match(_MINUS_BEHIND, end):
        return Expr(end + 1, say("منفی", "ADJ") + out, "number", flags)
    if s.text[end : end + 1] == "‰":
        return Expr(end + 1, out + say("در هزار"), "percent", flags)
    powered = _power(s, end, out)
    if powered:
        return Expr(powered, out, "number", flags)
    special = _carat_or_generation(s, amount, end)
    if special:
        a, b = special[1].span(1)
        return Expr(special[1].end(), out + placed(say(special[0]), a, b), "unit", flags + ([AMBIG] if special[0] == "عیار" else []))
    grown = _add_magnitude(s, end, out)
    m = s.match(_CURRENCY_AFTER, grown)
    if m:
        return Expr(m.end(), out + placed(say(CURRENCY[m[1]]), *m.span(1)), "money", flags)
    m = s.match(_TOMAN_SHORT, grown)
    if m:
        return Expr(m.end(), out + placed(say("تومان"), m.end() - 1, m.end()), "money", flags)
    if grown != end:
        return Expr(grown, out, "number", flags)
    m = s.match(_UNIT, end)
    if m and not (m[1] == "in" and m.group()[0] == " ") and (m[1] != "A" or _CURRENT.search(s.left)):  # «5 in ...» is English
        return Expr(m.end(), out + placed(say(_UNIT_NAMES[m[1]]), *m.span(1)), "unit", flags)
    if s.match(PART_OF_DAY, end) and OCLOCK.search(s.left):
        linked(out)
    elif not s.match(BEFORE_UNIT, end):
        out[-1].ezafe = None  # «۲۵ کتاب» has none, «ماده ۵ قانون» has one: for the structural passes to say
    return Expr(end, out, "number", flags)


def _add_magnitude(s: Site, end: int, out: list[Said], after_symbol: bool = False) -> int:
    """«500K», «$1.5M», «$5 میلیون». A typed Persian magnitude is taken in only between a symbol and its name."""
    m = s.match(_MAGNITUDE, end)
    if not m or (not after_symbol and not (m[2] or m[1].isascii())):
        return end
    if m[2] and not after_symbol and (m.group()[0] == " " or (m[2] == "B" and not s.match(BEFORE_MONEY, m.end()))):
        return end  # «۵ K», «گیت ۱۴B» are no magnitudes
    a, b = m.span(1) if m[1] else m.span(2)
    out += placed(say(_MAGNITUDES[m[1] or m[2]], "NUM"), a, b)
    return m.end()


_CARAT = re.compile(r" ?([Kk])(?![A-Za-z])")
_GENERATION = re.compile(r"([Gg])(?![A-Za-z])")
_GOLD = re.compile("طلا|سکه|عیار|انگشتر|گردنبند|زنجیر|النگو|gold")


def _carat_or_generation(s: Site, amount: Amount, end: int) -> tuple[str, re.Match[str]] | None:
    """«طلای 18K» is a carat, not eighteen thousand; «اینترنت 5G» is not five grams."""
    m = s.match(_CARAT, end)
    if m and amount.value in (9, 10, 14, 18, 21, 22, 24) and _GOLD.search(s.left):
        return "عیار", m
    m = s.match(_GENERATION, end)
    if m and amount.value in (2, 3, 4, 5, 6) and (m[1] == "G" or re.search("اینترنت|شبکه|نسل|آنتن|سیم", s.left)):
        return "جی", m
    return None


_ORDINAL_END = re.compile(f"(?: ?ا|و)?م(?:ین)?{NOT_IN_WORD}|(?:st|nd|rd|th)(?![A-Za-z])")
_ERA_GLUED = re.compile(f"[مشق]{NOT_IN_WORD}")  # «۲۰۲۴م» is a year, not the 2024th
_IS = re.compile(f"ه{NOT_IN_WORD}(?!\\.? ?[شق]{NOT_IN_WORD})")
_INDEFINITE = re.compile(f"ی(ها|\u200cها)?(ی)?{NOT_IN_WORD}")


def _ending(s: Site, end: int, out: list[Said]) -> int:
    """An ending typed on the digits: «۵ام», «۳۰مین», «ساعت ۵ه», «دهه ۶۰ی‌ها». Changes the last word."""
    last = out[-1]
    if s.match(_ERA_GLUED, end) and end - s.pos == 4:
        linked(out).extend(placed(say(AFTER_YEAR[s.text[end]], "ADJ"), end, end + 1))
        return end + 1
    m = s.match(_ORDINAL_END, end)
    if m:
        out[-1] = numbers.ordinal_word(last, superlative="ین" in m.group())
        out[-1].ezafe = None
        return m.end()
    glide = "?" if last.phones[-1] in VOWELS else ""
    m = s.match(_IS, end)
    if m:
        out[-1] = replace(last, norm=last.norm + "ه", phones=last.phones + glide + "e")
        return m.end()
    m = s.match(_INDEFINITE, end)
    if m:
        plural = ("\u200cها", "hA") if m[1] else ("", "")
        out[-1] = replace(last, norm=last.norm + "ی" + plural[0], phones=last.phones + glide + "i" + plural[1], ezafe=None)
        if m[2]:
            linked(out)
        return m.end()
    return 0


_SUPERSCRIPT = re.compile("[⁰¹²³⁴-⁹]+")
SUPER_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


def _power(s: Site, end: int, out: list[Said]) -> int:
    m = s.match(_SUPERSCRIPT, end)
    if not m:
        return 0
    out += say("به توانِ", "ADP") + number(m.group().translate(SUPER_DIGITS))
    return m.end()


def superscript(s: Site) -> Expr | None:
    """«متر²» is «مترِ مربع»; a small number anywhere else is a power."""
    m = s.match(_SUPERSCRIPT)
    if not m:
        return None
    if m.group() in "²³" and re.search("متر$", s.left):
        return Expr(m.end(), say("مربع" if m.group() == "²" else "مکعب", "ADJ"), "unit")
    return Expr(m.end(), say("به توانِ", "ADP") + number(m.group().translate(SUPER_DIGITS)), "number")
