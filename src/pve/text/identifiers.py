"""Numbers that name something: codes, cards, invoices, phone numbers, plates. Said in groups.

An amount and an identifier look alike, so most rules need a word before the digits («کد ملی»,
«فاکتور», «تلفن») and give way when the digits are round or a unit follows them.
"""
from __future__ import annotations

import re
from dataclasses import replace

from . import latin, numbers
from .dates import DAY_MONTH
from .numbers import Said, groups
from .quantities import persian_grouped
from .site import (
    BEFORE_MONEY,
    BEFORE_UNIT,
    LETTER,
    NOT_IN_WORD,
    WORD_START,
    Expr,
    Site,
    digits_of,
)
from .vocabulary import LETTER_NAMES, VOCABULARY, pause, say

# -------------------------------------------------------------- identifiers, by the words before them

_WHOSE = "(?:\u200c?(?:تون|شون|مون|اش|ام|ات|ش|م|ت)| شما| من)?"
_SEP = "[ -]?"
_STARTS_SOMETHING = "(?:و|مبلغ|مانده|موجودی|جمع|حساب|ثبت|شد|ندارد|نداره|موبایل|تلفن)"
_OWNER = f"(?:\\s(?!{_STARTS_SOMETHING}{NOT_IN_WORD}){LETTER}+){{0,3}}?\\s*[:،]?\\s*$"
_NATIONAL_LEAD = re.compile(f"(?:کد|شماره|شناسه)[ \u200c]?ملی{_WHOSE}{_OWNER}")
_NATIONAL = re.compile(rf"\d{{3}}{_SEP}\d{{6}}{_SEP}\d(?!\d)|\d{{3}}{_SEP}\d{{3}}{_SEP}\d{{2}}{_SEP}\d{{2}}(?!\d)")
_SHEBA = re.compile(r"(?:IR|ir) ?(\d{2}(?:[ -]?\d{4}){5}[ -]?\d{2})(?!\d)|(\d{24})(?!\d)")
_CARD_LEAD = re.compile("کارت[^\n]{0,24}$")
_CARD = re.compile(r"\d{4}(?:[ -]?\d{4}){3}(?![ -]?\d)")
_ID_LEAD = re.compile(f"(?:شماره ?حساب|کد ?پستی|(?:شناسه|شماره) ?ملی|شماره ?(?:بیمه|گذرنامه|شناسنامه|سریال|پروانه)){LETTER}*{_OWNER}")
_POSTAL_LEAD = re.compile(rf"{WORD_START}ک ?\. ?پ\.? ?:? ?$")  # «ک.پ: ۱۲۳۴۵۶۷۸۹۰»
_ID = re.compile(r"\d{5}-\d{5}(?!\d)|\d{6,24}(?!\d)")
_CODE_LEAD = re.compile(
    f"(?:{WORD_START}(?:کد|رمز|پسورد|گذرواژه)(?!\\s?(?:ملی|پستی)){LETTER}*(?: {LETTER}+){{0,3}}"
    r"|(?:OTP|otp|[Cc]ode|[Pp]assword|PIN|pin))\s*(?:[:،]|است|شما)?\s*$")
_SECRET = re.compile("تایید|تأیید|فعال|ورود|مصرف|پویا|عبور|امنیتی|احراز|رمز|پسورد|گذرواژه|OTP|otp|ode|assword|PIN|pin")
_CODE = re.compile(r"\d{4,10}(?!\d|[.,٬٫/:]\d)")


def national_code(s: Site) -> Expr | None:
    m = s.match(_NATIONAL)
    if m and not s.match(BEFORE_MONEY, m.end()) and _NATIONAL_LEAD.search(s.left):
        return Expr(m.end(), groups(numbers.split_national(digits_of(m.group()))), "id")
    return None


def bank_number(s: Site) -> Expr | None:
    """A sheba is known by its shape, a card by its shape and usually its name. In twos."""
    m = s.match(_SHEBA)
    if m:
        spoken = groups(numbers.split_pairs(digits_of(m.group())))
        if m.group(1):
            spoken = pause([replace(latin.said("IR"), at=(m.start(), m.start() + 2))]) + spoken
        return Expr(m.end(), spoken, "id")
    m = s.match(_CARD)
    if m and (len(m.group()) > 16 or _CARD_LEAD.search(s.left) or m.group()[0] in "4569"):
        return Expr(m.end(), groups(numbers.split_pairs(digits_of(m.group()))), "id")
    return None


def named_id(s: Site) -> Expr | None:
    m = s.match(_ID)
    if m and not s.match(BEFORE_MONEY, m.end()) and (_ID_LEAD.search(s.left) or _POSTAL_LEAD.search(s.text[: s.pos][-10:])):
        return Expr(m.end(), groups(numbers.split_pairs(digits_of(m.group()))), "id")
    return None


def code(s: Site) -> Expr | None:
    """«کد تأیید شما ۴۸۲۱۳ است»: a code that will be typed is said in twos. A plain «کد ۱۲۳۴» is a number."""
    m = s.match(_CODE)
    if not m or s.match(BEFORE_UNIT, m.end()):
        return None
    lead = _CODE_LEAD.search(s.left)
    if not lead or (len(m.group()) == 4 and not _SECRET.search(lead.group())):
        return None
    return Expr(m.end(), groups(numbers.split_pairs(m.group())), "code")


_DOC = "(?:پیش\u200cفاکتور|فاکتور|سند|حواله|رسید|قبض|چک|سفارش|بارنامه|پیگیری|رهگیری|ارجاع|پرونده|دادنامه|بخشنامه|بلیط|مرسوله)"
_DOCS = f"(?:{_DOC}|فاکتورهای|فاکتور\u200cهای|سندهای|حواله\u200cهای|رسیدهای|چک\u200cهای|سفارش\u200cهای)"
_DOC_LEAD = re.compile(
    f"{WORD_START}(?:(?:شماره|کد) ?{_DOC}{_WHOSE}|{_DOCS}{_WHOSE}(?: (?:فروش|خرید|برگشتی))?(?: (?:به )?(?:شماره|کد))?)"
    "\\s*[:،]?\\s*(?:[A-Za-z]{1,3}-?)?$")
_DOC_NUMBER = re.compile(r"\d+(?:[-/]\d+)*(?!\d|[,٬]\d{3}(?!\d)|[.٫:]\d)")
_VALUE_OF = re.compile("(?:جمع|مبلغ|مجموع|ارزش|سرجمع|بهای) (?:کل )?(?:این )?$")
_STATED = re.compile(f" (?:است|هست|شد|بود|می\u200c?شه|می\u200c?شود){NOT_IN_WORD}")
_END = re.compile(r"\s*(?:[.!?؟\n]|$)")


def document(s: Site) -> Expr | None:
    """«فاکتور ۱۲۳۴۵»: short numbers whole, long ones in twos. A round one is the amount («فاکتور ۲۵۰۰۰۰۰ شد»)."""
    another = s.follows("document")
    lead = None if another else _DOC_LEAD.search(s.left)
    m = s.match(_DOC_NUMBER) if lead or another else None
    if m is None or s.match(BEFORE_UNIT, m.end()) or persian_grouped(s, s.pos):
        return None
    d = m.group()
    stated = s.match(_STATED, m.end())
    if d.isdigit():
        if len(d) >= 6 and d.endswith("000"):
            return None
        if len(d) == 5 and d[2:] in ("000", "500") and stated:
            return None
        if lead and _VALUE_OF.search(s.left[: lead.start()]) and (stated or s.match(_END, m.end())):
            return None
        if another and (abs(len(d) - s.last_digits) > 1 or s.match(DAY_MONTH)):
            return None  # «فاکتور ۱۲ و ۲۵۰۰ ...», «فاکتور ۱۲، ۱۵ مهر»: not one more of the list
    parts = re.split("[-/]", d)
    return Expr(m.end(), groups(numbers.split_document(parts)), "document")


# ------------------------------------------------------------------------------- phone numbers

_COUNTRY = r"(?:(?:\+|00)98|98(?=[ -]?9\d{2}[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}(?!\d)))"
_MOBILE_TAIL = rf"9\d{{2}}{_SEP}\d{{3}}{_SEP}\d{{2}}{_SEP}\d{{2}}(?!\d)"
_MOBILE = re.compile(rf"(?:{_COUNTRY}|0){_SEP}({_MOBILE_TAIL})")
_BARE_MOBILE = re.compile(_MOBILE_TAIL)
_LANDLINE = re.compile(rf"(?:(?:\+|00)98{_SEP}|0)([1-8]\d{_SEP}\d{{4}}{_SEP}\d{{4}})(?!\d)")
_GROUPED_PHONE = re.compile(r"\(?0\d{2,3}\)?(?:[ \-.]\d{2,8}){1,4}(?!\d|[./]\d)")
_LOCAL = re.compile(rf"\d{{4}}{_SEP}\d{{4}}(?!\d)|\d{{2}}(?:[ -]\d{{2}}){{3}}(?!\d)|\d{{5,8}}(?!\d)")
_OTHER_NUMBER = "حساب|کارت|پستی|شبا|ملی|فاکتور|سند|چک|سفارش|پیگیری|رهگیری|سریال|قرارداد|پرونده|اشتراک|عضویت|اقتصادی|ثبت"
_PHONE_SAID = re.compile(
    f"(?:موبایل|(?<!به )همراه|شماره|تماس|تلفن|زنگ|پیامک|پیام|واتس\u200c?اپ|تلگرام)(?!{LETTER}* ?(?:{_OTHER_NUMBER}))(?=(.{{0,40}})$)")
_NOT_A_PHONE = re.compile(
    f"حساب|کارت|مبلغ|مانده|جمع|موجودی|بدهی|واریز|قیمت|{WORD_START}(?:فروش|خرید|سود|اجرت|ارزش|سرمایه){NOT_IN_WORD}")
_CALLS = re.compile(" (?:زنگ|تماس|پیام|اس\u200c?ام\u200c?اس)")
_TOWARDS = re.compile(f"{WORD_START}(?:به|با) (?:شماره )?$")
_PHONE_WORD = re.compile(
    f"{WORD_START}(?:تلفن|تماس|داخلی|فکس|تلفکس|(?:شماره|خط) ثابت)(?!ی{NOT_IN_WORD})(?=(.{{0,40}})$)")
_OTHER_CLAUSE = re.compile("،\\s*[^\\s\\d]| و |گرفت|تاریخ|مبلغ|مانده|واریز|موجودی|بدهی|قیمت")
_RATE_SAID = re.compile(f"{WORD_START}(?:نرخ|دلار|سکه|طلا(?! فروشی)){NOT_IN_WORD}")
_TALK_SAID = re.compile(f"{WORD_START}(?:گفت(?:م|ن|ند|ه|یم)?|فروش|خرید){NOT_IN_WORD}")
_BARE_NUMBER = re.compile(f"{WORD_START}شماره $")
_SHORT_LINE = re.compile("(?:شماره|تلفن|سامانه|پیامک|با|به) $")
_SHORT_LINE_LEAD = re.compile("شماره (?:تلفن|تماس)|تلفن|سامانه|پیامک|شماره گیری|تماس با")


def _says_phone(left: str) -> bool:
    return any(not _NOT_A_PHONE.search(m.group(1)) for m in _PHONE_SAID.finditer(left))


def _mobile(end: int, digits: str) -> Expr:
    return Expr(end, groups(numbers.split_mobile("0" + digits[-10:])), "phone")


def phone(s: Site) -> Expr | None:
    """A mobile or landline number, known by its shape, or by its shape and a word before it."""
    m = s.match(_MOBILE)
    if m and not s.match(BEFORE_MONEY, m.end()):
        return _mobile(m.end(), digits_of(m.group(1)))
    m = s.match(_LANDLINE)
    if m and not s.match(BEFORE_MONEY, m.end()):
        return Expr(m.end(), groups(numbers.split_landline("0" + digits_of(m.group(1)))), "phone")
    m = s.match(_GROUPED_PHONE)
    if m and s.before not in tuple("./") and len(digits_of(m.group())) == 11 and not s.match(BEFORE_MONEY, m.end()):
        d = digits_of(m.group())
        parts = numbers.split_mobile(d) if d[1] == "9" else numbers.split_landline(d)
        return Expr(m.end(), groups(parts), "phone") if d[1] != "0" else None
    return _bare_mobile(s) or _local_phone(s)


def _bare_mobile(s: Site) -> Expr | None:
    """«۹۱۲۳۴۵۶۷۸۹» without its zero is ten digits like an amount: a mobile only where the clause says so."""
    m = s.match(_BARE_MOBILE)
    if not m or s.match(BEFORE_MONEY, m.end()) or m.group().endswith("000"):
        return None
    alone = s.line_start() and m.end() == len(s.text) or s.text[m.end() : m.end() + 1] == "\n" and s.line_start()
    if alone or s.follows("phone") or s.match(_CALLS, m.end()) or _says_phone(s.left):
        return _mobile(m.end(), digits_of(m.group()))
    return None


def _local_phone(s: Site) -> Expr | None:
    m = s.match(_LOCAL)
    if not m or s.before in ("/", "-") or s.match(BEFORE_UNIT, m.end()):
        return _short_line(s)
    d = digits_of(m.group())
    if m.group().isdigit() and (d.endswith("000") or (len(d) < 8 and d.endswith("00"))):
        return None  # a round run is an amount: «بعد از تماس مشتری ۲۵۰۰۰۰۰ واریز شد»
    if s.match(_CALLS, m.end()) and _TOWARDS.search(s.left):  # «به ۱۰۰۰۸۰۸۰ پیامک کنید»
        return Expr(m.end(), groups(numbers.split_pairs(d)), "phone")
    fits = len(d) == 8 and (_BARE_NUMBER.search(s.left) or s.follows("phone"))
    for word in _PHONE_WORD.finditer(s.left):
        between = word.group(1)
        rate = _RATE_SAID.search(between) or (_TALK_SAID.search(between) and len(d) < 8)
        fits = fits or not (_OTHER_CLAUSE.search(between) or rate)
    return Expr(m.end(), groups(numbers.split_pairs(d)), "phone") if fits else None


_FOUR = re.compile(r"[1-9]\d{3}(?!\d|[.,،٬٫/:\-]\d)")


def _short_line(s: Site) -> Expr | None:
    """«تماس با ۱۴۸۰»: a four-digit service number is said in twos."""
    m = s.match(_FOUR)
    if not m or s.match(BEFORE_UNIT, m.end()):
        return None
    called = _SHORT_LINE_LEAD.search(s.left) and _SHORT_LINE.search(s.left)
    if called or (not m.group().endswith("00") and s.match(_CALLS, m.end()) and _TOWARDS.search(s.left)):
        return Expr(m.end(), groups(numbers.split_pairs(m.group())), "phone")
    return None


# ------------------------------------------------------------------------------ number plates

_PLATE = re.compile(
    r"(?:ایران ?-?(?P<region1>\d\d)[ -]+)?(?P<two>\d\d) ?(?P<letter>الف|معلولین|تشریفات|[بجدسصطقلمنوهیتعپژثزشفکگ]) ?(?P<three>\d{3})(?!\d)"
    r"(?:(?: ?-? ?ایران ?-? ?| ?- ?)(?P<region2>\d\d)(?!\d))?")


def plate(s: Site) -> Expr | None:
    """«۱۲ ب ۳۴۵ ایران ۶۷»."""
    m = s.match(_PLATE)
    if not m:
        return None
    region = m["region1"] or m["region2"]
    if not region and "پلاک" not in s.left:
        return None
    mark = m["letter"]
    names = LETTER_NAMES | {"و": "vAv", "الف": "?alef"}
    out = [*groups([m["two"]]), Said(mark, names.get(mark) or VOCABULARY[mark], "NOUN"), *pause(groups([m["three"]]))]
    if region:
        out += say("ایران", "PROPN") + groups([region])
    return Expr(m.end(), out, "plate")
