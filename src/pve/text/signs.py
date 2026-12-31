"""Signs, abbreviations, single letters and web addresses, as they are said aloud."""
from __future__ import annotations

import re

from ..ir import Ezafe
from . import latin
from .lexer import Token
from .normalize import LETTERS
from .numbers import Said, number
from .site import AMBIG, LETTER, NOT_IN_WORD, WORD_START, Expr, Site
from .verbs import is_verb_form
from .vocabulary import AFTER_YEAR, LETTER_NAMES, linked, placed, say

_BETWEEN = {"×": "در", "*": "در", "x": "در", "X": "در", "÷": "تقسیم بر", "=": "مساوی", "+": "به‌علاوه"}


def operator(s: Site) -> Expr | None:
    """«۳×۴», «۵+۱», «۳*۴=۱۲»: a sign with a number on both sides."""
    c = s.text[s.pos]
    if c not in _BETWEEN or not s.last_cls:
        return None
    m = re.compile(r" ?\d").match(s.text, s.pos + 1)
    if m and s.text[s.last_end : s.pos] in ("", " "):
        last = Ezafe.YE if c == "+" else Ezafe.NONE
        return Expr(s.pos + 1, say(_BETWEEN[c], "ADP", last), "operator")
    return None


_SPOKEN_SIGNS = {"&": "و", "%": "درصد", "=": "مساوی", "@": "ات", "§": "بخش", "№": "شماره", "°": "درجه", "$": "دلار", "€": "یورو", "£": "پوند"}


def lone_sign(s: Site) -> Expr | None:
    """Signs that are words on their own: «#خبر», «&», «=», «A+» after «گروه خون»."""
    c, following = s.text[s.pos], s.text[s.pos + 1 : s.pos + 2]
    if c == "#" and (following.isalpha()) and not s.before.isalnum():
        return Expr(s.pos + 1, say("هشتگ"), "sign")
    if c in "+-" and "خون" in s.left and re.search("(?:A|B|AB|O) ?$", s.left):
        return Expr(s.pos + 1, say("مثبت" if c == "+" else "منفی", "ADJ"), "sign")
    if c == "+" and s.last_end == s.pos and not following.isalnum():  # «18+»
        return Expr(s.pos + 1, say("به‌علاوه", "ADP"), "sign")
    if c == "+" and s.before not in ("", "\n") and following not in ("", "\n"):  # «چای + کیک»
        return Expr(s.pos + 1, say("به‌علاوه", "ADP", Ezafe.YE), "sign")
    if c in _SPOKEN_SIGNS:
        return Expr(s.pos + 1, say(_SPOKEN_SIGNS[c], "CCONJ" if c == "&" else "NOUN"), "sign")
    return None


# ------------------------------------------------------------------------------- abbreviations

_DOT_END = r"(?:\.(?= ?[^\s.!?؟]))?"
_ABBREVIATIONS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(f"{pattern}{NOT_IN_WORD}{tail}"), words)
    for pattern, tail, words in (
        ("ه ?\\. ?ش", _DOT_END, "هجریِ شمسی"), ("ه ?\\. ?ق", _DOT_END, "هجریِ قمری"), ("ه ?\\. ?خ", _DOT_END, "هجریِ خورشیدی"),
        ("ق ?\\. ?م", _DOT_END, "قبل از میلاد"), ("ب ?\\. ?م", _DOT_END, "بعد از میلاد"),
        ("ج ?\\. ?ا(?: ?\\. ?ا)?", _DOT_END, "جمهوریِ اسلامیِ ایران"), ("ر ?\\. ?ک", _DOT_END, "رجوع کنید"),
        ("ق ?\\. ?غ", _DOT_END, "قاشقِ غذاخوری"), ("ق ?\\. ?چ", _DOT_END, "قاشقِ چای‌خوری"),
        ("صص", r"\.?(?= ?\d)", "صفحاتِ"),
        ("ص ?\\. ?پ", r"\.?(?= ?:? ?\d)", "صندوقِ پستی"), ("ک ?\\. ?پ", r"\.?(?= ?:? ?\d{5})", "کدِ پستی"),
    )
)
_HONORIFICS = {
    "ص": "صلی الله علیه و آله و سلم", "ع": "علیه‌السلام", "س": "سلام‌الله علیها", "ره": "رحمت‌الله علیه", "رض": "رضی‌الله عنه",
    "عج": "عجل‌الله تعالی فرجه",
}
_HONORIFIC = re.compile(r"\(((?:رض|ره|عج|ص|ع|س))\)")
_PAGE = {"ص": "صفحه", "ج": "جلد"}
_LETTER_AND_NUMBER = re.compile(r"[صج]\.? ?(?=\d)")
_ADDRESS = {"پ": "پلاک", "ک": "کوچه", "ط": "طبقه", "خ": "خیابان", "م": "میدان", "و": "واحد"}
_LINE = 120                                                       # as far as an address reaches
_ADDRESS_PART = re.compile(r"[پکط]\. ?(?=\d)")
_STREET = re.compile(rf"خ\. ?(?={LETTER}{{2}}[^\n]*(?:کوچه|پلاک|[کپ]\. ?\d))")  # «خ. احمدی» is a person
# The same letters without a dot count in an address only: the line names a street, a square, a floor ... besides them.
_ORDINAL = "(?:اول|یکم|دوم|سوم|چهارم|پنجم|ششم|هفتم|هشتم|نهم|دهم|یازدهم|دوازدهم|همکف|آخر)"
_ADDRESS_SHAPE = {
    "پ": re.compile(r"پ(?:\. ?| ?)(?=\d{1,4}(?!\d))"),
    "ط": re.compile(rf"ط(?:\. ?| ?)(?=\d{{1,2}}(?!\d)|{_ORDINAL}{NOT_IN_WORD})"),
    "ک": re.compile(rf"ک(?:\. ?| )(?=\d{{1,3}}(?!\d)|{LETTER}{{2}})"),
    "خ": re.compile(rf"خ(?:\. ?| )(?=\d{{1,3}}(?!\d)|{LETTER}{{2}})"),
    "م": re.compile(rf"م(?:\. ?| )(?={LETTER}{{2}})"),
    "و": re.compile(r"و(?:\. ?| ?)(?=\d{1,4} ?(?:[،,.\n)]|$))"),
}
_PLACE = "خیابان|کوچه|پلاک|میدان|بلوار|بزرگراه|اتوبان|چهارراه|سه‌راه|نبش|بن‌بست|شهرک|طبقه|فلکه|نشانی|آدرس|تقاطع|نرسیده به"
_CUE = re.compile(
    f"{WORD_START}(?:{_PLACE}){NOT_IN_WORD}|{WORD_START}پ(?:\\. ?| ?)\\d{{1,4}}(?!\\d)|{WORD_START}ط(?:\\. ?| ?)\\d{{1,2}}(?!\\d)"
    f"|{WORD_START}خ(?:\\. ?| )(?={LETTER}{{2}})")
_PART_BEFORE = re.compile(f"{WORD_START}(?:پ|پلاک|ط|طبقه)(?:\\. ?| ?)(?:\\d{{1,4}}|{_ORDINAL})(?: ?[،,] ?| (?=و\\.))$")
# «گزینه ک», «آقای خ», «کلاس ک ۳»: here the letter is a name
_LETTER_NAMED = re.compile(f"{WORD_START}(?:حرف|حروف|گزینه|گزینهٔ|بند|کلاس|گروه|ردیف|سری|آقای|خانم|دکتر|مهندس|استاد|سید|طرح|مدل|تیپ|ویتامین|بلوک|سالن|و|با|از|تا) $")
_SHORT_CUE = re.compile(f"{WORD_START}(?:پلاک ?|پ\\.? ?)\\d|{WORD_START}(?:خ|م)(?:\\. ?| ){LETTER}{{2}}")
# Streets and squares that are not surnames: enough without any other word of an address
_KNOWN_PLACE = re.compile(
    f"(?:ولی\u200c?عصر|انقلاب|آزادی|جمهوری|ملاصدرا|میرداماد|پاسداران|کارگر|ونک|تجریش|راه\u200c?آهن|امام|شهید|شهدا"
    f"|1[567] (?:آذر|خرداد|شهریور)|22 بهمن){NOT_IN_WORD}")
_NAME_AFTER = re.compile(f"({LETTER}+)")
_NOT_A_NAME = set("از به در با تا که را رو هم من تو او ما شما اون اونا آن این هر یه یک همه می نمی اگه اگر الان دیگه خیلی چرا چی نه و یا".split())
_PLACE_STARTS = re.compile(r"(?:^|[،,:;؛\-(/\n] ?|(?:نبش|به|تقاطع|بین) )$")
_MAGNITUDE_LEAD = re.compile("(?:هزار|میلیون|میلیارد) $")
_SHORT_WORD = re.compile(f"[{LETTERS}]{NOT_IN_WORD}")


def abbreviation(s: Site) -> Expr | None:
    """«ه.ش», «ق.م», «(ع)», «ص ۱۲», «۲۰۲۴ م», and a letter on its own by its name («بند ج»)."""
    for pattern, words in _ABBREVIATIONS:
        m = s.match(pattern)
        if m and not s.before.isalnum():
            return Expr(m.end(), say(words, "ADJ"), "abbreviation")
    m = s.match(_SHORT_WORD)
    if not m or s.before == "\u200c":
        return None
    letter = m.group()
    if letter in AFTER_YEAR and s.last_cls == "number" and s.last_end == s.pos - 1 and re.search(r"(?<!\d)\d{3,4} $", s.text[: s.pos][-6:]):
        return Expr(m.end(), say(AFTER_YEAR[letter], "ADJ"), "abbreviation")
    if letter == "ت" and _MAGNITUDE_LEAD.search(s.left):
        return Expr(m.end(), say("تومان"), "money")  # «۲۵۰ هزار ت»
    page = s.match(_LETTER_AND_NUMBER)
    if page and letter in _PAGE:
        return Expr(m.end() if s.text[m.end() : m.end() + 1] != "." else m.end() + 1, linked(say(_PAGE[letter])), "abbreviation", [AMBIG])
    if s.match(_ADDRESS_PART) or s.match(_STREET):  # «خ. انقلاب، پ. ۱۲»
        return Expr(m.end() + 1, linked(say(_ADDRESS.get(letter, "خیابان"))), "abbreviation", [AMBIG])
    part = _address_part(s, letter)
    if part:
        return Expr(part, linked(say(_ADDRESS[letter])), "abbreviation", [AMBIG])
    if letter in LETTER_NAMES:
        return Expr(m.end(), [Said(letter, LETTER_NAMES[letter], "NOUN", None)], "letter")
    return None


def _address_part(s: Site, letter: str) -> int:
    """The end of «خ», «ک», «پ», «ط», «م», «و» as street, lane, number, floor, square and flat, or 0.

    Another word or abbreviation of an address has to stand in the same line: «خ ولیعصر، پ ۱۲», but «پ ۱۲» alone and
    «خ احمدی آمد» stay letters. «و» needs the house number or the floor right before it: «پ ۱۲، و ۴»."""
    shape = _ADDRESS_SHAPE.get(letter)
    m = s.match(shape) if shape else None
    if not m:
        return 0
    a, b = s.text.rfind("\n", 0, s.pos) + 1, s.text.find("\n", s.pos)
    left, right = s.text[max(a, s.pos - _LINE) : s.pos], s.text[m.end() : (b if b >= 0 else len(s.text))][:_LINE]
    if letter == "و":
        return m.end() if _PART_BEFORE.search(left) else 0
    if _LETTER_NAMED.search(left) and not (letter == "خ" and re.search("(?:بین|تقاطع) [^،]*و $", left)):
        return 0
    name = _NAME_AFTER.match(s.text, m.end())
    if s.before == "." or name and (name[1] in _NOT_A_NAME or is_verb_form(name[1])):  # «خیابونی ک رفتیم» is «که»
        return 0
    known = letter in "خم" and _KNOWN_PLACE.match(s.text, m.end())
    short = _SHORT_CUE.search(left) or _SHORT_CUE.search(right)
    if (letter == "م" or letter == "ک" and name and not short) and not _PLACE_STARTS.search(left):
        return 0
    if letter == "م":  # «سلام، م احمدی هستم از میدان ونک» is a person
        return m.end() if known or short else 0
    return m.end() if known or short or _CUE.search(left) or _CUE.search(right) else 0


_LAUGHTER = {"ه": "hahaha", "خ": "xexexe"}


def laughter(s: Site) -> Expr | None:
    """«ههههه», «خخخخ»: three beats however long it is typed."""
    m = re.compile(f"([هخ])\\1{{2,}}{NOT_IN_WORD}").match(s.text, s.pos)
    return Expr(m.end(), [Said(m[1] * 3, _LAUGHTER[m[1]], "INTJ")], "laughter") if m else None


def honorific(s: Site) -> Expr | None:
    m = s.match(_HONORIFIC)
    if m:
        return Expr(m.end(), say(_HONORIFICS[m[1]], "X"), "abbreviation")
    return None


# ------------------------------------------------------------------------------------- Latin

_WEB_SIGNS = {".": "دات", "/": "اسلش", "@": "ات", "-": "خط تیره"}
_WEB_PIECE = re.compile(r"[A-Za-z]+|[0-9]+|[.@/\-]")
_URL = re.compile(r"(?:[A-Za-z]+://)?(?:www\.)?([^/?#]*)([^?#]*)")
_MAX_PATH = 24


def web_address(token: Token, text: str) -> list[Said]:
    """The host as it is told to someone («زرلیو دات آی آر»); a short path is said, a long one is not."""
    raw = text[token.start : token.end]
    m = _URL.match(raw) if token.cls == "url" else None
    spoken, offset = raw, token.start
    if m:
        path = m[2].rstrip("/")
        spoken, offset = m[1] + (path if len(path) <= _MAX_PATH and path.count("/") <= 2 else ""), token.start + m.start(1)
    out: list[Said] = []
    for piece in _WEB_PIECE.finditer(spoken):
        p = piece.group()
        if p in _WEB_SIGNS:
            words = say(_WEB_SIGNS[p])
        elif p.isdigit():
            words = number(p)
        else:
            words = [latin.said(p)]
        out += placed(words, offset + piece.start(), offset + piece.end())
    if not out:
        return [latin.said("www")]
    # What is not said still belongs to the address: the first and the last word reach to its ends.
    out[0].at = (token.start, (out[0].at or (0, 0))[1])
    out[-1].at = ((out[-1].at or (0, 0))[0], token.end)
    return out


_VERSION_LETTER = re.compile(r"v\.? ?(?=\d)|[Vv]er\.? ?(?=\d)|V(?=\d+\.)")


def latin_word(s: Site, token: Token) -> Expr | None:
    m = s.match(_VERSION_LETTER)
    if m and m.end() >= token.end:
        return Expr(m.end(), linked(say("نسخه")), "version")
    return None
