"""Signs, abbreviations, single letters and web addresses, as they are said aloud."""
from __future__ import annotations

import re

from ..ir import Ezafe
from . import latin
from .lexer import Token
from .normalize import LETTERS
from .numbers import Said, number
from .site import AMBIG, LETTER, NOT_IN_WORD, Expr, Site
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
        ("ه ?\\. ?ش", _DOT_END, "هجریِ شمسی"), ("ه ?\\. ?ق", _DOT_END, "هجریِ قمری"),
        ("ق ?\\. ?م", _DOT_END, "قبل از میلاد"), ("ب ?\\. ?م", _DOT_END, "بعد از میلاد"),
        ("ج ?\\. ?ا(?: ?\\. ?ا)?", _DOT_END, "جمهوریِ اسلامیِ ایران"), ("ر ?\\. ?ک", _DOT_END, "رجوع کنید"),
        ("ق ?\\. ?غ", _DOT_END, "قاشقِ غذاخوری"), ("ق ?\\. ?چ", _DOT_END, "قاشقِ چای‌خوری"),
    )
)
_HONORIFICS = {
    "ص": "صلی الله علیه و آله و سلم", "ع": "علیه‌السلام", "س": "سلام‌الله علیها", "ره": "رحمت‌الله علیه", "رض": "رضی‌الله عنه",
    "عج": "عجل‌الله تعالی فرجه",
}
_HONORIFIC = re.compile(r"\(((?:رض|ره|عج|ص|ع|س))\)")
_PAGE = {"ص": "صفحه", "ج": "جلد"}
_LETTER_AND_NUMBER = re.compile(r"[صج]\.? ?(?=\d)")
_ADDRESS = {"پ": "پلاک", "ک": "کوچه", "ط": "طبقه"}
_ADDRESS_PART = re.compile(r"[پکط]\. ?(?=\d)")
_STREET = re.compile(rf"خ\. ?(?={LETTER}{{2}}[^\n]*(?:کوچه|پلاک|[کپ]\. ?\d))")  # «خ. احمدی» is a person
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
    if letter in LETTER_NAMES:
        return Expr(m.end(), [Said(letter, LETTER_NAMES[letter], "NOUN", None)], "letter")
    return None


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
