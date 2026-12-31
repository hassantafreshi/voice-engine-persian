"""Clean text -> tokens -> sentences.

The lexer knows scripts and shapes, not meanings: digits stay raw digits here, and `verbalize` turns
the ones that belong together into one spoken token before the sentences are cut. A dot that such a
token has taken in («۳.۵», «ه.ش», «۱. طلا») can therefore never end a sentence.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..ir import Kind
from . import latin
from .agents import one_word
from .normalize import LETTERS, ZWNJ
from .numbers import CARDINAL_WORDS, Said
from .verbs import is_verb_form


@dataclass(slots=True)
class Token:
    kind: Kind
    start: int                                 # in the clean text
    end: int
    norm: str = ""
    cls: str = ""                              # "url" "email" "handle" "emoji" "newline" "foreign" ...
    said: list[Said] | None = None             # set by the verbaliser
    flags: list[str] = field(default_factory=list)


_TLD = "com|org|net|info|edu|gov|ir|io|dev|app|ai|co|me|tv|uk|de|fr|eu|us|ca|biz|shop|site|online|xyz|ایران"
_URL_CHAR = r"[!#$%&*+,\-./0-9:;=?@A-Z_a-z~]"
_HOST = r"[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?"
_PATTERN = re.compile(
    rf"""
    (?P<url>(?:https?|ftp)://{_URL_CHAR}+ | www\.{_URL_CHAR}+
        | (?<![A-Za-z0-9@.])(?:{_HOST}\.)+(?:{_TLD})(?![A-Za-z0-9\-]|\.[A-Za-z0-9])(?:/{_URL_CHAR}*)?)
  | (?P<handle>(?<![A-Za-z0-9])@[A-Za-z0-9_](?:[A-Za-z0-9_.]*[A-Za-z0-9_])?)
  | (?P<newline>\n)
  | (?P<initials>[A-Za-z](?:\.[A-Za-z])+(?![A-Za-z0-9]))
  | (?P<latin>[A-Za-z0-9]*[A-Za-z][A-Za-z0-9]*(?:['&\-][A-Za-z]+)*[+\#]{{0,2}})
  | (?P<number>[0-9]+)
  | (?P<word>[{LETTERS}]+(?:{ZWNJ}[{LETTERS}]+)*)
  | (?P<power>[⁰¹²³⁴-⁹]+)
  | (?P<ellipsis>…|\.\.+)
  | (?P<terminal>[!?؟]+|\.)
  | (?P<punct>[،,؛;:«»"()\[\]{{}}/|•])
  | (?P<dash>-+)
  | (?P<emoji>[\u2600-\u27bf\u2b00-\u2bff\U0001f000-\U0001faff]+)
  | (?P<foreign>(?:(?![A-Za-z0-9{LETTERS}¼-¾⅐-⅞⁰¹²³⁴-⁹])[^\W_])+)
  | (?P<symbol>\S)
    """,
    re.VERBOSE,
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+")
_RUNS = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|.")
_KINDS = {
    "word": Kind.WORD, "number": Kind.NUMBER, "power": Kind.NUMBER, "url": Kind.LATIN, "handle": Kind.LATIN,
    "ellipsis": Kind.PUNCT, "terminal": Kind.PUNCT, "punct": Kind.PUNCT, "dash": Kind.PUNCT, "newline": Kind.PUNCT,
}
_PUNCT_NORM = {",": "،", ";": "؛", "?": "؟", "...": "…"}


def tokenize(text: str) -> list[Token]:
    emails = {m.start(): m.end() for m in _EMAIL.finditer(text)} if "@" in text else {}
    out: list[Token] = []
    at = 0
    while at < len(text):
        if at in emails:
            out.append(Token(Kind.LATIN, at, emails[at], cls="email"))
            at = emails[at]
            continue
        m = _PATTERN.match(text, at)
        if m is None:  # a space
            at += 1
            continue
        out += _tokens_of(m)
        at = out[-1].end
    return out


# «۸ونیم», «۲۰۰هزارتومن»: two words typed as one, seen beside digits.
_GLUED = re.compile("(و(?=نیم|ربع)|هزار|میلیون|میلیارد)(نیم|ربع|تومان|تومن|ریال|دلار)")


def _tokens_of(m: re.Match[str]) -> list[Token]:
    cls, s, start = m.lastgroup or "symbol", m.group(), m.start()
    if cls == "latin":
        return _latin_tokens(s, start)
    if cls == "initials":  # U.S.A
        return [Token(Kind.LATIN, start, m.end(), s.replace(".", ""), "latin")]
    if cls == "url":
        s = s.rstrip(".,;:!?-")
    if cls == "terminal":
        return [Token(Kind.PUNCT, start, m.end(), "؟" if set(s) & set("?؟") else s[0], cls)]
    if cls == "foreign":  # a script with a reading (Greek, Cyrillic) or a silent run
        kind = Kind.LATIN if latin.read(s)[0] else Kind.SYMBOL
        return [Token(kind, start, m.end(), s, cls)]
    if cls == "ellipsis":
        s = "…"
        return [Token(Kind.PUNCT, start, m.end(), s, cls)]
    glued = _GLUED.fullmatch(s) if cls == "word" else None
    if glued:
        cut = start + glued.end(1)
        return [Token(Kind.WORD, start, cut, glued[1], cls), Token(Kind.WORD, cut, m.end(), glued[2], cls)]
    kind = _KINDS.get(cls, Kind.SYMBOL)
    return [Token(kind, start, start + len(s), _PUNCT_NORM.get(s, s[0] if cls == "dash" else s), cls)]


def _latin_tokens(s: str, start: int) -> list[Token]:
    """«iPhone15» is a word and a number; «MP3», «C++», «Wi-Fi» are in the word list as they are."""
    if s.lower() in latin.WORDS:
        return [Token(Kind.LATIN, start, start + len(s), s, "latin")]
    out = []
    for r in _RUNS.finditer(s):
        t = r.group()
        if t[0].isalpha():
            kind, cls = Kind.LATIN, "latin"
        elif t.isdigit():
            kind, cls = Kind.NUMBER, "number"
        else:
            kind, cls = (Kind.PUNCT, "dash") if t == "-" else (Kind.SYMBOL, "symbol")
        out.append(Token(kind, start + r.start(), start + r.end(), t, cls))
    return out


# ------------------------------------------------------------------------- affixes typed apart

_PLURAL = re.compile("ها(?:ی|یی|یم|یت|یش|یمان|یتان|یشان|مون|تون|شون|م|ت|ش)?")
_COMPARATIVE = {"تر", "ترین", "تری", "ترین‌ها", "ترها"}
_AFTER_HE = {"ام", "ای", "ایم", "اید", "اند", "اش", "ات", "اشان", "اتان", "امان"}
_NO_VERB = set("و که را رو به از در با تا یا هم است بود شد این آن اون ناب سرخ کهنه کهن تلخ گلگون".split())
# «می» is wine after these whatever follows it («از می خوردن»); after the others it is wine or the month of May
# unless a verb follows («سی می تولد اوست», «سی می رسیم»)
_WINE_AFTER = set("از با به بی بدون".split())
_NOUN_AFTER = CARDINAL_WORDS | set("جام پیاله ساغر قدح خم اوایل اواخر اواسط اول یکم دوم سوم چهارم پنجم ششم هفتم هشتم نهم دهم "
                                  "یازدهم دوازدهم سیزدهم چهاردهم پانزدهم شانزدهم هفدهم هجدهم نوزدهم بیستم سی‌ام".split())
_NO_STEM = set("و که را رو به از در با تا یا هم خیلی این اون هر یک برای".split())


# loan compounds that are one word also with a space inside; no ezafe can stand there: «رمز ارز», «بلاک چین»
_ONE_WORD = {"ارز": {"رمز"}, "چین": {"بلاک"}, "کوین": {"بیت", "آلت", "استیبل", "میم"}, "استیک": {"کندل"}}
_NOUN_ENDING = re.compile("(ارز|چین|کوین|استیک)(?:\u200c?(?:ها|های|هایی|ی))?")


def takes_mi(next_word: str, before: str = "") -> bool:
    """Can this word follow «می» as its verb («می روم»)? A word that no table of verbs has is taken for one («می چسبونیم»),
    unless the word before «می» speaks for wine, for the month of May or for Theresa May: «از می مست», «سی می تولد اوست»."""
    if next_word == "ده":                    # «چی می ده», but «سی می ده نفر آمدند»
        return not before[:1].isdigit() and before not in _WINE_AFTER | _NOUN_AFTER
    if len(next_word) < 2 or next_word in _NO_VERB or next_word in CARDINAL_WORDS or before in _WINE_AFTER:
        return False
    return before not in _NOUN_AFTER or is_verb_form(next_word)


def join_affixes(text: str, tokens: list[Token]) -> list[Token]:
    """«می روم», «کتاب ها», «بزرگ ترین», «رفته ام», «موتور سوار» are one word each, typed without the half-space."""
    out: list[Token] = []
    for t, after in zip(tokens, [*tokens, None][1:], strict=True):
        last = out[-1] if out else None
        if (
            last is not None and t.kind is Kind.WORD and last.kind is Kind.WORD
            and text[last.end : t.start] == " "
            and (_belong_together(last.norm, t.norm, out[-2].norm if len(out) > 1 and out[-2].kind in (Kind.WORD, Kind.NUMBER) else "")
                 or one_word(last.norm, t.norm, after.norm if after is not None and after.kind is Kind.WORD else ""))
        ):
            out[-1] = Token(Kind.WORD, last.start, t.end, f"{last.norm}{ZWNJ}{t.norm}", "joined")
        else:
            out.append(t)
    return out


def _belong_together(left: str, right: str, before: str) -> bool:
    if (m := _NOUN_ENDING.fullmatch(right)) and left in _ONE_WORD[m[1]]:
        return True
    if left in ("می", "نمی"):
        return takes_mi(right, before if left == "می" else "")
    if len(left) < 2 or left in _NO_STEM:
        return left in ("این", "آن", "اون") and bool(_PLURAL.fullmatch(right))
    if _PLURAL.fullmatch(right) or right in _COMPARATIVE:
        return True
    if left == "سی":
        return right in ("ام", "امین")  # 30th
    return left.endswith("ه") and len(left) > 2 and right in _AFTER_HE and left not in CARDINAL_WORDS


# ---------------------------------------------------------------------------------- sentences

OPENING, CLOSING = set("«([{"), set("»)]}")
_LATIN_ABBREVIATIONS = {"dr", "mr", "mrs", "ms", "prof", "st", "no", "vs", "eg", "ie", "inc", "ltd", "co", "jr", "vol", "fig"}


def sentences(text: str, tokens: list[Token]) -> list[tuple[list[Token], str]]:
    """Groups of tokens with the mark that ends each: "." "?" "!" or "" when the text just stops."""
    out: list[tuple[list[Token], str]] = []
    current: list[Token] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        i += 1
        if t.cls != "newline":
            current.append(t)
        if not _ends_sentence(text, tokens, i - 1):
            if t.cls == "terminal":
                t.cls = "abbreviation"  # the dot of «Dr.» or «م. امید» is part of the word before it
            continue
        while i < len(tokens) and t.cls != "newline" and _trails(text, tokens, i):
            current.append(tokens[i])
            i += 1
        _close(out, current, t.norm if t.cls == "terminal" else "")
        current = []
    _close(out, current, "")
    return out


def _close(out: list[tuple[list[Token], str]], tokens: list[Token], mark: str) -> None:
    """Punctuation with no word in it belongs to the sentence before it."""
    if any(speaks(t) for t in tokens):
        out.append((tokens, "?" if mark == "؟" else mark))


def speaks(t: Token) -> bool:
    return t.said is not None or t.kind in (Kind.WORD, Kind.LATIN, Kind.NUMBER) or t.cls == "foreign"


def _trails(text: str, tokens: list[Token], i: int) -> bool:
    """A closing quote or a second mark right after the end of a sentence is still part of it."""
    t = tokens[i]
    glued = tokens[i - 1].end == t.start
    return t.norm in CLOSING or (glued and (t.cls == "terminal" or t.norm == '"')) or (t.cls == "terminal" and t.norm != ".")


def _ends_sentence(text: str, tokens: list[Token], i: int) -> bool:
    t = tokens[i]
    following = tokens[i + 1] if i + 1 < len(tokens) else None
    if t.cls == "newline":
        return True
    if t.cls == "ellipsis":
        return following is None or following.cls == "newline"
    if t.cls != "terminal" or t.said is not None:
        return False
    if t.norm != "." or following is None or following.cls == "newline":
        return True
    before = tokens[i - 1] if i else None
    if before is None or before.end != t.start:
        return True
    if before.kind is Kind.LATIN and before.cls == "latin":
        return not (before.norm.lower() in _LATIN_ABBREVIATIONS or len(before.norm) == 1 or following.start == t.end)
    # «م. امید»: one letter and a dot is an initial, not the end of a sentence.
    return not (before.cls == "letter" and following.kind is Kind.WORD)
