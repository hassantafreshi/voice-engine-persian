"""Semiotic classes -> Persian words: numbers, money, dates, times, codes, units, signs, abbreviations.

`verbalize(text, tokens)` walks once over the tokens. Where an expression may start, the rules of
`_RULES` are tried in order and the first that fits replaces the tokens it covers by one token whose
`said` holds the words. Order is meaning: a national code is looked for before a phone number, a phone
number before a range, a range before a plain number.

Which class a run of digits belongs to is often only visible in the words before it («کد ملی ...»,
«تلفن ...»), so rules see the clause to the left (`Site.left`). A choice that the text does not settle
carries the flag W-AMBIG. Every word said here is from a closed list and carries its phones.
"""
from __future__ import annotations

from dataclasses import replace

from ..ir import Kind
from . import latin
from .dates import clock, day_and_month, month_and_year, numeric_date
from .identifiers import (
    bank_number,
    code,
    document,
    named_id,
    national_code,
    phone,
    plate,
)
from .lexer import Token
from .numbers import number
from .quantities import CURRENCY, SUPER_DIGITS, leading_point, quantity, superscript
from .shapes import dotted, list_item, parts, score, span_of_values
from .signs import (
    abbreviation,
    honorific,
    latin_word,
    laughter,
    lone_sign,
    operator,
    web_address,
)
from .site import Expr, Rule, Site, digits_of
from .vocabulary import MONTHS, pause

W_LATIN = "W-LATIN"

_RULES: tuple[Rule, ...] = (
    bank_number, national_code, named_id, document, phone, code, plate, numeric_date, day_and_month, list_item,
    score, dotted, span_of_values, clock, parts, quantity,
)
_SIGN_RULES: tuple[Rule, ...] = (operator, phone, honorific, quantity, superscript, lone_sign)
_SPELT_IN_GROUPS = {"phone", "document", "id"}  # numbers whose own groups are joined by «و»
_STARTS_NUMBER = set("+-~±≈<>≤≥$€£¥₺₽₹₿﷼%(¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞")
_STARTS_SIGN = set("×*÷=+&@#§№°") | set("⁰¹²³⁴⁵⁶⁷⁸⁹")


def _rules_for(token: Token, text: str) -> tuple[Rule, ...]:
    c = text[token.start]
    if token.cls in ("url", "email", "handle"):
        return ()
    if token.kind is Kind.NUMBER and c.isascii():
        return _RULES
    if c in ".٫":
        return (leading_point,)
    if c in _STARTS_NUMBER or c in _STARTS_SIGN:
        return _SIGN_RULES
    if token.kind is Kind.LATIN and token.cls == "latin":
        if token.norm in ("IR", "ir"):
            return (bank_number,)
        if token.norm in CURRENCY:
            return (quantity,)
        if token.norm in ("x", "X"):
            return (operator,)
    if token.kind is Kind.WORD:
        if token.end - token.start == 1 or token.norm == "صص":
            return (abbreviation,)
        if len(set(token.norm)) == 1:
            return (laughter,)
        if token.norm == "ایران":
            return (plate,)
        if token.norm in MONTHS:
            return (month_and_year,)
    return ()


def verbalize(text: str, tokens: list[Token]) -> list[Token]:
    """The tokens with every expression, sign, abbreviation and Latin word turned into spoken words."""
    out: list[Token] = []
    last_cls, last_end, last_digits, covered = "", -1, 0, 0
    for t in tokens:
        if t.end <= covered:
            continue
        if t.start < covered:
            t = replace(t, start=covered, norm=text[covered : t.end])
        site = Site(text, t.start, last_cls, last_end, last_digits)
        expr = _apply(site, t)
        if expr is None:
            out.append(_plain(t, text))
            continue
        if site.follows(*_SPELT_IN_GROUPS):
            _pause_before(out, site.last_end)
        end = max(expr.end, t.end) if t.kind is Kind.LATIN else expr.end
        out.append(Token(Kind.NUMBER, t.start, end, cls=expr.cls, said=expr.said, flags=expr.flags))
        last_cls, last_end, covered = expr.cls, end, end
        last_digits = len(digits_of(text[t.start : end]))
    return out


def _pause_before(tokens: list[Token], end: int) -> None:
    """A pause after the number that ends at `end`: «...، شصت و هفت | و صفر نهصد ...» are two numbers."""
    last = next((t for t in reversed(tokens) if t.end == end and t.said), None)
    if last is not None and last.said:
        pause(last.said)


def _apply(site: Site, t: Token) -> Expr | None:
    for rule in _rules_for(t, site.text):
        expr = rule(site)
        if expr is not None:
            return expr
    return latin_word(site, t) if t.cls == "latin" else None


def _plain(t: Token, text: str) -> Token:
    """A token no rule took: Latin gets its reading, everything else stays as it is."""
    if t.cls in ("url", "email", "handle"):
        t.said = web_address(t, text)
    elif t.kind is Kind.LATIN:
        t.said = [latin.said(t.norm)]
        t.flags = [W_LATIN] if latin.read(t.norm)[1] else []
    elif t.kind is Kind.NUMBER:  # a superscript or a digit no rule wanted
        t.said = number(digits_of(t.norm.translate(SUPER_DIGITS)) or "0")
    return t
