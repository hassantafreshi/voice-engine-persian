"""Inflection of nouns, adjectives, participles and infinitives.

    stem [تر|ترین] [ها|ا|ان|گان|ات ...] [ی | possessive clitic | copula | written ezafe] [و/رو]

The endings change with the last sound of the stem, so they are generated once per class: C consonant,
A vowel written ا/و, E silent ه, I ی /i/, W the diphthong ow. An ending may be joined, or stand after a
ZWNJ; words a writer split with a space are put together by the tokenizer, not here.
A leading "<" in the phones of an ending drops the final e of the stem (Tehrani خونه‌م xunam); a "-" in its
letters is a place where a ZWNJ may stand («ی‌ست»).
"""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import replace

from .spelling import ZWNJ, false_plural
from .verbs import COLLOQUIAL, LITERARY, Analysis, End, _squeeze

_P = {"1S": "1Sing", "2S": "2Sing", "3S": "3Sing", "1P": "1Plur", "2P": "2Plur", "3P": "3Plur"}
C, A, E, I, W = "CAEIW"


def _clitic(p: str, role: str = "Poss") -> dict[str, str]:
    return {"Clitic": _P[p], "CliticRole": role}


_YE = {"Ye": "i"}                 # indefinite, relational or 2nd-person ی: the three sound alike
_EZ = {"Ezafe": "ye"}             # the writer wrote the ezafe: «خدای»، «خانه‌ی»
_COP = "Cop"
# class -> letters, phones, feats, weight, register, ZWNJ obligatory
_TAIL: dict[str, list[tuple[str, str, dict[str, str], float, str, bool]]] = {
    C: [
        ("ی", "i", _YE, 0.06, "", False),
        ("م", "am", _clitic("1S", "Poss|Cop"), 0.02, "", False), ("ام", "am", _clitic("1S", "Poss|Cop"), 0.01, "", True),
        ("ت", "at", _clitic("2S"), 0.006, "", False), ("ات", "at", _clitic("2S"), 0.004, "", True),
        ("ش", "aS", _clitic("3S"), 0.03, "", False), ("اش", "aS", _clitic("3S"), 0.02, "", True),
        ("ت", "et", _clitic("2S"), 0.002, COLLOQUIAL, False), ("ش", "eS", _clitic("3S"), 0.005, COLLOQUIAL, False),
        ("مان", "emAn", _clitic("1P"), 0.005, "", False), ("تان", "etAn", _clitic("2P"), 0.003, "", False),
        ("شان", "eSAn", _clitic("3P"), 0.006, "", False),
        ("مون", "emun", _clitic("1P"), 0.003, COLLOQUIAL, False), ("تون", "etun", _clitic("2P"), 0.002, COLLOQUIAL, False),
        ("شون", "eSun", _clitic("3P"), 0.003, COLLOQUIAL, False),
        ("یم", "im", _clitic("1P", _COP), 0.0004, "", False), ("ید", "id", _clitic("2P", _COP), 0.0003, "", False),
        ("ایم", "im", _clitic("1P", _COP), 0.0005, "", True), ("اید", "id", _clitic("2P", _COP), 0.0005, "", True),
        ("ین", "in", _clitic("2P", _COP), 0.0005, COLLOQUIAL, False),
        ("ند", "and", _clitic("3P", _COP), 0.002, "", False), ("اند", "and", _clitic("3P", _COP), 0.002, "", True),
        ("ن", "an", _clitic("3P", _COP), 0.0008, COLLOQUIAL, False),
        ("ه", "e", _clitic("3S", "Cop|Def"), 0.008, COLLOQUIAL, False),
        ("ست", "ast", _clitic("3S", _COP), 0.0005, "", False), ("است", "ast", _clitic("3S", _COP), 0.0005, "", False),
        ("و", "o", {"Case": "Acc"}, 0.002, COLLOQUIAL, False), ("رو", "ro", {"Case": "Acc"}, 0.0008, COLLOQUIAL, False),
        ("ای", "i", _YE, 0.0003, "", True),
        # possessive + copula / object marker: مامانمه، کتابمو، دلشو
        ("مه", "ame", _clitic("1S"), 0.0004, COLLOQUIAL, False), ("ته", "ete", _clitic("2S"), 0.0004, COLLOQUIAL, False),
        ("شه", "eSe", _clitic("3S"), 0.0006, COLLOQUIAL, False), ("مو", "amo", _clitic("1S"), 0.0006, COLLOQUIAL, False),
        ("تو", "eto", _clitic("2S"), 0.0006, COLLOQUIAL, False), ("شو", "eSo", _clitic("3S"), 0.0008, COLLOQUIAL, False),
        ("مونو", "emuno", _clitic("1P"), 0.0002, COLLOQUIAL, False), ("تونو", "etuno", _clitic("2P"), 0.0002, COLLOQUIAL, False),
        ("شونو", "eSuno", _clitic("3P"), 0.0002, COLLOQUIAL, False),
        ("مونه", "emune", _clitic("1P"), 0.0002, COLLOQUIAL, False), ("تونه", "etune", _clitic("2P"), 0.0002, COLLOQUIAL, False),
        ("شونه", "eSune", _clitic("3P"), 0.0002, COLLOQUIAL, False),
        ("یه", "iye", {"Ye": "i"} | _clitic("3S", _COP), 0.001, COLLOQUIAL, False),
        ("ی-ست", "ist", {"Ye": "i"} | _clitic("3S", _COP), 0.0005, "", False),
        ("یش", "iS", {"Ye": "i"} | _clitic("3S"), 0.0005, COLLOQUIAL, False),
    ],
    A: [
        ("ی", "", _EZ, 0.25, "", False), ("یی", "yi", _YE, 0.05, "", False), ("ئی", "yi", _YE, 0.005, "", False),
        ("ای", "?i", _YE, 0.001, "", True),
        ("یم", "yam", _clitic("1S"), 0.02, "", False), ("یت", "yat", _clitic("2S"), 0.006, "", False),
        ("یش", "yaS", _clitic("3S"), 0.03, "", False), ("یش", "yeS", _clitic("3S"), 0.004, COLLOQUIAL, False),
        ("یت", "yet", _clitic("2S"), 0.002, COLLOQUIAL, False),
        ("یمان", "yemAn", _clitic("1P"), 0.005, "", False), ("یتان", "yetAn", _clitic("2P"), 0.003, "", False),
        ("یشان", "yeSAn", _clitic("3P"), 0.006, "", False),
        ("مان", "mAn", _clitic("1P"), 0.004, "", False), ("تان", "tAn", _clitic("2P"), 0.002, "", False),
        ("شان", "SAn", _clitic("3P"), 0.004, "", False),
        ("ام", "?am", _clitic("1S", "Poss|Cop"), 0.002, "", True), ("ات", "?at", _clitic("2S"), 0.001, "", True),
        ("اش", "?aS", _clitic("3S"), 0.002, "", True),
        ("م", "m", _clitic("1S", "Poss|Cop"), 0.006, COLLOQUIAL, False), ("ت", "t", _clitic("2S"), 0.004, COLLOQUIAL, False),
        ("ش", "S", _clitic("3S"), 0.008, COLLOQUIAL, False), ("مون", "mun", _clitic("1P"), 0.003, COLLOQUIAL, False),
        ("تون", "tun", _clitic("2P"), 0.002, COLLOQUIAL, False), ("شون", "Sun", _clitic("3P"), 0.003, COLLOQUIAL, False),
        ("ست", "st", _clitic("3S", _COP), 0.01, "", False), ("س", "s", _clitic("3S", _COP), 0.002, COLLOQUIAL, False),
        ("ییم", "yim", _clitic("1P", _COP), 0.0008, "", False), ("یید", "yid", _clitic("2P", _COP), 0.0008, "", False),
        ("یند", "yand", _clitic("3P", _COP), 0.0008, "", False), ("اند", "?and", _clitic("3P", _COP), 0.001, "", True),
        ("ند", "nd", _clitic("3P", _COP), 0.0003, "", False), ("ن", "n", _clitic("3P", _COP), 0.001, COLLOQUIAL, False),
        ("رو", "ro", {"Case": "Acc"}, 0.002, COLLOQUIAL, False),
        ("مو", "mo", _clitic("1S"), 0.0005, COLLOQUIAL, False), ("تو", "to", _clitic("2S"), 0.0005, COLLOQUIAL, False),
        ("شو", "So", _clitic("3S"), 0.0008, COLLOQUIAL, False), ("مونو", "muno", _clitic("1P"), 0.0002, COLLOQUIAL, False),
        ("تونو", "tuno", _clitic("2P"), 0.0002, COLLOQUIAL, False), ("شونو", "Suno", _clitic("3P"), 0.0002, COLLOQUIAL, False),
        ("مه", "me", _clitic("1S"), 0.0004, COLLOQUIAL, False), ("ته", "te", _clitic("2S"), 0.0004, COLLOQUIAL, False),
        ("شه", "Se", _clitic("3S"), 0.0004, COLLOQUIAL, False), ("ئه", "?e", _clitic("3S", _COP), 0.0005, COLLOQUIAL, False),
        ("یه", "ye", _clitic("3S", _COP), 0.001, COLLOQUIAL, False),
        ("یی-ست", "yist", {"Ye": "i"} | _clitic("3S", _COP), 0.0005, "", False),
        ("ییه", "yiye", {"Ye": "i"} | _clitic("3S", _COP), 0.0005, COLLOQUIAL, False),
    ],
    E: [
        ("ی", "", _EZ, 0.1, "", False), ("ای", "?i", _YE, 0.05, "", True), ("ئی", "?i", _YE, 0.003, "", False),
        ("ای", "?i", _YE, 0.002, "", False),                      # «برندهای» are brands; "a winner" is written «برنده‌ای»
        ("یی", "?i", _YE, 0.003, "", False),
        ("ام", "?am", _clitic("1S", "Poss|Cop"), 0.015, "", False), ("ات", "?at", _clitic("2S"), 0.005, "", False),
        ("اش", "?aS", _clitic("3S"), 0.02, "", False), ("مان", "mAn", _clitic("1P"), 0.005, "", False),
        ("تان", "tAn", _clitic("2P"), 0.003, "", False), ("شان", "SAn", _clitic("3P"), 0.006, "", False),
        ("یم", "<yam", _clitic("1S"), 0.0001, "", False), ("یش", "<yaS", _clitic("3S"), 0.0001, "", False),
        ("م", "<am", _clitic("1S", "Poss|Cop"), 0.004, COLLOQUIAL, False), ("ت", "<at", _clitic("2S"), 0.003, COLLOQUIAL, False),
        ("ش", "<aS", _clitic("3S"), 0.004, COLLOQUIAL, False), ("مون", "<amun", _clitic("1P"), 0.003, COLLOQUIAL, False),
        ("تون", "<atun", _clitic("2P"), 0.002, COLLOQUIAL, False), ("شون", "<aSun", _clitic("3P"), 0.003, COLLOQUIAL, False),
        ("مون", "mun", _clitic("1P"), 0.001, COLLOQUIAL, False), ("تون", "tun", _clitic("2P"), 0.001, COLLOQUIAL, False),
        ("شون", "Sun", _clitic("3P"), 0.001, COLLOQUIAL, False),
        ("ایم", "?im", _clitic("1P", _COP), 0.001, "", False), ("اید", "?id", _clitic("2P", _COP), 0.001, "", False),
        ("ایم", "<im", _clitic("1P", _COP), 0.0001, COLLOQUIAL, False), ("این", "?in", _clitic("2P", _COP), 0.0002, COLLOQUIAL, False),
        ("اند", "?and", _clitic("3P", _COP), 0.003, "", False), ("ن", "<an", _clitic("3P", _COP), 0.0008, COLLOQUIAL, False),
        ("است", "?ast", _clitic("3S", _COP), 0.001, "", False), ("ست", "<ast", _clitic("3S", _COP), 0.002, "", False),
        ("س", "<as", _clitic("3S", _COP), 0.001, COLLOQUIAL, False), ("رو", "ro", {"Case": "Acc"}, 0.001, COLLOQUIAL, False),
        ("مو", "<amo", _clitic("1S"), 0.0004, COLLOQUIAL, False), ("تو", "<ato", _clitic("2S"), 0.0004, COLLOQUIAL, False),
        ("شو", "<aSo", _clitic("3S"), 0.0004, COLLOQUIAL, False),
        ("مه", "<ame", _clitic("1S"), 0.0002, COLLOQUIAL, False),
        ("ای-ست", "?ist", {"Ye": "i"} | _clitic("3S", _COP), 0.0005, "", False),
    ],
    I: [
        ("ی", "", _EZ, 0.002, "", True), ("ای", "?i", _YE, 0.02, "", False), ("ئی", "?i", _YE, 0.001, "", False),
        ("یی", "?i", _YE, 0.001, "", False),
        ("ام", "yam", _clitic("1S", "Poss|Cop"), 0.015, "", False), ("ات", "yat", _clitic("2S"), 0.005, "", False),
        ("اش", "yaS", _clitic("3S"), 0.02, "", False), ("مان", "mAn", _clitic("1P"), 0.005, "", False),
        ("تان", "tAn", _clitic("2P"), 0.003, "", False), ("شان", "SAn", _clitic("3P"), 0.006, "", False),
        ("م", "m", _clitic("1S", "Poss|Cop"), 0.006, COLLOQUIAL, False), ("ت", "t", _clitic("2S"), 0.004, COLLOQUIAL, False),
        ("ش", "S", _clitic("3S"), 0.006, COLLOQUIAL, False), ("مون", "mun", _clitic("1P"), 0.003, COLLOQUIAL, False),
        ("تون", "tun", _clitic("2P"), 0.002, COLLOQUIAL, False), ("شون", "Sun", _clitic("3P"), 0.003, COLLOQUIAL, False),
        ("م", "yam", _clitic("1S", "Poss|Cop"), 0.001, "", False), ("ش", "yaS", _clitic("3S"), 0.001, "", False),
        ("ایم", "yim", _clitic("1P", _COP), 0.001, "", False), ("اید", "yid", _clitic("2P", _COP), 0.001, "", False),
        ("یم", "yim", _clitic("1P", _COP), 0.0005, "", False), ("ید", "yid", _clitic("2P", _COP), 0.0005, "", False),
        ("اند", "yand", _clitic("3P", _COP), 0.002, "", False), ("ن", "yan", _clitic("3P", _COP), 0.0005, COLLOQUIAL, False),
        ("ه", "ye", _clitic("3S", _COP), 0.003, COLLOQUIAL, False), ("ست", "st", _clitic("3S", _COP), 0.001, "", False),
        ("و", "yo", {"Case": "Acc"}, 0.0005, COLLOQUIAL, False), ("رو", "ro", {"Case": "Acc"}, 0.001, COLLOQUIAL, False),
        ("مو", "mo", _clitic("1S"), 0.0003, COLLOQUIAL, False), ("تو", "to", _clitic("2S"), 0.0003, COLLOQUIAL, False),
        ("شو", "So", _clitic("3S"), 0.0003, COLLOQUIAL, False), ("مه", "me", _clitic("1S"), 0.0002, COLLOQUIAL, False),
        ("ای-ست", "?ist", {"Ye": "i"} | _clitic("3S", _COP), 0.0003, "", False),
    ],
}
_TAIL[W] = [t for t in _TAIL[C] if t[0] != "ی"] + [t for t in _TAIL[A] if t[0] in ("ی", "یی", "یم", "یش", "یت", "رو")]
# «جلوش», «تابلوم», «پالتومو»: in speech the glide goes, and the clitic stands on the vowel: jeloS
_TAIL[W] += [(let, "<" + ph, f, w, reg, need) for let, ph, f, w, reg, need in _TAIL[A]
             if reg == COLLOQUIAL and let in ("م", "ت", "ش", "مون", "تون", "شون", "مو", "تو", "شو", "مونو", "تونو", "شونو")]

# «علتشم این بود», «برامونم مهمه»: the possessive and the spoken هم, "too"; «براتونه»: and "is"
for _cls in (C, A, E, I):
    for _p, _let, _ph in (("1S", "مم", "mam"), ("2S", "تم", "tam"), ("3S", "شم", "Sam"),
                          ("1P", "مونم", "munam"), ("2P", "تونم", "tunam"), ("3P", "شونم", "Sunam")):
        _TAIL[_cls].append((_let, {C: "a" if _p == "1S" else "e", E: "<a"}.get(_cls, "") + _ph, _clitic(_p), 0.0003, COLLOQUIAL, False))
    if _cls != C:
        _TAIL[_cls] += [(_let, ("<a" if _cls == E else "") + _ph, _clitic(_p), 0.0002, COLLOQUIAL, False)
                        for _p, _let, _ph in (("1P", "مونه", "mune"), ("2P", "تونه", "tune"), ("3P", "شونه", "Sune"))]

_PL = {"Number": "Plur"}
_IYYAT = {"Derived": "یت"}
# class -> letters, phones, class afterwards, feats, weight, register
_MID: dict[str, list[tuple[str, str, str, dict[str, str], float, str]]] = {
    C: [("ها", "hA", A, _PL, 0.15, ""), ("ا", "A", A, _PL, 0.003, COLLOQUIAL), ("ان", "An", C, _PL, 0.01, ""),
        ("ات", "At", C, _PL, 0.006, ""), ("یات", "iyyAt", C, _PL, 0.0005, ""), ("یجات", "ijAt", C, _PL, 0.0001, ""),
        ("ین", "in", C, _PL, 0.0008, ""), ("یون", "iyun", C, _PL, 0.0003, ""), ("یت", "iyyat", C, _IYYAT, 0.01, "")],
    A: [("ها", "hA", A, _PL, 0.15, ""), ("یان", "yAn", C, _PL, 0.02, "")],
    E: [("ها", "hA", A, _PL, 0.15, ""), ("ا", "hA", A, _PL, 0.004, COLLOQUIAL), ("جات", "jAt", C, _PL, 0.002, "")],
    I: [("ها", "hA", A, _PL, 0.15, ""), ("ا", "yA", A, _PL, 0.004, COLLOQUIAL), ("ان", "yAn", C, _PL, 0.01, ""),
        ("ات", "yAt", C, _PL, 0.003, ""), ("جات", "jAt", C, _PL, 0.001, ""), ("ون", "yun", C, _PL, 0.0005, ""),
        ("ت", "yyat", C, _IYYAT, 0.05, "")],                      # «محدودیت», «رسمیت»: the quality of being so
}
_MID[W] = _MID[C][:1] + _MID[A][1:]
_DEGREE = [("ترین", "tarin", C, {"Degree": "Sup"}, 0.02, ""), ("تر", "tar", C, {"Degree": "Cmp"}, 0.02, "")]
_ORDINAL = [("م", "om", C, {"NumType": "Ord"}, 0.3, ""), ("مین", "omin", C, {"NumType": "Ord"}, 0.05, ""),
            ("می", "omi", I, {"NumType": "Ord"}, 0.02, "")]


def _build(cls: str) -> dict[str, list[End]]:
    best: dict[tuple[str, str, int], End] = {}

    def add(let: str, ph: str, feats: dict[str, str], w: float, reg: str, cuts: tuple[int, ...], need: int) -> None:
        """Two chains can sound alike: «ان» is the plural, and also ا + ن. The likelier one explains the word."""
        old = best.get((let, ph, need))
        if old is None or w > old.weight:
            best[let, ph, need] = End(ph, tuple(feats.items()), w, reg, cuts, need)

    def tails(let: str, ph: str, c: str, feats: dict[str, str], w: float, reg: str, cuts: tuple[int, ...]) -> None:
        if let:
            add(let, ph, feats, w, reg, cuts, -1)
        for tl, tp, tf, tw, treg, tneed in _TAIL[c]:
            at = len(let)
            inner = tl.find("-")
            tl = tl.replace("-", "")
            where = cuts + ((at,) if at else ()) + ((at + inner,) if inner > 0 else ())
            add(let + tl, ph + tp, feats | tf, w * tw, treg or reg, where, at if tneed else -1)

    def mids(let: str, ph: str, c: str, feats: dict[str, str], w: float, reg: str, cuts: tuple[int, ...]) -> None:
        tails(let, ph, c, feats, w, reg, cuts)
        for ml, mp, mc, mf, mw, mreg in _MID[c]:
            tails(let + ml, ph + mp, mc, feats | mf, w * mw, mreg or reg, cuts + ((len(let),) if let else ()))

    mids("", "", cls, {}, 1.0, "", ())
    for dl, dp, dc, df, dw, dreg in _DEGREE:
        mids(dl, dp, dc, df, dw, dreg, ())
    table: dict[str, list[End]] = defaultdict(list)
    for (let, _, _), end in best.items():
        table[let].append(end)
    return dict(table)


ENDINGS = {c: _build(c) for c in (C, A, E, I, W)}
_NUMBER = re.compile(rf"(?:(?:یک|دو|سه|چهار|پنج|شش|شیش|هفت|هشت|نه|ده|بیست|پنجاه|صد){ZWNJ}?)?(?:صد|هزار|میلیون|میلیارد)")   # «یک‌صدم» yeksadom
ORDINAL: dict[str, list[End]] = {}
for _l, _p, _c, _f, _w, _r in _ORDINAL:
    ORDINAL[_l] = [End(_p, tuple(_f.items()), _w, _r)]
    for _tl, _tp, _tf, _tw, _tr, _tn in _TAIL[_c]:
        _tl = _tl.replace("-", "")
        ORDINAL.setdefault(_l + _tl, []).append(
            End(_p + _tp, tuple((_f | _tf).items()), _w * _tw, _tr, (len(_l),), len(_l) if _tn else -1))
LONGEST = max(len(k) for t in ENDINGS.values() for k in t)
# What can follow a ZWNJ only as an ending («محدوده‌ای», «پانل‌های»), never as the second half of a compound.
BOUND = {let for t in ENDINGS.values() for let, ends in t.items() if let.startswith(("ها", "تر")) or any(e.need == 0 for e in ends)}


def bound_stem(word: str) -> str:
    """The stem that the spelling itself cuts off: «پانل» of «پانل‌هایش» and of «پانلهایش»; "" = no such ending."""
    a, z, b = word.rpartition(ZWNJ)
    if z and b in BOUND:
        return bound_stem(a) or a if b in ("ام", "ات", "اش", "ای", "اند") and a.endswith(("ها", "تر")) else a
    for k in range(3, len(word) - 1):
        if word[k:] in BOUND and word[k:].startswith(("های", "هام", "هاش", "ترین")) and word[k - 1] != ZWNJ:
            return word[:k]
    return ""


def sound_class(letters: str, phones: str) -> str:
    last = phones[-1:]
    if last == "i":
        return I
    if last == "e" and letters[-1:] == "ه":
        return E
    if last in tuple("aeoAu"):
        return A
    return W if last == "w" else C


Stems = Callable[[str], Iterable[Analysis]]


def analyse(word: str, stems: Stems) -> list[Analysis]:
    """Every stem + ending reading of `word`. `stems(letters)` supplies the possible stems."""
    out: list[Analysis] = []
    n = len(word)
    for k in range(max(1, n - LONGEST - 3), n):
        if word[k - 1] == ZWNJ or word[max(0, k - 2)] == ZWNJ:     # «زمین‌ه» is no stem of «زمین‌های»
            continue
        at_zwnj = word[k] == ZWNJ
        rest, cuts = _squeeze(word[k + 1 :] if at_zwnj else word[k:])
        if not rest:
            continue
        head = word[:k]
        if head.startswith(("می" + ZWNJ, "نمی" + ZWNJ)) and not head.endswith(ZWNJ):      # «می‌توان» is no noun, so no "it is a mitavAn"
            continue
        for st in stems(head):
            cls = sound_class(head, st.phones)
            for end in ENDINGS[cls].get(rest, ()):
                if cuts and not cuts <= set(end.cuts):
                    continue
                if end.need == 0 and not at_zwnj or end.need > 0 and end.need not in cuts:
                    continue
                ph = st.phones[:-1] + end.phones[1:] if end.phones[:1] == "<" else st.phones + end.phones
                if false_plural(word, ph) or st.pos != "ADJ" and ("Derived", "یت") in end.feats:      # «بازیت» is your game
                    continue
                out.append(_made(st, ph, end))
            number = _NUMBER.fullmatch(head)
            if st.pos == "NUM" or number:
                for end in ORDINAL.get(rest, ()):
                    out.append(_made(st, st.phones + end.phones, end, k=8.0 if number else 1.0))
        if rest in _DROPPED and len(head) > 1 and not cuts:       # «خونمون», «بچم»: the silent ه left out in a chat
            for st in stems(head + "ه"):
                if st.phones[-1:] == "e" and "Derived" not in st.feats:
                    tail, person, wt = _DROPPED[rest]
                    end = End(tail, tuple(_clitic(person, _COP if tail[:2] == "as" else "Poss").items()), wt, COLLOQUIAL)
                    out.append(_made(st, st.phones[:-1] + tail, end))
        if rest.startswith("گان") and len(head) > 1:              # پرنده + گان = پرندگان
            for st in stems(head + "ه"):
                if st.phones[-1:] == "e":
                    for end in _AFTER_GAN.get(rest[3:], ()):
                        if (not cuts or cuts <= {c + 3 for c in end.cuts} | {3}) and (end.need < 0 or end.need + 3 in cuts):
                            out.append(_made(st, st.phones + "gAn" + end.phones, end, _PL, 0.05))
        if rest.startswith("گی") and len(head) > 1:               # زنده + گی = زندگی
            for st in stems(head + "ه"):
                if st.phones[-1:] == "e":
                    for end in _AFTER_GI.get(rest[2:], ()):
                        if (not cuts or cuts <= {c + 2 for c in end.cuts} | {2}) and (end.need < 0 or end.need + 2 in cuts):
                            out.append(_made(st, st.phones + "gi" + end.phones, end, {"Derived": "gi"}, 0.03))
        if rest.startswith("ات") and len(head) > 1 and (k < 2 or word[k - 1] != "ی"):      # جمله + ات = جملات
            for st in stems(head + "ه"):
                if st.phones[-1:] == "e" and st.pos in ("NOUN", "") and "Derived" not in st.feats:
                    for end in _AFTER_GAN.get(rest[2:], ()):
                        if (not cuts or cuts <= {c + 2 for c in end.cuts} | {2}) and (end.need < 0 or end.need + 2 in cuts):
                            short = replace(st, phones=st.phones[:-1], feats={k: v[:-1] if k == "VariantOf" else v for k, v in st.feats.items()})
                            out.append(_made(short, short.phones + "At" + end.phones, end, _PL, 0.01))
    return out


_DROPPED = {"م": ("am", "1S", 0.0005), "ت": ("at", "2S", 0.0003), "ش": ("aS", "3S", 0.0005), "مون": ("amun", "1P", 0.03),
            "تون": ("atun", "2P", 0.02), "شون": ("aSun", "3P", 0.03),
            "ست": ("ast", "3S", 0.002), "س": ("as", "3S", 0.0005),      # «خستست», «مسخرس»
            "مو": ("amo", "1S", 0.0003), "تو": ("ato", "2S", 0.0002), "شو": ("aSo", "3S", 0.0003), "مه": ("ame", "1S", 0.0003)}
_NONE = End("", (), 1.0)
_AFTER_GAN = {"": [_NONE]} | ENDINGS[C]
_AFTER_GI = {"": [_NONE]} | ENDINGS[I]


def _made(st: Analysis, ph: str, end: End, more: dict[str, str] | None = None, k: float = 1.0) -> Analysis:
    feats = {**st.feats, **(more or {}), **dict(end.feats)}
    pos = st.pos
    if feats.get("Degree"):
        pos = "ADJ"
    elif feats.get("Derived") == "یت" or pos == "VERB" and st.feats.get("VerbForm") == "Part":
        pos = "NOUN"
    elif pos == "VERB" and not st.feats.get("VerbForm") and feats.get("Ye"):      # «زیبنده‌ای», «نوازنده‌ای», «پختگی»
        pos = "ADJ" if st.phones.endswith("ande") and "Derived" not in feats else "NOUN"
    elif pos in ("ADJ", "VERB") and feats.get("Number") and not st.feats.get("Number") and ph.endswith("An"):
        pos = "NOUN"                                              # «بزرگان», «سازندگان»: people, no quality and no action
    if pos == "ADJ" and feats.get("CliticRole") == "Poss":        # «رسمیت» is hardly "your official"
        k *= 0.2
    register = end.register or st.register
    if st.register == LITERARY:
        register = LITERARY
    if "VariantOf" in feats:                                      # namunehA is to nemunehA as namune is to nemune
        main = feats["VariantOf"]
        tail = ph[len(st.phones) - (end.phones[:1] == "<") :]
        feats["VariantOf"] = (main[:-1] if end.phones[:1] == "<" else main) + tail
    if feats.get("Number") and st.pos == "ADJ" and st.feats.get("VerbForm") != "Part":
        k *= 0.3                                                  # «پرهای» are feathers, not "the full ones"
    source = "guess" if st.source == "guess" else "morph:noun"
    return Analysis(ph, pos or "NOUN", st.lemma, feats, st.weight * end.weight * k, register, source, st.sense)
