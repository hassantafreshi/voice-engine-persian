"""The phoneme alphabet of the engine: one character per phoneme, no exceptions.

Every lexicon, rule, model and backend speaks this alphabet; other notations are converted at the
border (the lexicon builders on the way in, `codegen/` on the way out). Vowels are a /æ/, A /ɒː/,
e, i, o, u. The diphthongs are two phones: "ey" and "ow"; "w" occurs only after "o".
"""
from __future__ import annotations

SHORT_VOWELS = "aeo"
LONG_VOWELS = "Aiu"
VOWELS = SHORT_VOWELS + LONG_VOWELS
CONSONANTS = "pbtdkgq?fvszSZxhCjmnlryw"
PHONES = frozenset(VOWELS + CONSONANTS)

IPA = {
    "a": "æ", "A": "ɒː", "e": "e", "i": "iː", "o": "o", "u": "uː",
    "q": "ɢ", "?": "ʔ", "S": "ʃ", "Z": "ʒ", "C": "tʃ", "j": "dʒ", "r": "ɾ", "y": "j", "g": "ɡ",
}


def is_valid(phones: str) -> bool:
    return bool(phones) and all(c in PHONES for c in phones)


def to_ipa(phones: str) -> str:
    return "".join(IPA.get(c, c) for c in phones)


def canonical(phones: str) -> str:
    """The form used to COMPARE two readings, never to speak one.

    Free variation is folded: the initial glottal stop, a doubled consonant, ey/ei, ow/ou, iyV/iV.
    Two readings with the same canonical form are the same word to a listener.
    """
    p = phones.replace("ei", "ey").replace("ou", "ow")
    if p[:1] == "?" and p[1:2] in VOWELS:
        p = p[1:]
    out: list[str] = []
    for i, c in enumerate(p):
        if out and out[-1] == c and c not in VOWELS:
            continue
        if c == "y" and out and out[-1] == "i" and p[i + 1 : i + 2] and p[i + 1] in VOWELS:
            continue
        out.append(c)
    return "".join(out)


def ezafe_form(phones: str) -> str:
    """The ezafe a word takes: "ye" after a vowel, "e" otherwise (ketAb-e, xAne-ye, but rAdiyo-ye)."""
    return "ye" if phones[-1:] in VOWELS and phones[-1:] != "i" else "e"
