"""How Persian letters and phones correspond: key folding, letter/phone alignment, spelling checks.

`align(word, phones)` splits a reading into one chunk per letter. Everything that needs to know "which
vowel belongs to which letter" uses it: the filter for typed diacritics, the noise filter of the
builders (a reading that cannot be aligned with its spelling is a mislabelled one), and the guesser.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

ZWNJ = "‌"
FATHATAN, DAMMATAN, KASRATAN = "ً", "ٌ", "ٍ"
FATHA, DAMMA, KASRA, SHADDA, SUKUN = "َ", "ُ", "ِ", "ّ", "ْ"
MADDA, HAMZA_ABOVE, HAMZA_BELOW, DAGGER = "ٓ", "ٔ", "ٕ", "ٰ"
MARKS = f"{FATHATAN}{DAMMATAN}{KASRATAN}{FATHA}{DAMMA}{KASRA}{SHADDA}{SUKUN}{MADDA}{HAMZA_ABOVE}{HAMZA_BELOW}{DAGGER}"
_MARK_RE = re.compile(f"[{MARKS}ـ]")

_FOLD = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه", "أ": "ا", "إ": "ا", "ٱ": "ا",
                       "ؤ": "و", "ە": "ه", "ہ": "ه", "ھ": "ه"})

CONSONANT = {
    "ب": "b", "پ": "p", "ت": "t", "ث": "s", "ج": "j", "چ": "C", "ح": "h", "خ": "x", "د": "d", "ذ": "z",
    "ر": "r", "ز": "z", "ژ": "Z", "س": "s", "ش": "S", "ص": "s", "ض": "z", "ط": "t", "ظ": "z", "غ": "q",
    "ف": "f", "ق": "q", "ک": "k", "گ": "g", "ل": "l", "م": "m", "ن": "n",
}
SHORT = ("", "a", "e", "o")


def strip_marks(text: str) -> str:
    return _MARK_RE.sub("", text)


def fold(word: str) -> str:
    """The key under which a spelling is stored and looked up: no diacritics, one form per letter.

    ZWNJ is kept (it is meaningful: «به‌نام» is not «بهنام»); «ئ» is kept because it is a letter of
    its own in «مسئول»; `respell` lists the other habits of writing it.
    """
    w = unicodedata.normalize("NFC", word).translate(_FOLD)
    w = _MARK_RE.sub("", w)
    return re.sub(f"{ZWNJ}+", ZWNJ, w).strip(ZWNJ + " ")


def respell(key: str) -> list[str]:
    """Other spellings of the same word to try when `key` itself is not listed."""
    out = []
    if ZWNJ in key:
        out.append(key.replace(ZWNJ, ""))
    if "یی" in key:
        out.append(key.replace("یی", "ئی", 1))
        out.append(key.replace("یی", "یء", 1))
    if "ئ" in key:                          # «سئول», «لئو», «دوئل»: between other vowels it is a sound of its own
        out.append(re.sub("ئ(?=ی)|(?<=[ای])ئ(?!و)", "ی", key))
        out.append(re.sub("(?<!و)ئ(?=[هتل])", "ا", key))
        out.append(re.sub("ئو", "وو", key))
        out.append(re.sub("وئو", "وو", key))
    if "وو" in key:
        out += [key.replace("وو", "ئو", 1), *([key.replace("وو", "و", 1)] if len(key) > 3 else [])]      # «وود» is no «ود»
    if key.endswith("ا"):
        out.append(key + "ء")
    if key.endswith("اء"):
        out.append(key[:-1])
    if "ات" in key[-3:] and "یات" in key:
        out.append(key.replace("یات", "یئت"))
    return [k for k in dict.fromkeys(out) if k and k != key]


def respelled(key: str, phones: str) -> str:
    """The reading that a listed word gives to `key`, which is spelled a little differently; "" = it is another word:
    «سی‌دی» is no «سیدی», «اس‌اس» no «اساس». The two halves have to sound on their own."""
    if "ائ" in key:
        phones = re.sub("Ay(?=[eo])", "A?", phones)
    head, _, tail = key.partition(ZWNJ)
    if not head or not tail or tail in _ENDING or tail.startswith(("ها", "تر", "ات", "ان", "گ")) or head in ("می", "نمی"):
        return phones
    for k in range(1, len(phones)):
        a, b = phones[:k], phones[k:]
        onset = b[0] in "?aeoA" and (b[0] != "A" or tail[0] == "آ") if tail[0] in "اآ" else b[0] not in "aeoAiu"
        if (onset and consistent(head, a) and consistent(tail, b)
                and any(v in b for v in "aeoAiu") and (a[-1] not in "aeo" or head[-1] in "هو")):
            return phones
    return ""


_ENDING = {"ای", "ام", "ات", "اش", "اند", "ایم", "اید", "است", "ی", "یی", "م", "ت", "ش", "مان", "تان", "شان", "ان", "ست", "ند", "یم", "ید"}
_AFTER_HE = re.compile(f"ه{ZWNJ}ا(ی|یی|م|ت|ش|ند|یم|ید)$")
_HA = re.compile(r"hA(y|yi|m|t|S|nd|yim|yid)?$")


def false_plural(word: str, phones: str) -> bool:
    """«نامه‌ای» is a letter, never the names (nAmhA) of «نام‌های»: a ه before the half-space belongs to the word.
    With one, «نام‌های» is no nAme?i either; «بندهای» without it may be bande?i, from texts that lost theirs."""
    return bool(_AFTER_HE.search(word) and _HA.search(phones)) or word.endswith(ZWNJ + "های") and phones.endswith("e?i")


# --------------------------------------------------------------------------------------------- align
# The letters that swallow the l of the Arabic article, and their sound.
SUN = {"ت": "t", "ث": "s", "د": "d", "ذ": "z", "ر": "r", "ز": "z", "س": "s", "ش": "S", "ص": "s", "ض": "z", "ط": "t", "ظ": "z", "ن": "n"}


def _chunks(letter: str, i: int, word: str) -> tuple[str, ...]:
    """What `word[i]` may stand for: its consonant with the short vowel written on it, or its vowel."""
    last = i == len(word) - 1 or word[i + 1] == ZWNJ
    first = i == 0 or word[i - 1] == ZWNJ
    c = CONSONANT.get(letter)
    if c:
        forms = [c + v for v in SHORT] + [c + c + v for v in SHORT]
        if letter == "ن" and word[i + 1 : i + 2] in ("ب", "پ"):
            forms += ["m" + v for v in SHORT]
        if letter == "ل" and i and word[i - 1] == "ا" and word[i + 1 : i + 2] in SUN and (i > 2 or i == 1):
            forms.append("")                                    # the Arabic article: dArossalAm, ?oddin
        if letter == "ل" and i and word[i - 1] in "ال" and word[i + 1 : i + 2] == "ه":
            forms += ["lA", "llA"]                              # the A of الله، الهی، الهه has no letter
        return tuple(forms)
    if letter == "آ":
        return ("?A", "A", "yA") if not first else ("?A", "A")
    if letter in "اأإ":
        if first:
            return ("?a", "?e", "?o", "?", "?A", "a", "e", "o", "A", "")
        out = ["A", "?A", "?a", "?e", "?o", "?", "yA"]
        if last:
            out.append("an")
        if word[i - 1] == "و" or word[i + 1 : i + 2] == "ل" or word[i - 1] in "وف":
            out.append("")          # xAstan (و carries A), abd-ollAh, belaxare
        return tuple(out)
    if letter == "و":
        return ("v", "va", "ve", "vo", "vv", "vva", "vve", "vvo", "u", "w", "o", "ow", "?u", "A", "?a", "?e", "?o", "?", "")
    if letter == "ی":
        out = ["i", "y", "ya", "ye", "yo", "yy", "yya", "yye", "yyo", "iy", "iya", "iye", "iyo", "iyy", "iyya",
               "iyye", "iyyo", "?i", "?iy"]
        if last:
            out.append("A")
        return tuple(out)
    if letter == "ه":
        out = ["h", "ha", "he", "ho", "hh", "hha", "hhe", "hho"]
        if last:
            out.append("")
        return tuple(out)
    if letter == "ع":
        return tuple(q + v for q in ("?", "??", "") for v in SHORT)
    if letter in "ءئؤ":
        out = [q + v for q in ("?", "", "y") for v in SHORT] + ["?i", "yi"]
        if letter == "ؤ":
            out += ["v", "va", "ve", "vo", "?u", "u", "o"]
        return tuple(out)
    if letter == ZWNJ:
        return ("",)
    return ()


@lru_cache(maxsize=4096)
def alignments(word: str, phones: str, limit: int = 8) -> tuple[tuple[str, ...], ...]:
    """Every way (up to `limit`) to cut `phones` into one chunk per letter of `word`."""
    n, m = len(word), len(phones)
    dead: set[tuple[int, int]] = set()
    out: list[tuple[str, ...]] = []

    def walk(i: int, p: int, acc: tuple[str, ...]) -> bool:
        if len(out) >= limit:
            return True
        if i == n:
            if p == m:
                out.append(acc)
                return True
            return False
        if (i, p) in dead:
            return False
        found = False
        for chunk in _chunks(word[i], i, word):
            if not phones.startswith(chunk, p):
                continue
            q = p + len(chunk)
            # a silent ه, a carrier ا or و needs the vowel that it stands for just before it
            if chunk == "":
                prev = phones[p - 1 : p]
                if word[i] == "ه" and prev not in ("e", "a"):
                    continue
                if word[i] == "و" and not (word[i - 1 : i] == "خ" and phones[p : p + 1] in ("A", "i", "e", "a", "o")):
                    continue
            if word[i] == "و" and chunk == "w" and phones[p - 1 : p] != "o":
                continue
            if chunk in ("i", "u", "A", "o", "a", "e") and phones[p - 1 : p] in tuple("aeoAiu") and phones[p - 1 : p]:
                continue                                    # no two vowels in a row inside a word
            if walk(i + 1, q, acc + (chunk,)):
                found = True
        if not found:
            dead.add((i, p))
        return found

    walk(0, 0, ())
    return tuple(out)


_SAID_H = re.compile("^(م(توجه|تنبه|شابه|تشابه|وجه|رفه|نزه|واجه|شبه|ثابه|کره|شافه)|گره|زره|فربه|ابله|اله|هفده|هجده|سیه|(گه|نا|آ|ن|جای|خر|در|بار|لشکر)گه|پادشه|"
                     "(باز|شیر|سود|بهره|فرمان|رای|نان|زیان|آب|یاد|حاصل)ده)$")


def silent_h(word: str, phones: str) -> str:
    """The ه after a final /e/ is a letter, no sound: Sode and not "Sodeh", also inside «چهره‌ها». It is said in «گره», «متوجه»."""
    if "h" not in phones or "ه" not in word:
        return phones
    for al in alignments(word, phones, 1):
        out, part = list(al), 0
        for i, c in enumerate(word):
            if c == ZWNJ:
                part = i + 1
                continue
            last = c == "ه" and al[i] == "h" and i > part + 1 and (i == len(word) - 1 or word[i + 1] == ZWNJ) and out[i - 1][-1:] in ("e", "a")
            if last and sum(ch in "aeoAiu" for ch in "".join(out[part:i])) > 1 and not _SAID_H.match(word[part : i + 1]):
                out[i], out[i - 1] = "", out[i - 1][:-1] + "e"
        return "".join(out)
    return phones


def consistent(word: str, phones: str) -> bool:
    return bool(alignments(word, phones, 1))


_CLUSTER = re.compile(r"[^aeoAiu]{4}|[^aeoAiu]{3}$|^[^aeoAiu]{2}|[aeoAiu]{2}")


def well_formed(phones: str) -> bool:
    """Persian syllables are CV, CVC or CVCC: no initial cluster, at most two final consonants."""
    return bool(phones) and any(c in "aeoAiu" for c in phones) and not _CLUSTER.search(phones)
