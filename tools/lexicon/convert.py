"""From the notations of the sources to the phoneme alphabet of `pve.phonemes`.

What the sources do differently: /ow/ is written "o" (HomoRich and the dictionary merge), LLM labels carry
English digraphs, question marks, case slips and dropped glides, vocalised dictionaries mark only some
letters. Every function returns None rather than guess when a reading does not fit its spelling.
"""
from __future__ import annotations

import re
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pve.lexicon.spelling import (
    DAMMA,
    FATHA,
    SHADDA,
    SUN,
    ZWNJ,
    alignments,
    consistent,
    fold,
    silent_h,
    well_formed,
)
from pve.phonemes import is_valid

# Stems where و is /ow/, written by hand. Used only to restore what the sources write as "o".
OW = ["مورد", "تولید", "روشن", "دوران", "موضوع", "توصیه", "موجود", "صوت", "موقع", "توضیح", "قول", "دولت", "جلو", "نوع", "نوآور", "نوروز", "نوزاد", "نوجوان", "نوساز", "نوپا", "نوظهور", "موجب", "توسعه", "حوصله", "توصیف", "شوق", "حوزه", "حوله", "توزیع", "اوضاع", "فوری", "فورا", "شورا", "اولویت", "اوج", "نوبت", "پلو", "گوجه", "توهین", "موج", "سوق", "ذوب", "فوق", "روحانی", "روحانیت", "روحانیون", "شوهر", "حوض", "لوح", "قوم", "توفیق", "فردوس", "پرتو", "توحید", "توجیه", "زوج", "حول", "سوغات", "ذوق", "مولا", "مولوی", "هولناک", "موسوم", "اوراق", "اولاد", "موعود", "موعد", "قلمرو", "قوس", "جوهر", "اوصاف", "روغن", "توبیخ", "اولیا", "اوباش", "غوغا", "صنوبر", "روضه", "خودرو", "پیشرو", "پیاده\u200cرو", "پیادهرو", "تندرو", "راهرو", "میانه\u200cرو", "درو", "کشو", "گرو", "گروگان", "چوگان", "توقیف", "نوکر", "خسرو", "توطئه", "موهبت", "موزون", "موکب", "مولد", "مورث", "کوثر", "جولان", "جوشن", "گوهر", "روزن", "رونق", "صولت", "عورت", "کودن", "گودال", "لوث", "موقوف", "مولود", "موکول", "موضع", "موطن", "نوحه", "یوم", "توام", "توبه", "تورات", "خوف", "خوض", "شوکت", "صومعه", "طوق", "غور", "فوج", "قولنج", "لوزه", "لوزی", "لوزالمعده", "موعظه", "نومید", "هودج", "طور", "اوقات", "اوان", "دوره", "نویسندگ", "مافوق", "دورا", "اورنگ", "نوسازی", "نوشهر", "نوگرا", "نوین", "نوآوری", "نورسیده", "نوشیروان", "انوشیروان", "کیخسرو", "ابراهیم\u200cنو", "کورش", "نوظهور", "چطور", "اینطور", "آنطور", "بطور", "همینطور", "همانطور", "به\u200cطور", "پلوپز", "چلو", "چلوکباب", "آبجو", "جودوسر", "تاکسیرو", "پیرو", "دنباله\u200cرو", "تکرو", "سواره\u200cرو", "ماشین\u200cرو", "فرارو", "جلودار", "جلوگیری", "نوبهار", "موازن", "شوم\u200cبخت", "توابع", "موهوم", "موروث", "موثق", "مولانا", "توجه\u200cنامه", "توده\u200cنو", "یوسف\u200cنو", "نونهال", "نوعروس", "نودولت", "نوآموز", "نوبر", "نواده\u200cنو"]
_OW_NOT = {"موهوم", "توابع", "موازن", "نویسندگ", "کورش", "نوین", "موثق"}
_OW = sorted({fold(w) for w in OW} - {fold(w) for w in _OW_NOT}, key=len, reverse=True)
_OW_SHORT = re.compile(r"^(?:نو|جو|دور|طور|جور)(?=$|‌|ها|تر|ی$|ی‌|یی|م$|ش$|مان|شان)")
_AFFIX = ("", "بی", "نا", "هم", "پر", "کم", "بد", "خوش", "می", "باز", "غیر", "ضد", "پیش", "کتاب", "تازه", "یک", "دو", "سه")


@lru_cache(maxsize=200_000)
def _ow_at(word: str) -> frozenset[int]:
    out = {1} if _OW_SHORT.match(word) else set()
    for stem in _OW:
        i = word.find(stem)
        while i >= 0:
            if i == 0 or word[i - 1] == ZWNJ or word[:i] in _AFFIX or len(stem) > 4:
                out.add(i + stem.index("و"))
                if stem.endswith(("رو", "نو")) or stem in ("جلو", "پلو", "پرتو", "کشو", "گرو", "درو", "چلو"):
                    out.discard(i + stem.index("و"))
                    out.add(i + len(stem) - 1)
            i = word.find(stem, i + 1)
    return frozenset(out)


def restore_ow(word: str, phones: str) -> str:
    """dolat > dowlat, now that the spelling and the hand-written stems say so; loans keep "o"."""
    if "و" not in word or "o" not in phones:
        return phones
    where = _ow_at(word)
    if not where:
        return phones
    for al in alignments(word, phones, 1):
        return "".join("ow" if i in where and c == "o" else c for i, c in enumerate(al))
    return phones


# Second halves of Arabic compounds, as they stand alone in «دستور العمل», «بحار الانوار», «ماوراء الطبیعه», «حجت الاسلام».
_ARABIC_TAIL = "عمل|انوار|طبیعه|اسلام|اسلامی|ملل|مللی|دوله|سلطنه|ملک|زمان|فضل|قاسم|علما|شهدا|سیر|مثل|حال|تحریر|تاسیس|تاریخ|حرام|حرمین|نهرین"
_SINGLE_IY = re.compile("مالیات|محتویات|مقتضیات|تجلیات|مشتهیات|فیات")


def regular(word: str, ph: str) -> str:
    """What the sources write in more than one way, in the way Tehran says it. Nothing here tells two words apart."""
    ph, plus, tail = ph.partition("+")
    if len(ph) < 4:
        return ph + plus + tail
    ph = re.sub(r"iy(?=$|h)", "i", ph)                                        # qeyrenezAmi, not qeyrenezAmiy
    if ("یت" in word or "یات" in word) and not _SINGLE_IY.search(word) and not re.match(
            r"t(a[^aeoAiu]|ow)[^aeoAiu]iya", ph):                             # but taqviyat, towliyat, tarbiyat are other nouns
        ph = re.sub(r"(?<=[^aeoAiuy])iy(?=at|At)", "iyy", ph)                 # one abstract -iyyat for all: qowmiyyat
    if word.startswith("خود") and len(word) > 3:
        ph = re.sub("^xud", "xod", ph)
    if word.startswith("دوران"):
        ph = re.sub("^durAn", "dowrAn", ph)
    if re.search("گرا(?!ن)", word):                                                         # gerA; the engine adds garA as a variant
        at = re.search(f"گرا(?=$|ی|ئ|ها|{ZWNJ}|ن$)", word)
        if at and not word.startswith("گرام") and (at.start() or len(word) < 7):
            ph = re.sub(r"g[ao]rA(?=$|y|\?i|h)", "gerA", ph)
    if "کشتی" in word:                                                        # a ship is keSti today; koSti, wrestling, stays
        ph = ph.replace("kaSti", "keSti")
    if "الدین" in word[1:]:
        ph = re.sub(r"[ae](?=ddin)", "o", ph)                                 # nuroddin, badroddin
    if "الله" in word[1:] and "بسم" not in word:
        ph = re.sub(r"(?<=[^aeoAiu?])a(?=llAh)", "o", ph)                     # ?AyatollAh
    if re.fullmatch(f"ال(?:{_ARABIC_TAIL})", word):
        ph = "?o" + ph[2:] if ph[:2] in ("?a", "?e") else ph
    if re.match("ا[تطد][^اوی]", word):
        ph = re.sub(r"^\?e([td])(?=e[^aeoAiu]+A)", r"?e\1\1", ph)            # ?ettelA?At, ?eddeAhA
    # muhaqqiq, mutafakkir, tafakkur: the middle letter of these patterns is always double
    if re.match("م[^ای]{3}", word):
        ph = re.sub(r"^(mo[^aeoAiu]a)([^aeoAiu])(?=[ae][^aeoAiu])", r"\1\2\2", ph)
    if re.match("مت[^ای]{3}", word):
        ph = re.sub(r"^(mot[ae][^aeoAiu]a)([^aeoAiu])(?=[ae][^aeoAiu])", r"\1\2\2", ph)
    if re.match("ت[^ای]{3}", word):
        ph = re.sub(r"^(ta[^aeoAiu]a)([^aeoAiu])(?=o[^aeoAiu])", r"\1\2\2", ph)
    return ph + plus + tail


_DIGRAPH = (("kh", "x"), ("sh", "S"), ("zh", "Z"), ("ch", "C"), ("gh", "q"))
_V = "aeoAiu"


def corpus_reading(word: str, raw: str, ezafe: bool | None) -> str | None:
    """A HomoRich word label -> phones without the ezafe (a WRITTEN ezafe gives "phones+ye")."""
    ph = raw
    if ph.endswith("?") and word[-1] not in "عءئ":
        ph = ph[:-1]
    if ph[:1] in _V:
        ph = "?" + ph
    if "ه" + ZWNJ not in word:                                # xeili, xayli: both are xeyli
        flat = re.sub("a(?=y([^aeoAiuy]|$))", "e", ph.replace("ei", "ey"))
        ph = flat if consistent(word, _glides(flat)) else ph
    if not consistent(word, _glides(ph)) and "h" in ph:
        for a, b in _DIGRAPH:
            ph = ph.replace(a, b)
    ph = _glides(ph)
    if _misread_article(word, ph):
        return None
    ph = assimilate(word, ph)
    if word.endswith(("ای", "وی", "ه‌ی")) and ph.endswith("ye"):
        base = word[:-2] if word.endswith("‌ی") else word[:-1]
        return _checked(base, ph[:-2], "+ye")
    tries = [ph]
    if ph.endswith("ye") and word[-1] in "هیاوع":
        tries.insert(0, ph[:-2])
    elif ph.endswith("e") and (word[-1] != "ه" or ph.endswith(("Ahe", "uhe", "ohe", "eyhe"))):
        tries.insert(0, ph[:-1])
    if ezafe is False and len(tries) > 1 and word[-1] != "ه":
        tries.reverse()
    for t in tries:
        r = _checked(word, t, "")
        if r:
            return r
    return None


def _glides(ph: str) -> str:
    ph = re.sub(r"i(?=[aeoAu])", "iy", ph)
    ph = re.sub(r"(?<=[eo])(?=[aeoAiu])", "?", ph)
    ph = re.sub(r"(?<=[Aau])(?=[aeoAiu])", "?", ph)
    return ph


_SUFFIX = {"ای", "ام", "ات", "اش", "ان", "اند", "ایم", "اید", "است", "ایی", "ایست"}


def _hiatus(word: str, ph: str) -> str:
    """بی‌ادب bi?adab, not the label's "biadab": a second member that begins with a vowel keeps its onset."""
    left, _, right = word.partition(ZWNJ)
    if right[:1] not in ("ا", "آ") or right in _SUFFIX:
        return ph
    for k in range(2, len(ph) - 1):
        if ph[k - 1] in _V and ph[k] in "y" + _V and consistent(left, ph[:k]):
            rest = "?" + ph[k:].lstrip("y")
            if consistent(right, rest):
                return ph[:k] + rest
    return ph


def _checked(word: str, ph: str, tail: str) -> str | None:
    if ZWNJ in word:
        ph = _hiatus(word, ph)
    if "eh?" in ph and "ه" + ZWNJ in word[3:]:
        ph = ph.replace("eh?", "e?")                         # چهره‌اش Cehre?aS, not the label's "Cehreh?aS"
    if len(ph) < 2 or not consistent(word, ph) or not well_formed(ph):
        return None
    if ph.endswith("o") and word[-1] not in "و":
        return None
    if ph[-1] in "ae" and word[-1] not in "هو":
        return None
    if word.endswith("ه") and ph[-1] not in "ehao":
        return None                                          # negAh, not the label's "negA"
    return restore_ow(word, silent_h(word, ph)) + tail


_TODAY = ((re.compile("^mota(?=[^aeoAiu])"), "mote", "مت"), (re.compile("(?<=[aeoAiu][^aeoAiu])ag(?=i$|An$|Ani$|i)"), "eg", ""),
          (re.compile("(?<=[aeoAiu][^aeoAiu]{2})ag(?=i$|An$|Ani$)"), "eg", ""))


def today(word: str, ph: str) -> str:
    """Older vowels of whole word classes in today's Tehran standard: motavajjeh > motevajjeh,
    parandagAn > parandegAn. n before b is written n: saying it as m is a rule of the voice, not of the word."""
    if "نب" in word or "نپ" in word:
        ph = ph.replace("mb", "nb").replace("mp", "np")
    if "خو" in word:                                         # the و of خواب، خویش، خوش has been silent for centuries
        ph = ph.replace("xvA", "xA").replace("xvi", "xi").replace("xva", "xo")
    for rx, new, start in _TODAY:
        if word.startswith(start) and (start or word.endswith(("گی", "گان", "گانی"))):
            ph = rx.sub(new, ph)
    return ph


def _misread_article(word: str, ph: str) -> bool:
    """"haqAlzzahme" for «حق‌الزحمه»: the Arabic article spelled out letter by letter."""
    return ZWNJ + "ال" in word and re.search("[^aeoAiu?]Al", ph) is not None


def assimilate(word: str, ph: str) -> str:
    """fAreqoltahsil > fAreqottahsil: the l of the article before a sun letter."""
    for m in re.finditer("(?<=..)ال(.)", word):
        if c := SUN.get(m[1]):
            ph = re.sub(f"(?<=[^aeoAiu?][oae])l{c}{c}?(?=[aeoAiu])", c + c, ph, count=1)
    return ph


def dictionary_reading(word: str, ph: str, ph_ow: str | None) -> str | None:
    """A reading of the dictionary merge -> our phones, or None when it does not fit its spelling."""
    ph, ph_ow = assimilate(word, ph), assimilate(word, ph_ow or "") or None
    p = ph_ow or ph
    if not consistent(word, p):
        p = ph
        if not consistent(word, p):
            return None
    if _misread_article(word, p):
        return None
    if not ph_ow:
        p = restore_ow(word, p)
    return today(word, silent_h(word, p)) if is_valid(p) else None


def marked_ow(word: str, ph: str, spec: str) -> str:
    """Moein/Dehkhoda write «دَولت»: a fatha before و that came out as "o" is the diphthong ow."""
    if "o" not in ph or "و" not in word or FATHA not in (spec or ""):
        return ph
    marked = {m.group(1) for m in re.finditer("(.)" + SHADDA + "?" + FATHA, spec)}
    marked_o = {m.group(1) for m in re.finditer("(.)" + SHADDA + "?" + DAMMA, spec)}
    for al in alignments(word, ph, 1):
        return "".join("ow" if c == "o" and word[i] == "و" and i and word[i - 1] in marked - marked_o else c
                       for i, c in enumerate(al))
    return ph


# --------------------------------------------------------------------------------- plain Latin names
_LATIN = {"kh": ["x"], "ch": ["C"], "sh": ["S"], "zh": ["Z"], "gh": ["q"], "ph": ["f"], "aa": ["A"], "ee": ["i"],
          "oo": ["u"], "ou": ["u", "ow", "o"], "ow": ["ow"], "ey": ["ey"], "ei": ["ey"], "ay": ["ey", "Ay", "ay"],
          "ai": ["Ay", "ey"], "a": ["a", "A"], "e": ["e"], "o": ["o", "ow"], "i": ["i"], "u": ["u", "o"], "w": ["v"],
          "c": ["k"], "'": ["?", ""], "’": ["?", ""], "-": [""], "â": ["A"], "ā": ["A"], "x": ["x"], "y": ["y", "i"]}


def latin_reading(word: str, latin: str, limit: int = 400) -> str | None:
    """Informal romanisation + spelling -> phones, only when exactly one reading fits both."""
    s = latin.strip().lower()
    if word.endswith("ه") and s.endswith("eh"):
        s = s[:-1]
    beam, i = [""], 0
    while i < len(s):
        two = _LATIN.get(s[i : i + 2])
        opts, step = (two, 2) if two else (_LATIN.get(s[i], [s[i]]), 1)
        beam = [b + o for b in beam for o in opts][:limit]
        i += step
    good = set()
    for b in beam:
        for v in {b, re.sub(r"(?<=[aeoAiu])(?=[aeoAiu])", "?", b), _glides(b)}:
            v = "?" + v if v[:1] in _V else v
            if is_valid(v) and consistent(word, v) and well_formed(v):
                good.add(v)
    if len(good) == 1:
        return good.pop()
    short = {g for g in good if "ow" not in g}
    return short.pop() if len(short) == 1 else None

