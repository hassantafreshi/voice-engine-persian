"""Words made of known pieces: «کتاب‌خوان», «بی‌ادب», «گفت‌وگو», «احتمالا», «خیابون».

Each function returns analyses in the units of the morphology (expected occurrences), always far below
those of a listed word, so that a compound is a fallback and never competes with a dictionary entry.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable
from dataclasses import replace

from ..ir import Reading
from .guess import by_pattern
from .nouns import BOUND
from .spelling import SUN, ZWNJ
from .verbs import COLLOQUIAL, Analysis

Find = Callable[[str], list[Analysis]]

# letters, phones, POS of the whole, may the stem be joined without a ZWNJ
SUFFIXES = (
    ("گاه", "gAh", "NOUN"), ("ستان", "estAn", "NOUN"), ("دان", "dAn", "NOUN"), ("زار", "zAr", "NOUN"), ("کده", "kade", "NOUN"),
    ("مند", "mand", "ADJ"), ("ناک", "nAk", "ADJ"), ("گر", "gar", "NOUN"), ("کار", "kAr", "NOUN"), ("چی", "Ci", "NOUN"),
    ("بان", "bAn", "NOUN"), ("وار", "vAr", "ADJ"), ("انه", "Ane", "ADJ"), ("ین", "in", "ADJ"), ("ینه", "ine", "ADJ"),
    ("ور", "var", "ADJ"), ("سار", "sAr", "NOUN"), ("فام", "fAm", "ADJ"), ("گون", "gun", "ADJ"), ("گونه", "gune", "ADJ"), ("گانه", "gAne", "ADJ"), ("گار", "egAr", "NOUN"),
    ("شناس", "SenAs", "NOUN"), ("شناسی", "SenAsi", "NOUN"), ("نامه", "nAme", "NOUN"), ("خانه", "xAne", "NOUN"),
    ("ایسم", "ism", "NOUN"), ("یسم", "ism", "NOUN"), ("یست", "ist", "NOUN"), ("چه", "Ce", "NOUN"), ("ک", "ak", "NOUN"),
    ("یت", "iyyat", "NOUN"), ("پور", "pur", "PROPN"), ("زاده", "zAde", "PROPN"), ("نژاد", "neZAd", "PROPN"),
    ("نیا", "niyA", "PROPN"), ("فر", "far", "PROPN"), ("آباد", "?AbAd", "PROPN"), ("اباد", "AbAd", "PROPN"),
    ("سازی", "sAzi", "NOUN"), ("پذیر", "pazir", "ADJ"), ("پذیری", "paziri", "NOUN"), ("آمیز", "?Amiz", "ADJ"), ("انگیز", "?angiz", "ADJ"),
)
PREFIXES = (
    ("بی", "bi", "ADJ"), ("نا", "nA", "ADJ"), ("هم", "ham", "NOUN"), ("پر", "por", "ADJ"), ("کم", "kam", "ADJ"), ("غیر", "qeyre", "ADJ"),
    ("غیرِ", "qeyre", "ADJ"), ("ضد", "zedde", "ADJ"), ("پیش", "piS", "NOUN"), ("باز", "bAz", "NOUN"), ("فرا", "farA", "ADJ"), ("ابر", "?abar", "NOUN"),
    ("ریز", "riz", "NOUN"), ("خوش", "xoS", "ADJ"), ("بد", "bad", "ADJ"), ("تک", "tak", "ADJ"), ("چند", "Cand", "ADJ"), ("نیم", "nim", "NOUN"),
    ("پسا", "pasA", "NOUN"), ("پاد", "pAd", "NOUN"), ("میان", "miyAn", "NOUN"), ("برون", "borun", "NOUN"), ("درون", "darun", "NOUN"), ("سوء", "su?e", "NOUN"),
    ("فوق", "fowqe", "ADJ"), ("مافوق", "mAfowqe", "ADJ"), ("شبه", "Sebhe", "NOUN"), ("قابل", "qAbele", "ADJ"), ("عدم", "?adame", "NOUN"),
    ("نو", "now", "ADJ"), ("تازه", "tAze", "ADJ"), ("یک", "yek", "ADJ"), ("دو", "do", "ADJ"), ("سه", "se", "ADJ"), ("پاک", "pAk", "ADJ"),
)
_BY_SUFFIX = sorted(SUFFIXES, key=lambda x: -len(x[0]))


def _shared(options: list[Analysis], n: int) -> list[tuple[Analysis, float]]:
    """The first `n` options with their share among them, so that the doubtful reading of a part stays doubtful."""
    top = options[:n]
    total = sum(a.weight for a in top) or 1.0
    return [(a, a.weight / total) for a in top]


def _cut(first: int, last: int, share: float, *weights: float, kind: str = "") -> dict[str, float]:
    """What speaks for a border: long parts, frequent parts, and no doubt about how the parts are read."""
    short, rare = min(first, last), min(weights)
    out = {"share": max(-5.0, math.log(max(share, 1e-3))), "rare": min(5.0, max(0.0, math.log(30.0 / max(rare, 0.01))))}
    if short < 4:
        out["short" if short < 3 else "three"] = 1.0
    if kind:
        out[kind] = 1.0
    return out


def _glue(a: str, b: str, tight: bool = False) -> str:
    """Join two readings. A glottal stop between a consonant and a vowel stays in a loose compound
    (xoS?axlAq) and goes in a tight one (?exterA?Amiz keeps it only after a vowel)."""
    if tight and b[:1] == "?" and a[-1:] not in tuple("aeoAiu"):
        return a + b[1:]
    if b[:1] in tuple("aeoAiu") and a[-1:] in tuple("aeoAiu"):
        return a + "?" + b
    return a + b


def derived(word: str, find: Find) -> list[Analysis]:
    """stem + derivational suffix, or prefix + stem, with or without a ZWNJ between them."""
    out: list[Analysis] = []
    for let, ph, pos in _BY_SUFFIX:
        if not word.endswith(let) or len(word) - len(let) < 2:
            continue
        head = word[: -len(let)]
        zw = head.endswith(ZWNJ)
        head = head.rstrip(ZWNJ)
        if not zw and (len(head) < 3 or let in ("ک", "ین")) and let not in ("گاه", "ستان", "نامه", "خانه", "مند", "ناک", "کده", "بان"):
            continue
        for st, share in _shared(find(head), 3):
            if st.pos in ("VERB", "PRON", "NUM") and not zw and (let, st.pos) != ("گانه", "NUM"):
                continue
            p = ph[1:] if let == "ستان" and st.phones[-1:] in tuple("aeoAiu") else ph
            if let == "یت" and st.phones[-1:] == "i":
                p = "yat"
            out.append(Analysis(_glue(st.phones, p, True), pos, word, {"Derived": let}, share * 0.02 * st.weight ** 0.5 * (1 if zw else 0.3),
                                st.register, "morph:derived", cut=_cut(len(head), 9, share, st.weight, kind="suffix" if len(let) > 2 else "")))
    for let, ph, pos in PREFIXES:
        if not word.startswith(let) or len(word) - len(let) < 3:
            continue
        rest = word[len(let):]
        zw = rest.startswith(ZWNJ)
        rest = rest.lstrip(ZWNJ)
        if not zw and (len(rest) < 4 or let in ("دو", "سه", "یک", "نو", "ابر", "باز")):
            continue
        for st, share in _shared(find(rest), 3):
            if st.pos == "VERB" and st.feats.get("VerbForm") == "Fin":
                continue
            out.append(Analysis(_glue(ph, st.phones), pos, word, {**st.feats, "Derived": let + "-"},
                                share * 0.02 * st.weight ** 0.5 * (1 if zw else 0.3), st.register, "morph:derived",
                                cut=_cut(9, len(rest), share, st.weight, kind="prefix3" if len(let) > 2 else "prefix")))
    return out


# What is cut (بریدن), not carried (بردن): «شیشه‌بر» SiSebor, but «نامه‌بر» nAmebar, «زمان‌بر» zamAnbar.
_CUT = frozenset(re.split(" ", "شیشه چوب آهن سنگ کاغذ فلز پارچه گوشت برگ کابل لوله شاخ شاخه ناخن مو پشم نخ فوم ورق کیک نان پیتزا سیم لیزر چمن کاشی سرامیک دم گوش جیب "
                 "کیف سر میوه یونجه علف درخت ام‌دی‌اف"))


# What is killed (کشتن), not pulled (کشیدن): «نسل‌کشی» naslkoSi, but «نقشه‌کش» naqSekeS, «زحمت‌کش» zahmatkeS.
_KILLED = frozenset(re.split(" ", "نسل آدم مردم انسان خود دیگر برادر خواهر پدر مادر فرزند پسر دختر زن مرد شوهر همسر بچه کودک نوزاد یهودی مسلمان شیعه دشمن گاو گوسفند خر اسب "
                    "سگ گربه گرگ شیر ببر پلنگ خرس مار موش اژدها دیو غول مگس حشره آفت پشه سوسک ساس شپش کک مورچه ماهی نهنگ میکروب باکتری ویروس قارچ علف انگل "
                    "اسپرم جلبک هیولا زامبی خوک شتر فیل قهرمان وقت مهمان شاه"))
# second half -> what the first half has to be, the stem and its verb if it is, the stem and its verb if not
_STEMS = {"بر": (_CUT, ("bor", "بریدن"), ("bar", "بردن")), "کش": (_KILLED, ("koS", "کشتن"), ("keS", "کشیدن"))}

# stems that are another word when they stand alone: barley, jow; an inn, sorA
_ONE_SOUND = {"جو": ("ju", "جستن"), "گرا": ("gerA", "گراییدن"), "سرا": ("sarA", "سرودن"), "گردان": ("gardAn", "گرداندن"), "ستیز": ("setiz", "ستیزیدن")}


def _agent(first: str, last: str) -> list[tuple[Analysis, float]]:
    """«بر», «کش» and «جو» as the second half of a compound are verb stems, never the word that they are alone; for the first two
    the first half tells which stem."""
    ye = "i" if last[-1] == "ی" else ""
    if (one := _ONE_SOUND.get(last.removesuffix("ی"))) is not None and len(first) > 2:
        return [(Analysis(one[0] + ("?" if ye and one[0][-1] in "Au" else "") + ye, "NOUN", one[1], {"Suffixoid": "1"}, 3.0), 1.0)]
    if last.removesuffix("ی") not in _STEMS:
        return []
    firsts, this, other = _STEMS[last.removesuffix("ی")]
    p = 0.95 if first in firsts else 0.05
    return [(Analysis(ph + ye, "NOUN", verb, {"Suffixoid": "1"}, 3.0), q) for (ph, verb), q in ((this, p), (other, 1 - p))]


def by_zwnj(word: str, find: Find, tail: Find) -> list[Analysis]:
    """«کتاب‌خوان», «گفت‌وگو», «تصمیم‌گیری»: the writer marked the border."""
    out: list[Analysis] = []
    for k, c in enumerate(word):
        if c != ZWNJ:
            continue
        a, b = word[:k], word[k + 1 :]
        if b in BOUND or a in ("می", "نمی"):                       # an ending or a prefix makes no compound
            continue
        if b.startswith("و") and len(b) > 2:                       # the linking o of a pair
            for x, p in _shared(find(a), 2):
                for y, q in _shared(tail(b[1:].lstrip(ZWNJ)), 2):
                    pair = _pair(word, x, y, "o", 0.02 * p * q)
                    pair.pos = "NOUN" if y.pos == "ADJ" else pair.pos
                    out.append(pair)
        for x, p in _shared(find(a), 4):
            for y, q in _agent(a, b) or _shared([t for t in tail(b) if t.phones != "beyn"], 4):      # who sees, never "between"
                out.append(_pair(word, x, y, "", 0.02 * p * q))
    return out


_BEFORE_AL = {"علی": "?ala", "حتی": "hatta", "مع": "ma?a", "فی": "fi", "الی": "?ela"}      # Arabic prepositions: ?alalxosus, filvAqe?


def arabic_pair(word: str, find: Find) -> list[Analysis]:
    """«دارالفنون» dArolfonun, «حق‌الزحمه» haqqozzahme, «فوق‌العاده»: two nouns joined by the Arabic article.
    Before a sun letter its l becomes that letter. Persian says -ol-; -al- is a rarity."""
    out: list[Analysis] = []
    k = word.find("ال", 2)
    while k > 0:
        a, b = word[:k].rstrip(ZWNJ), word[k + 2 :].lstrip(ZWNJ)
        if len(a) >= 2 and len(b) >= 3:
            if a in _BEFORE_AL and word[k - 1] == ZWNJ:
                for y, q in _shared([y for y in find(b) if y.pos != "VERB"], 2):
                    rest = y.phones[1:] if y.phones[0] == "?" and b[0] in "اآ" else y.phones
                    out.append(Analysis(_BEFORE_AL[a] + SUN.get(b[0], "l") + rest, "ADV", word, {}, 0.5 * q, "", "morph:compound"))
            for x, p in _shared(find(a), 2) if a not in _BEFORE_AL else ():
                for y, q in _shared(find(b), 2):
                    if x.pos == "VERB" or y.pos == "VERB" or x.phones[-1] in "aeoAu":
                        continue
                    joint = SUN.get(b[0], "l")
                    rest = y.phones if b[0] in SUN or y.phones[0] != "?" or b[0] == "ع" else y.phones[1:]
                    for vowel, share in (("o", 0.95), ("a", 0.05)):
                        out.append(Analysis(x.phones + vowel + joint + rest, "NOUN", word, {}, 0.02 * share * p * q
                                            * (x.weight * y.weight) ** 0.25, "", "morph:compound"))
        k = word.find("ال", k + 1)
    return out


def article(word: str, find: Find) -> list[Analysis]:
    """«(حجت) الاسلام», «(بین) المللی»: the second half of an Arabic pair, written as a word of its own. After a word
    its glottal stop is not said (`Liaison`)."""
    if not word.startswith("ال") or len(word) < 5:
        return []
    out = []
    joint = SUN.get(word[2], "l")
    for st, p in _shared(find(word[2:]), 2):
        if st.pos == "VERB" or st.phones[:2] == joint * 2:
            continue
        for vowel, share in (("o", 0.9), ("a", 0.1)):
            out.append(Analysis("?" + vowel + joint + st.phones, st.pos, word, {**st.feats, "Liaison": "1"},
                                0.006 * share * p * st.weight ** 0.5, "", "morph:compound"))
    return out


def periphrastic(word: str, read: Callable[[str], Iterable[Reading]]) -> list[Analysis]:
    """«خواهند‌رفت», «آمده‌بود», «گفته‌شده‌است»: a verb of several words that the writer tied with a ZWNJ."""
    a, _, b = word.rpartition(ZWNJ)
    if not a or len(b) < 2:
        return []
    out = []
    for x in read(a):
        future = x.feats.get("Tense") == "Fut"
        if not future and x.feats.get("VerbForm") != "Part":
            continue
        for y in read(b):
            if y.pos not in ("VERB", "AUX") or future and (y.feats.get("Tense"), y.feats.get("Person")) != ("Past", "3"):
                continue
            feats = dict(x.feats) if future else {**y.feats, "Aspect": "Perf"}
            out.append(Analysis(_glue(x.phones, y.phones), "VERB", y.lemma if future else x.lemma, feats,
                                math.exp(x.scores["lex"] + y.scores["lex"]), x.register or y.register, "morph:verb"))
    return out


# Written alone these end in no vowel («غیر» qeyr), as a first half they do; and -estAn is no setAn "take!", -emAn no mAn.
_LINKED = frozenset(let for let, ph, _ in PREFIXES if ph[-1] == "e")
_ENDINGS = frozenset(("ستان", "مان", "تان", "شان", "ست", "مون", "تون", "شون", "مه", "ته", "شه"))      # «منظورتون», «پسرمه»


_TIED = {"و": ("va", True), "از": ("?az", True), "در": ("dar", True), "هر": ("har", True), "بر": ("bar", True), "هم": ("ham", False)}      # «وسلام», «اوهم»


def by_split(word: str, find: Find, tail: Find) -> list[Analysis]:
    """«دانشنامه»: two known words written as one. The last resort before guessing."""
    out: list[Analysis] = []
    if word.endswith(("مون", "تون", "شون")) and len(word) > 6 and any(a.weight >= 1 and a.pos == "NOUN" for a in find(word[:-3])):
        return []                                                    # «کانالمون» is our channel, no "kAnA + lemon"
    for k in range(2, len(word) - 1):
        if word[k - 1] == ZWNJ or word[k] == ZWNJ or word[:k] in _LINKED or word[k:] in _ENDINGS:
            continue
        for x, p in _shared(find(word[:k]), 2):
            for y, q in _agent(word[:k], word[k:]) or _shared(tail(word[k:]), 2):
                if x.weight < 1 or y.weight < 0.3 or min(k, len(word) - k) < 3 and x.weight * y.weight < 400:
                    continue
                a = _pair(word, x, y, "", 0.0005 * p * q * min(k, len(word) - k))
                a.source = "morph:split"
                a.cut = _cut(k, len(word) - k, p * q, x.weight, 30.0 if "Suffixoid" in y.feats else y.weight, kind="stem" if "Suffixoid" in y.feats else "")
                out.append(a)
    for small, (said, first) in _TIED.items():
        rest = word.removeprefix(small) if first else word.removesuffix(small)
        if rest == word or len(rest) < 4 and (first or rest not in ("او", "من", "تو", "ما", "این", "اون")):
            continue
        for y, q in _shared([y for y in find(rest) if y.weight >= 1], 2):
            a = replace(y, phones=_glue(said, y.phones) if first else _glue(y.phones, said), source="morph:split",
                        weight=0.01 * q, sense="", cut=_cut(4, 4, q, y.weight))
            out.append(a)
    out.sort(key=lambda a: -a.weight)
    return out[:6]


def _pair(word: str, x: Analysis, y: Analysis, link: str, k: float) -> Analysis:
    w = k * (x.weight * y.weight) ** 0.25
    tight = y.feats.get("Suffixoid") == "1"
    pos = y.pos if y.pos not in ("", "VERB") else "NOUN"
    feats = {k: v for k, v in y.feats.items() if k not in ("Suffixoid", "VerbForm", "Tense")}
    reg = COLLOQUIAL if COLLOQUIAL in (x.register, y.register) else x.register or y.register
    return Analysis(_glue(x.phones + link, y.phones, tight), pos, word, feats, w, reg, "morph:compound")


_ENDS_ADJ = frozenset(["شده", "نشده", "یافته", "نیافته", "دیده", "گرفته", "رفته", "تبار", "زبان", "پیکر", "پسند", "بخش", "نفره", "رتبه", "دار", "پذیر", "ناپذیر", "انگیز", "برانگیز", "آمیز", "پرور", "بنیان", "نهاد", "محور"])
_ENDS_NOUN = frozenset(["نویس", "شناس", "دان", "نامه", "گذار", "انبار"])


def word_class(word: str, a: Analysis, find: Find) -> str:
    """The class that a formation gives the whole word; "" where it does not decide."""
    if a.source not in ("morph:compound", "morph:derived"):
        return a.pos
    first, mark, last = word.rpartition(ZWNJ)
    if "Ye" in a.feats and last != "ای":                            # «طرح‌ریزی», «پرخوری»: the -i makes the name of the action
        return "NOUN" if a.source == "morph:compound" or a.feats.get("Derived") == "پر-" else a.pos
    if a.source == "morph:compound" and mark:
        if last in _ENDS_ADJ:
            return "ADJ"
        if last in _ENDS_NOUN:
            return "NOUN"
        head = max(find(first), key=lambda x: x.weight, default=None)
        if head is not None and head.pos == "PROPN":                # «علی‌اکبر»
            return "PROPN"
        if head is not None and head.pos == "ADJ" and a.pos == "NOUN" and last[-1:] != "ی" and a.feats.get("VerbForm") != "Inf" and not last.endswith(("دن", "تن")):
            return "NOUN" if first.endswith(("ترین", "نخستین", "اولین", "آخرین")) else "ADJ"    # «سنگین‌وزن», «کوتاه‌مدت»; «نخستین‌بار»
    return a.pos if a.pos in ("NOUN", "ADJ", "PROPN") else ""


def _arabic(letters: str, phones: str) -> bool:
    """Does a noun look Arabic? Only such words take the tanvin: «احتمالا», «قبلا», not «روزا», «دکترا»."""
    if re.search("[پچژگ]", letters) or phones[-1] in "aeoAu":
        return False
    if len(letters) == 3:                                         # قبل، بعد، ابد، کل: no long vowel inside
        return re.fullmatch("[^aeoAiu][aeo][^aeoAiu]{2}|[^aeoAiu]a[^aeoAiu][ae][^aeoAiu]|.a?[^aeoAiu][ai][^aeoAiu]", phones) is not None
    if len(letters) == 2:
        return phones[-1] == phones[-2]                           # کلا، جدا
    if letters[-1] == "ت" and phones.endswith("at") and len(letters) > 3:
        return True
    same = phones.replace("?", "").replace("ow", "o")
    return any(p.replace("?", "").replace("ow", "o") == same for p in by_pattern(letters)) or phones.endswith("iyy")


def tanvin(word: str, find: Find) -> list[Analysis]:
    """«احتمالا», «نهایتا»: the adverb written without its mark; «معمولن»: written as it is said."""
    if len(word) >= 4 and word[-1] == "ن":
        # the grammar passes know by this role that no ezafe can follow («خوبن», «معمولن»)
        return [Analysis(a.phones, "ADV", word[:-1] + "ا", {"CliticRole": "Cop"}, a.weight, COLLOQUIAL, "morph:spelling", a.sense)
                for a in find(word[:-1] + "ا") if a.phones.endswith("an")]
    if len(word) < 4 or word[-1] != "ا":
        return []
    out = [Analysis(a.phones + "an", "ADV", word, {}, a.weight * 0.02, "", "morph:spelling")
           for a in find(word[:-1]) if a.pos != "PROPN" and "Derived" not in a.feats and _arabic(word[:-1], a.phones)]
    if word.endswith("تا"):
        out += [Analysis(a.phones[:-1] + "atan", "ADV", word, {}, a.weight * 0.005, "", "morph:spelling")
                for a in find(word[:-2] + "ه") if a.phones[-1] == "e" and a.pos != "PROPN"]
    return out


def tehrani(word: str, find: Find) -> list[Analysis]:
    """«خیابون», «حموم»: the spoken u for a written A before n and m."""
    out: list[Analysis] = []
    for a, b, tail in (("ون", "ان", "An"), ("وم", "ام", "Am")):
        i = word.rfind(a)
        if i <= 0:
            continue
        for st in find(word[:i] + b + word[i + 2 :])[:3]:
            j = st.phones.rfind(tail)
            if j > 0:
                out.append(Analysis(st.phones[:j] + "u" + st.phones[j + 1 :], st.pos, st.lemma, dict(st.feats), st.weight * 0.1,
                                    COLLOQUIAL, "morph:spelling"))
    return out


def joined_ke(word: str, find: Find) -> list[Analysis]:
    """«کسیکه», «اونیکه», «وقتیکه»: a word in -i and the که of its clause."""
    if not word.endswith("یکه") or len(word) < 5:
        return []
    return [Analysis(a.phones + "ke", a.pos, word, {}, a.weight * 0.05, a.register, "morph:spelling")
            for a in sorted(find(word[:-2]), key=lambda a: -a.weight)[:2] if a.phones.endswith("i") and a.pos in ("NOUN", "PRON", "DET")]


_SMALL = frozenset(["PRON", "ADV", "SCONJ", "CCONJ", "INTJ"])


def run_together(word: str, find: Find) -> list[Analysis]:
    """«شمامثلا», «حالاچرا»: two small words after each other without the space. Nouns and verbs are left to `by_split`."""
    out = []
    for k in range(3, len(word) - 2):
        x, y = (max(find(w), key=lambda a: a.weight, default=None) for w in (word[:k], word[k:]))
        if x and y and x.pos in _SMALL and y.pos in _SMALL and min(x.weight, y.weight) >= 1 and not x.feats.keys() | y.feats.keys():
            out.append(Analysis(x.phones + y.phones, y.pos, word, {}, 0.01, COLLOQUIAL if COLLOQUIAL in (x.register, y.register) else "", "morph:joined"))
    return out


def madda(word: str, find: Find) -> list[Analysis]:
    """«اب», «امد»: people leave the madda out, so the آ word is always among the readings of an ا word."""
    if word[0] != "ا" or len(word) < 2:
        return []
    return [Analysis(a.phones, a.pos, a.lemma, dict(a.feats), a.weight * 0.04, a.register, "morph:spelling")
            for a in find("آ" + word[1:]) if a.phones[:2] == "?A"]

