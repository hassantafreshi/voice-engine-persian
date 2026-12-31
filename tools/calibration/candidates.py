"""From a compiled sentence to the ways each word may have been said, and the classes they are reported in.

Every word gets, with and without an ezafe:
    * the sounds the lexicon gives a real share of the spelling (`PLAUSIBLE`);
    * each of them as fast or colloquial speech reduces it (`reduced`): the same reading, said the easy way;
    * on demand the "open" set: sounds the lexicon thinks very rare, and every change of one short vowel. They are
      charged `OPEN_COST` nats, because three quarters of such differences are the recogniser's.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from acoustic import GIVE_UP, Alt
from pve.ir import Utterance
from pve.passes.postlex import DATA, _colloquial
from pve.passes.view import Token, View, is_finite, loose

PLAUSIBLE = math.log(0.005)
OPEN_COST = 2.0
MOST = 6                                    # plausible sounds of one word
VOWELS = "aeoAiu"
CLASSES = ("homograph", "verb form", "proper name", "number", "other word")
HERE = Path(__file__).resolve().parent


# ------------------------------------------------------------------------------------------------ phones -> tokens
def tokens(phones: str) -> list[tuple[str, bool]]:
    """Phones as the recogniser meets them: doubled consonants are one, a glottal stop or an h between other sounds
    may be missing, so may the glide of a diphthong and the last stop of a cluster."""
    p = re.sub(r"([^aeoAiu])\1", r"\1", phones)
    out: list[tuple[str, bool]] = []
    for i, c in enumerate(p):
        prev, nxt = p[i - 1] if i else "", p[i + 1 : i + 2]
        optional = False
        if c == "?":
            optional = True
        elif c == "h":
            optional = not (prev in VOWELS and prev and not nxt)
        elif c == "w":
            optional = True
        elif c == "y" and prev in ("i", "e") and (prev == "i" or nxt not in VOWELS or not nxt):
            c, optional = "Y", True
        elif c in "td" and not nxt and prev in ("s", "S", "z", "x", "f", "n"):
            optional = True
        elif c == "n" and nxt in ("b", "p"):
            c = "N"
        out.append((c, optional))
    if all(o for _, o in out):
        out = [(c, False) for c, _ in out]
    return out


def ezafe_tokens(phones: str) -> list[tuple[str, bool]]:
    return [("y", True), ("e", False)] if phones[-1:] in VOWELS else [("e", False)]


# ------------------------------------------------------------------------------------------------ free variation
@lru_cache(maxsize=1)
def _variants() -> list[tuple[str, tuple[str, ...]]]:
    out = []
    for line in (HERE / "variants.tsv").read_text("utf-8").splitlines():
        if line and line[0] != "#":
            word, *forms = line.split("\t")
            out.append((word, tuple(dict.fromkeys(loose(f) for f in forms))))
    return out


_CLITIC = re.compile(r"^(.*)[ae](S|t|m|SAn|Sun|tAn|tun|mAn|mun)$")


def _easy(k: str, verb: bool) -> str:
    """Sounds with the same easy form differ by nothing a listener minds: the h at the end of «متوجه», the glide of
    -oyi or -oi, oy or oi, Ay or Ai, -iS or -iyaS for a suffix after -i, bo- for be- before a verb."""
    k = re.sub(r"(?<=[aeo])h$", "", k).replace("oyi", "oi").replace("iyr", "yir")
    k = re.sub(r"([oA])i(?=[^aeoAiu])", r"\1y", re.sub(r"iy[ae](?=(S|t|m|Sun|tun|mun|SAn|tAn|mAn)$)", "i", k))
    return re.sub(r"^bo", "be", k) if verb else k


def is_free(t: Token, a: str, b: str) -> bool:
    """Do sounds a and b of this word differ by free variation only?"""
    if a == b or _easy(a, False) == _easy(b, False) or tokens(a) == tokens(b):      # the last: only doubling, inaudible here
        return True
    if a[:1] == b[:1] == "b" and _easy(a, True) == _easy(b, True) and all((r := _best(t, k)) is None or r.pos == "VERB" for k in (a, b)):
        return True
    word = t.form.replace("\u200c", "")
    if word == "و" and {a, b} <= {"va", "o", "vo", "yo"}:
        return True
    for w, forms in _variants():
        if w in word:
            for x in forms:
                for y in forms:
                    if x != y and x in a and a.replace(x, y, 1) == b:
                        return True
    ra, rb = _best(t, a), _best(t, b)
    if ra is None or rb is None:
        return False
    if "Clitic" in ra.feats and "Clitic" in rb.feats:                 # ketAb-aS, ketAb-eS
        x, y = _CLITIC.match(a), _CLITIC.match(b)
        if x and y and x[1] == y[1] and x[2] == y[2]:
            return True
    if ra.pos == rb.pos and ra.pos not in ("", "VERB", "AUX") and ra.lemma == rb.lemma and not (ra.sense and rb.sense and ra.sense != rb.sense):
        known = lambda r: any(s.startswith("lex:") for s in r.sources)                     # noqa: E731
        return known(ra) and known(rb)
    return False


def _best(t: Token, key: str):
    rs = [t.word.readings[k] for s in t.sounds if s.key == key for k in s.readings]
    return max(rs, key=lambda r: r.scores.get("lex", -99.0), default=None)


# ------------------------------------------------------------------------------------------------ reductions
_ENDINGS = (("onand", "onan"), ("and", "an"), ("onad", "one"), ("Arad", "Are"), ("ad", "e"), ("id", "in"))
_WORDS = {"را": ("ro", "o"), "است": ("?as", "e", "s"), "و": ("o", "vo"), "دیگر": ("dige",), "اگر": ("?age",), "یک": ("ye",), "برای": ("barA", "vAse"),
          "چهار": ("CAr",), "که": ("k",), "آن": ("?un",), "رو": ("o",), "چیزی": ("Cizi",), "بگذار": ("bezAr",), "می‌گذارد": ("mizAre",),
          "الان": ("?alAn", "?al?An"), "همین": ("hamin",), "مثل": ("mese", "mesle"), "وقتی": ("vaxti",), "وقت": ("vaxt",), "یعنی": ("yani",)}


# Only some words turn An into un, Am into um; «ایران», «انجام», «سلام» never do. Stems, looked for at the start of the
# word (after می, نمی, ب, ن for the verbs), and the possessive endings.
_UN = re.compile(r"^(?:هم)?(?:آن(?!لاین)|همان|خانه|نان$|جان|باران|تهران|تابستان|زمستان|خیابان|بیابان|میدان|نشان|جوان|ارزان|مهمان|دندان|زبان|حیوان|آسمان|استخوان|ران$|"
                 r"تمام|حمام|آرام|کدام|بادام|دانه|شانه|دیوانه|بهانه|روانه|میان|قربان|فراوان|پنهان|شیطان|دکان|آشیانه|صبحانه)|"
                 r"^(?:ن?می|ب|ن)?(?:دان|توان|مان|خوان|رسان|نشان|چرخان|تکان|سوزان|پوشان|گردان|کشان)(?:م|د|ی|یم|ید|ند|ه|ن|ین)$|.{2}(?:شان|تان|مان)$")
_UN_NOT = re.compile(r"^(?:زمان|درمان|سازمان|ساختمان|داستان|استان|لهستان|دانشمند|انسان|فرمان|ایمان|پیمان|آلمان|گمان|عثمان|دبستان|دبیرستان|بیمارستان|تیمارستان|کهکشان|درخشان|یکسان|دهقان|آنف|آنت|جاندر|دوستان|باستان|کومان|پیشکسوتان)")


def reduced(t: Token, phones: str) -> list[tuple[str, str]]:
    """[(name of the reduction, phones)] for a reading that is written in full."""
    word, r = t.form, _best(t, loose(phones))
    out: dict[str, str] = {}
    lexical, _ = _colloquial(DATA / "colloquial.tsv")
    if word in lexical and not lexical[word] == phones:
        out[lexical[word]] = "word"
    for p in _WORDS.get(word, ()):
        out.setdefault(p, "word")
    bare = word.replace("\u200c", "").replace(" ", "")
    m = re.search(r"(?:(?<=.)|^)A(?=[nm])(?!.*A[nm])", phones)
    if m and _UN.search(bare) and not _UN_NOT.search(bare):
        out.setdefault(phones[:m.start()] + "u" + phones[m.end():], "An>un")
    if r is not None and r.pos in ("VERB", "AUX") and is_finite(r):
        for a, b in _ENDINGS:
            if phones.endswith(a) and len(phones) > len(a) + 1:
                p = phones[: -len(a)] + b
                out.setdefault(p, "verb ending")
                if "A" in p and re.search(r"A(?=n)", p):
                    out.setdefault(re.sub(r"A(?=n)", "u", p, count=1), "verb ending")
                break
    return [(name, p) for p, name in out.items() if p != phones]


# ------------------------------------------------------------------------------------------------ alternatives
@dataclass(slots=True)
class Option:
    sound: str                              # key of the sound, as in the view of the sentence
    ezafe: bool
    form: str = ""                          # "" as written, else the name of the reduction
    tier: int = 0                           # 0 the lexicon's plausible sounds, 1 the open set


def swaps(phones: str) -> list[str]:
    return [phones[:i] + v + phones[i + 1:] for i, c in enumerate(phones) if c in "aeo" and phones[i + 1 : i + 2] != "w" for v in "aeo" if v != c]


@dataclass(slots=True)
class Heard:
    """One spoken word of the text with everything it might have been."""
    token: Token
    last: bool
    asked: str = ""                         # the sound the engine chose
    plausible: list[tuple[str, str]] = field(default_factory=list)      # (sound, phones)
    rare: list[tuple[str, str]] = field(default_factory=list)

    @classmethod
    def of(cls, t: Token, last: bool) -> Heard:
        h = cls(t, last)
        r = t.word.reading
        others = {s.key for s in t.sounds}
        for s in t.sounds:
            best = max((t.word.readings[k] for k in s.readings), key=lambda r: r.scores.get("lex", -99.0))
            mine = r is not None and any(t.word.readings[k] is r for k in s.readings)
            if mine:
                h.asked = s.key
            if (s.lex > PLAUSIBLE and len(h.plausible) < MOST) or mine:
                h.plausible.append((s.key, best.phones))
                also = {loose(r.phones): r.phones for r in map(t.word.readings.__getitem__, s.readings)}      # free variants that the lexicon lists
                h.plausible += [(s.key, p) for k, p in also.items() if k != loose(best.phones) and k not in others - {s.key}]      # a form two sounds share stays with its own
            elif len(h.rare) < MOST:
                h.rare.append((s.key, best.phones))
        return h

    def alternatives(self, open_set: bool) -> list[Alt]:
        out: list[Alt] = []
        seen: set[tuple] = set()

        def add(phones: str, option: Option, prior: float = 0.0) -> None:
            toks = tokens(phones)
            if option.ezafe:
                toks = toks + ezafe_tokens(phones)
            if tuple(toks) not in seen:
                seen.add(tuple(toks))
                out.append(Alt(toks, option, prior))

        links = (False,) if self.last else (False, True)
        for key, phones in self.plausible:
            for e in links:
                add(phones, Option(key, e))
        for key, phones in self.plausible:
            for name, p in reduced(self.token, phones):
                for e in links:
                    add(p, Option(key, e, name))
        if open_set:
            for key, phones in self.rare:
                for e in links:
                    add(phones, Option(key, e, "", 1), -OPEN_COST)
            for key, phones in self.plausible[:2]:
                for p in swaps(phones):
                    for e in links:
                        add(p, Option(loose(p), e, "", 1), -OPEN_COST)
        return [*out, GIVE_UP]


def heard(u: Utterance) -> list[Heard]:
    ts = [t for s in u.sentences for t in View(s).tokens]
    return [Heard.of(t, i + 1 == len(ts)) for i, t in enumerate(ts)]


# ------------------------------------------------------------------------------------------------ classes
_DIGIT = re.compile(r"[0-9۰-۹٠-٩]")


def class_of(h: Heard) -> str:
    """One class per word; the first that fits."""
    w, r = h.token.word, h.token.word.reading
    if _DIGIT.search(w.text) or r.pos == "NUM":
        return "number"
    if r.pos == "PROPN":
        return "proper name"
    if r.pos in ("VERB", "AUX"):
        return "verb form"
    rivals = [k for k, _ in h.plausible if not is_free(h.token, k, h.asked)]
    return "homograph" if rivals else "other word"


def blind_ezafe(h: Heard, after: Heard | None) -> bool:
    """An ezafe that cannot be heard apart: after a word in -e, or before a word that starts with e."""
    k = h.asked[-1:]
    return k == "e" or (after is not None and after.asked[:1] == "e")


def ezafe_impossible(h: Heard) -> bool:
    """Words that never take an ezafe, whatever the sentence: a check on the instrument, not on the engine."""
    r = h.token.word.reading
    return (r.pos in ("VERB", "AUX") and is_finite(r)) or h.token.form in _NEVER


_NEVER = frozenset("و که از به در با تا را رو یا اگر اگه ولی اما این آن اون هم چون باید شاید خیلی بر هر چه یه یک".split())
