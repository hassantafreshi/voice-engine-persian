"""The verb system of Persian as a generator, not a list.

A finite verb is  [preverb] [prefix] stem [ending] [object clitic].  The table `data/verbs.tsv` holds
about 385 simple verbs (past and present stem); `data/preverbs.tsv` says which take بر، در، باز، فرو،
فرا، وا، ور; everything else is the grammar below, formal and Tehrani side by side. `analyse` cuts a
written form in every possible way and returns all analyses, so «ببرم» gives both bebaram and beboram.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .spelling import ZWNJ


@dataclass(slots=True)
class Analysis:
    phones: str
    pos: str
    lemma: str
    feats: dict[str, str]
    weight: float                    # expected number of occurrences in the reference corpus (~3 M words)
    register: str = ""
    source: str = "morph:verb"
    sense: str = ""
    cut: dict[str, float] = field(default_factory=dict)      # how good the cut into two words is (compounds.py), for `_UNLISTED`


@dataclass(slots=True, frozen=True)
class Stem:
    letters: str
    phones: str                      # without a word-initial glottal stop
    lemma: str                       # infinitive, with its preverb never included
    past: bool
    weight: float
    register: str = ""
    intrans: bool = False
    vowel_end: str = ""              # "glide": گو+ید, "bare": Tehrani خوا+د, "" consonant


@dataclass(slots=True, frozen=True)
class End:
    phones: str
    feats: tuple[tuple[str, str], ...]
    weight: float
    register: str = ""
    cuts: tuple[int, ...] = ()       # where a ZWNJ may stand inside the ending
    need: int = -1                   # a ZWNJ is obligatory there (written forms like «‌اش»)


PERSONS = {"1S": ("1", "Sing"), "2S": ("2", "Sing"), "3S": ("3", "Sing"),
           "1P": ("1", "Plur"), "2P": ("2", "Plur"), "3P": ("3", "Plur")}
P_WEIGHT = {"1S": 0.18, "2S": 0.10, "3S": 0.42, "1P": 0.09, "2P": 0.07, "3P": 0.14}
COLLOQUIAL, LITERARY = "colloquial", "literary"

# person endings: letters, phones, person, register
_PRES = [("م", "am", "1S", ""), ("ی", "i", "2S", ""), ("د", "ad", "3S", ""), ("یم", "im", "1P", ""),
         ("ید", "id", "2P", ""), ("ند", "and", "3P", ""),
         ("ه", "e", "3S", COLLOQUIAL), ("ین", "in", "2P", COLLOQUIAL), ("ن", "an", "3P", COLLOQUIAL)]
_PRES_GLIDE = [("یم", "yam", "1S", ""), ("یی", "yi", "2S", ""), ("ئی", "yi", "2S", ""), ("ید", "yad", "3S", ""),
               ("ییم", "yim", "1P", ""), ("ئیم", "yim", "1P", ""), ("یید", "yid", "2P", ""),
               ("ئید", "yid", "2P", ""), ("یند", "yand", "3P", ""), ("یین", "yin", "2P", COLLOQUIAL)]
_PRES_BARE = [("م", "m", "1S", COLLOQUIAL), ("ی", "y", "2S", COLLOQUIAL), ("د", "d", "3S", COLLOQUIAL),
              ("یم", "ym", "1P", COLLOQUIAL), ("ید", "yd", "2P", COLLOQUIAL), ("ین", "yn", "2P", COLLOQUIAL),
              ("ن", "n", "3P", COLLOQUIAL), ("ند", "nd", "3P", COLLOQUIAL)]
_PAST = [("م", "am", "1S", ""), ("ی", "i", "2S", ""), ("", "", "3S", ""), ("یم", "im", "1P", ""),
         ("ید", "id", "2P", ""), ("ند", "and", "3P", ""),
         ("ین", "in", "2P", COLLOQUIAL), ("ن", "an", "3P", COLLOQUIAL)]
_PERFECT = [("ام", "?am", "1S", ""), ("ای", "?i", "2S", ""), ("ئی", "?i", "2S", ""), ("است", "?ast", "3S", ""),
            ("ایم", "?im", "1P", ""), ("اید", "?id", "2P", ""), ("اند", "?and", "3P", ""),
            ("م", "<am", "1S", COLLOQUIAL), ("ی", "<i", "2S", COLLOQUIAL), ("ست", "<ast", "3S", COLLOQUIAL),
            ("س", "<as", "3S", COLLOQUIAL), ("یم", "<im", "1P", COLLOQUIAL), ("این", "?in", "2P", COLLOQUIAL),
            ("ین", "<in", "2P", COLLOQUIAL), ("ن", "<an", "3P", COLLOQUIAL), ("ان", "?an", "3P", COLLOQUIAL)]
# object clitics: letters, phones after a consonant, after a vowel, person, register
_CLITICS = [("م", "am", "m", "1S", ""), ("ت", "at", "t", "2S", ""), ("ش", "aS", "S", "3S", ""),
            ("مان", "emAn", "mAn", "1P", ""), ("تان", "etAn", "tAn", "2P", ""), ("شان", "eSAn", "SAn", "3P", ""),
            ("ت", "et", "t", "2S", COLLOQUIAL), ("ش", "eS", "S", "3S", COLLOQUIAL),
            ("مون", "emun", "mun", "1P", COLLOQUIAL), ("تون", "etun", "tun", "2P", COLLOQUIAL),
            ("شون", "eSun", "Sun", "3P", COLLOQUIAL)]
_C_WEIGHT = {"1S": 0.006, "2S": 0.006, "3S": 0.02, "1P": 0.002, "2P": 0.002, "3P": 0.004}


def _person(p: str) -> tuple[tuple[str, str], ...]:
    return (("Person", PERSONS[p][0]), ("Number", PERSONS[p][1]))


def _with_clitics(table: list[tuple[str, str, str, str]], imperative: bool) -> dict[str, list[End]]:
    out: dict[str, list[End]] = defaultdict(list)
    rows = list(table)
    for let, ph, person, reg in rows:
        feats = _person(person)
        rare = 0.03 if ph == "nd" else 0.4 if ph == "yd" else 1.0      # می‌خواند is xAnad, hardly ever Tehrani xAnd
        out[let].append(End(ph, feats, P_WEIGHT[person] * rare, reg))
        if let in ("ه", "یی", "ئی") or (let == "ی" and ph == "y"):
            continue
        for cl, after_c, after_v, cp, creg in _CLITICS:
            if cp[0] == person[0] and person[0] != "3":
                continue                                        # «*زدمم»: no reflexive clitic
            vowel = ph[-1:] == "i"
            f = feats + (("Clitic", PERSONS[cp][0] + PERSONS[cp][1]), ("CliticRole", "Obj"))
            w = P_WEIGHT[person] * _C_WEIGHT[cp]
            r = creg or reg
            if vowel:
                if creg:
                    out[let + cl].append(End(ph + after_v, f, w, COLLOQUIAL, (len(let),)))
                if len(cl) == 1:
                    out[let + "ا" + cl].append(End(ph + "y" + after_c, f, w, r, (len(let),), len(let)))
            else:
                out[let + cl].append(End(ph + after_c, f, w, r, (len(let),)))
                if len(cl) == 1 and let:
                    out[let + "ا" + cl].append(End(ph + after_c, f, w, r, (len(let),), len(let)))
    if any(let == "ه" for let, *_ in rows):                     # می‌زنتش mizanateS
        for cl, after_c, _, cp, creg in _CLITICS:
            f = _person("3S") + (("Clitic", PERSONS[cp][0] + PERSONS[cp][1]), ("CliticRole", "Obj"))
            if creg or cp == "1S":
                out["ت" + cl].append(End("at" + after_c, f, 0.1 * _C_WEIGHT[cp], COLLOQUIAL))
    return dict(out)


PRES_END = {"": _with_clitics(_PRES, False), "glide": _with_clitics(_PRES_GLIDE, False),
            "bare": _with_clitics(_PRES_BARE, False)}
PAST_END = _with_clitics(_PAST, False)
_IMP = (("Person", "2"), ("Number", "Sing"), ("Mood", "Imp"))
IMP_END: dict[str, list[End]] = {"": [End("", _IMP, 0.25)]}
for _cl, _ac, _av, _cp, _creg in _CLITICS:                       # بزنش، بگیرشون
    if _cp[0] != "2":
        IMP_END.setdefault(_cl, []).append(End(_ac, _IMP + (("Clitic", "".join(PERSONS[_cp])), ("CliticRole", "Obj")),
                                               0.25 * _C_WEIGHT[_cp], _creg))
PERF_END: dict[str, list[End]] = {}
for _l, _p, _per, _reg in _PERFECT:
    PERF_END.setdefault(_l, []).append(End(_p, _person(_per), P_WEIGHT[_per] * (0.15 if _reg else 1), _reg))

# prefix letters, phones, group of stems it attaches to, feats, weight on past stems, on present stems, register
_PREFIXES = [
    ("", "", "bare", {}, 1.0, 0.06, ""),
    ("می", "mi", "mi", {"Aspect": "Imp"}, 0.15, 1.0, ""),
    ("نمی", "nemi", "mi", {"Aspect": "Imp", "Polarity": "Neg"}, 0.03, 0.2, ""),
    ("ب", "be", "bn", {"Mood": "Sub"}, 0.0004, 0.35, ""),
    ("ن", "na", "bn", {"Polarity": "Neg"}, 0.1, 0.06, ""),
    ("م", "ma", "bn", {"Polarity": "Neg", "Mood": "Imp"}, 0.0, 0.0015, LITERARY),
    ("همی", "hami", "mi", {"Aspect": "Imp"}, 0.0003, 0.0003, LITERARY),
]

# Tehrani stems that are not a sound rule: kind, letters, phones, infinitive, groups, letters after the prefix
_TEHRANI = [
    ("pres", "ر", "r", "رفتن", "mi bn"), ("pres", "ش", "S", "شدن", "mi bn"), ("pres", "د", "d", "دادن", "mi bn"),
    ("pres", "گ", "g", "گفتن", "mi bn"), ("pres", "ذار", "zAr", "گذاشتن", "bare mi bn"),
    ("pres", "زار", "zAr", "گذاشتن", "mi bn"), ("pres", "تون", "tun", "توانستن", "mi bn bare"),
    ("past", "تونست", "tunest", "توانستن", "mi bn bare"), ("past", "دونست", "dunest", "دانستن", "mi bn bare"),
    ("pres", "شین", "Sin", "نشستن", "mi bn bare"), ("pres", "شور", "Sur", "شستن", "mi bn"),
    ("past", "ذاشت", "zASt", "گذاشتن", "mi bn bare"), ("past", "زاشت", "zASt", "گذاشتن", "mi bn bare"),
    ("past", "شست", "Sast", "نشستن", "mi"), ("pres", "شون", "Sun", "نشاندن", "mi bn"),
    ("pres", "شکون", "Sekun", "شکاندن", "mi bn"),
]
_BO = {"xor", "kon", "rav", "dav"}          # imperatives said with bo-: boxor, bokon, boro, bodo


def _vowel_first(ph: str) -> bool:
    return ph[0] in "aeoAiu"


def _placed(letters: str, phones: str, group: str) -> list[tuple[str, str, str]]:
    """The written and spoken shapes of a stem after nothing / می / ب‌ن‌م: (letters, phones, register)."""
    if not _vowel_first(phones):
        return [(letters, phones, "")]
    if group == "bare":
        return [(letters, "?" + phones, "")]
    glide = ("?" if phones[0] in "ie" else "y") + phones
    rest = letters[1:]
    if group == "mi":
        out = [(letters, glide, "")]
        if letters[0] == "آ":
            out.append(("ا" + rest, glide, ""))
        elif phones.startswith("an"):
            out.append((rest, phones[1:], COLLOQUIAL))           # می‌ندازم mindAzam
        elif phones.startswith("oft"):
            out += [(rest, "yoft" + phones[3:], COLLOQUIAL), ("و" + rest, "yoft" + phones[3:], COLLOQUIAL),
                    ("ی" + rest, "yoft" + phones[3:], COLLOQUIAL)]
        return out
    if phones[0] == "i":
        return [(letters, "?" + phones, "")]
    glide = "y" + phones
    out = [("ی" + "ا" + rest, glide, "")]
    if letters[0] != "آ":
        out.append(("ی" + rest, glide, ""))
        if phones.startswith("oft"):
            out.append(("یو" + rest, glide, COLLOQUIAL))
        elif phones.startswith("andA"):
            out.append((rest, phones[1:], COLLOQUIAL))           # «بندازه» bendAze, «ننداز» nandAz
    return out


def _before_un(letters: str, phones: str) -> str:
    """What stands before the spoken «ون» of a stem in -An: the «و» of «خواند» is silent, no second one is written («خوند» xund)."""
    return letters.removesuffix("و") if not phones.endswith("v") else letters


class Verbs:
    def __init__(self, data: Path):
        self.stems: dict[str, dict[str, list[tuple[Stem, str, str]]]] = {g: defaultdict(list) for g in ("bare", "mi", "bn")}
        self.lemmas: dict[str, float] = {}
        self.table: list[tuple[str, str, str, str, str]] = []
        self._nominal: dict[str, list[Analysis]] = defaultdict(list)
        for line in (data / "verbs.tsv").read_text("utf-8").splitlines():
            if not line or line[0] == "#":
                continue
            row = (line.split("\t") + [""] * 5)[:5]
            self.table.append(tuple(row))          # type: ignore[arg-type]
            self._add_verb(*row)
        self._add_tehrani()
        self.preverbs: list[tuple[str, str, dict[str, set[str]]]] = []
        for line in (data / "preverbs.tsv").read_text("utf-8").splitlines():
            if not line or line[0] == "#":
                continue
            let, ph, verbs = line.split("\t")
            allowed: dict[str, set[str]] = defaultdict(set)
            for item in verbs.split():
                if item == "*":                             # باز "again" goes with any verb
                    allowed["*"] = set()
                    continue
                a, b = item.split(":")
                allowed[a + "ن"].add(b)
            self.preverbs.append((let, ph, dict(allowed)))
        rows: dict[str, int] = defaultdict(int)
        for let, *_ in self.table:
            rows[let + "ن"] += 1
        self.homographs = {lemma for lemma, n in rows.items() if n > 1}      # کشتن koStan, keStan
        self._pres_of: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for let, ph, plet, pph, _ in self.table:
            for a in ph.split("/"):
                for b in pph.split("/"):
                    self._pres_of[let + "ن"].add((a, b))

    # ---------------------------------------------------------------- tables
    def _add(self, st: Stem, groups: str = "bare mi bn") -> None:
        for g in groups.split():
            for let, ph, reg in _placed(st.letters, st.phones, g):
                self.stems[g][let].append((st, ph, reg))

    def _add_verb(self, let: str, ph: str, plet: str, pph: str, flags: str) -> None:
        lemma = let + "ن"
        weight, reg, intrans = 3.0, "", False
        for f in flags.split():
            if f == "i":
                intrans = True
            elif f == "l":
                reg = LITERARY
                weight = min(weight, 0.5)
            elif f.startswith("n="):
                weight = float(f[2:])
        self.lemmas[lemma] = self.lemmas.get(lemma, 0.0) + weight
        for i, p in enumerate(ph.split("/")):
            w, r = (weight, reg) if i == 0 else (weight * 0.05, LITERARY)
            self._add(Stem(let, p, lemma, True, w, r, intrans))
            self._nominals(let, p, lemma, w, r)
            if let.endswith("اند") and p.endswith("And"):
                old = Stem(let[:-1] + "ید", p[:-1] + "id", lemma, True, w * 0.03, "formal", intrans)      # گردانید
                self._add(old)
                self._nominals(old.letters, old.phones, lemma, w * 0.03, "formal")
                if i == 0:                                       # «رسوند» is resund; rasAnd has no spoken form
                    said = _before_un(let[:-3], p[:-3]) + "وند"
                    self._add(Stem(said, p[:-3] + "und", lemma, True, w * 0.3, COLLOQUIAL, intrans))
                    self._nominals(said, p[:-3] + "und", lemma, w * 0.3, COLLOQUIAL)
        for i, p in enumerate(pph.split("/")):
            w, r = (weight, reg) if i == 0 else (weight * 0.05, LITERARY)
            end = "glide" if p[-1] in "Au" else ""
            self._add(Stem(plet, p, lemma, False, w, r, intrans, end))
            if i == 0 and p.endswith("An") and plet.endswith("ان"):
                self._add(Stem(_before_un(plet[:-2], p[:-2]) + "ون", p[:-2] + "un", lemma, False, w * 0.4, COLLOQUIAL, intrans))
            part = plet + ("ینده" if end else "نده")
            bare = "?" + p if _vowel_first(p) else p
            self._nominal[part].append(Analysis(bare + ("yande" if end else "ande"), "NOUN", lemma,
                                                {"VerbForm": "Part", "Tense": "Pres"}, w * 0.01, r))

    def _nominals(self, let: str, ph: str, lemma: str, w: float, r: str) -> None:
        """Infinitive and past participle: verb forms that inflect like nouns and adjectives."""
        for g, pre, pph, feats, k in (("bare", "", "", {}, 1.0), ("bn", "ن", "na", {"Polarity": "Neg"}, 0.08)):
            for l2, p2, r2 in _placed(let, ph, g):
                reg = r or r2
                self._nominal[pre + l2 + "ن"].append(
                    Analysis(pph + p2 + "an", "NOUN", lemma, {"VerbForm": "Inf"} | feats, w * 0.25 * k, reg))
                self._nominal[pre + l2 + "ه"].append(
                    Analysis(pph + p2 + "e", "VERB", lemma, {"VerbForm": "Part", "Tense": "Past"} | feats, w * 0.3 * k, reg))

    def _add_tehrani(self) -> None:
        for kind, let, ph, lemma, groups in _TEHRANI:
            w = self.lemmas.get(lemma, 1.0) * 0.4
            self._add(Stem(let, ph, lemma, kind == "past", w, COLLOQUIAL), groups)
            if kind == "past" and "bare" in groups:
                self._nominals(let, ph, lemma, w, COLLOQUIAL)
        am, av, xa = (self.lemmas.get(x, 1.0) * 0.4 for x in ("آمدن", "آوردن", "خواستن"))
        def put(group: str, let: str, ph: str, st: Stem) -> None:
            self.stems[group][let].append((st, ph, COLLOQUIAL))
        come = Stem("آ", "A", "آمدن", False, am, COLLOQUIAL, True, "bare")
        for let in ("ا", "آ", "یا"):
            put("mi", let, "yA", come)
        put("bn", "یا", "yA", come)
        want = Stem("خوا", "xA", "خواستن", False, xa, COLLOQUIAL, False, "bare")
        put("mi", "خوا", "xA", want)
        put("bn", "خوا", "xA", want)
        bring = Stem("آر", "Ar", "آوردن", False, av, COLLOQUIAL)
        for let in ("آر", "ار", "یار"):
            put("mi", let, "yAr", bring)
        put("bn", "یار", "yAr", bring)
        came = Stem("اومد", "umad", "آمدن", True, am, COLLOQUIAL, True)
        put("bare", "اومد", "?umad", came)
        for let in ("اومد", "ومد", "یومد"):
            put("mi", let, "yumad", came)
        put("bn", "یومد", "yumad", came)
        for pre, l2, p2, k in (("", "اومد", "?umad", 1.0), ("ن", "یومد", "nayumad", 0.1)):
            self._nominal[pre + l2 + "ن"].append(Analysis(p2 + "an", "NOUN", "آمدن", {"VerbForm": "Inf"}, am * 0.2 * k, COLLOQUIAL))
            self._nominal[pre + l2 + "ه"].append(Analysis(p2 + "e", "VERB", "آمدن", {"VerbForm": "Part", "Tense": "Past"},
                                                          am * 0.2 * k, COLLOQUIAL))
        brought = Stem("آورد", "Avord", "آوردن", True, av * 0.4, COLLOQUIAL)
        for let, ph, reg in _placed("آورد", "Avord", "bare") + [("اورد", "?Avord", COLLOQUIAL)]:
            self.stems["bare"][let].append((brought, ph, COLLOQUIAL))
        for let in ("آورد", "اورد"):
            put("mi", let, "yAvord", brought)
        put("bn", "یاورد", "yAvord", brought)

    # ---------------------------------------------------------------- analysis
    def nominal(self, letters: str) -> list[Analysis]:
        """Infinitives and participles written exactly so (no ZWNJ)."""
        out = list(self._nominal.get(letters, ()))
        for let, ph, allowed in self.preverbs:
            if letters.startswith(let) and len(letters) > len(let) + 2:
                for a in self._nominal.get(letters[len(let):], ()):
                    if a.lemma in allowed and a.register != COLLOQUIAL:
                        out.append(Analysis(_join(ph, a.phones), a.pos, let + a.lemma, a.feats, a.weight * 0.03, a.register))
        return out

    def analyse(self, word: str) -> list[Analysis]:
        s, cuts = _squeeze(word)
        out: list[Analysis] = []
        self._cut(s, 0, cuts, "", None, out)
        for let, ph, allowed in self.preverbs:
            if s.startswith(let) and len(s) > len(let) + 1:
                self._cut(s, len(let), cuts, ph, (let, allowed), out)
        for a in self.nominal(s):
            if not cuts or (len(cuts) == 1 and next(iter(cuts)) in [len(p[0]) for p in self.preverbs]):
                out.append(a)
        return out

    def _cut(self, s: str, at: int, cuts: frozenset[int], pre_ph: str, preverb, out: list[Analysis]) -> None:
        for let, pph, group, feats, wpast, wpres, preg in _PREFIXES:
            if not s.startswith(let, at) or (preverb and let in ("ب", "م", "همی")):
                continue
            i0 = at + len(let)
            table = self.stems[group]
            for j in range(i0 + 1, len(s) + 1):
                hits = table.get(s[i0:j])
                if not hits:
                    continue
                borders = {at, i0, j}
                for st, sph, sreg in hits:
                    if preverb and not self._allowed(st, preverb[1]):
                        continue
                    reg = preg or sreg or st.register
                    self._finish(s, j, cuts, borders, st, sph, reg, let, pph, feats,
                                 wpast if st.past else wpres, pre_ph, preverb, out)
                    if let == "ن" and sph[0] == "y" and st.past:      # نیامد: nayAmad, less often niyAmad
                        self._finish(s, j, cuts, borders, st, sph, reg, let, "ni", feats, wpast * 0.1, pre_ph, preverb, out)

    def _allowed(self, st: Stem, allowed: dict[str, set[str]]) -> bool:
        pasts = allowed.get(st.lemma)
        if pasts is None:
            return "*" in allowed
        if st.past:
            return st.phones in pasts or st.register in (COLLOQUIAL, "formal")
        return st.register == COLLOQUIAL or any((p, st.phones) in self._pres_of[st.lemma] for p in pasts)

    def pasts_of(self, lemma: str) -> list[tuple[str, str]]:
        """(past stem, present stem) of an infinitive written `lemma`."""
        return sorted(self._pres_of.get(lemma, ()))

    def _finish(self, s, j, cuts, borders, st: Stem, sph, reg, pre, pph, feats, wt, pre_ph, preverb, out) -> None:
        rest = s[j:]
        base = st.weight * wt * ((0.03 if st.lemma in preverb[1] else 0.0005) if preverb else 1.0)
        lemma = (preverb[0] if preverb else "") + st.lemma

        def emit(ph: str, end: End, extra: dict[str, str], w: float, r: str = "") -> None:
            inner = {j + c for c in end.cuts}
            if not cuts <= (borders | inner) or (end.need >= 0 and j + end.need not in cuts):
                return
            if w * end.weight <= 0:
                return
            f = {"VerbForm": "Fin", **feats, **extra, **dict(end.feats)}
            f.setdefault("Polarity", "Pos")
            if preverb:
                ph = _join(pre_ph, ph)
            out.append(Analysis(ph, "VERB", lemma, f, w * end.weight, end.register or r or reg))

        if st.past:
            for end in PAST_END.get(rest, ()):
                if st.intrans and any(k == "Clitic" for k, _ in end.feats) and end.feats[2][1] != "3Sing":
                    continue
                emit(_attach(pph, sph, pre) + end.phones, end, {"Tense": "Past", "Mood": "Ind"}, base)
            if rest == "ه" and pre in ("می", "نمی"):          # می‌خواسته (است)
                emit(_attach(pph, sph, pre) + "e", End("e", _person("3S"), 0.02), {"Tense": "Past", "Aspect": "Perf", "Mood": "Ind"}, base)
            if rest[:1] == "ه" and len(rest) > 1 and pre in ("", "می", "ن", "نمی", "همی"):   # رفته‌ام، نرفته‌اند
                for end in PERF_END.get(rest[1:], ()):
                    ph = _attach(pph, sph, pre) + "e"
                    ph = ph[:-1] + end.phones[1:] if end.phones[0] == "<" else ph + end.phones
                    e2 = End(ph, end.feats, end.weight, end.register, (1,))
                    joined = rest[1:] == "ای" and j + 1 not in cuts      # «برآوردهای» is rather برآورد + های
                    emit(ph, e2, {"Tense": "Past", "Aspect": "Perf", "Mood": "Ind"}, base * (0.01 if joined else 0.3))
            return
        mood = {"": "Ind", "می": "Ind", "نمی": "Ind", "همی": "Ind"}.get(pre, "Sub")
        for end in PRES_END[st.vowel_end].get(rest, ()):
            if pre == "م" or (pre == "" and st.register == COLLOQUIAL and st.vowel_end == "bare"):
                continue
            if st.intrans and any(k == "Clitic" for k, _ in end.feats):
                continue
            w = base * (6.0 if preverb and pre == "" else 1.0)
            person = dict(end.feats)
            if rest == "د" and len(sph) == 1:
                continue                                        # Tehrani «بره», never «*بِرَد»
            if rest == "د" and st.register == COLLOQUIAL and sph.endswith("un"):
                w *= 0.03                                       # «می‌خوند» is mixund, he used to read; he reads is «می‌خونه»
            for bph, breg, bw in self._be(pph, pre, st, False):
                emit(_attach(bph, sph, pre) + end.phones, end, {"Tense": "Pres", "Mood": mood}, w * bw, breg)
                if sph == "Senav" and pre:                      # beSnavam, miSnavam
                    emit(bph + "Snav" + end.phones, end, {"Tense": "Pres", "Mood": mood}, w * bw * 0.4, breg)
            if pre in ("ب", "ن") and person["Person"] == "2" and person["Number"] == "Plur" and "Clitic" not in person:
                continue                     # بروید: the imperative and the subjunctive sound alike
        if pre in ("می", "نمی", "همی") or (st.vowel_end == "bare" and pre != "ب" and pre != "ن"):
            return
        if rest == "ی" and st.vowel_end == "glide":
            emit(_attach(pph, sph, pre) + "y", End("", _IMP, 0.002, LITERARY), {}, base)
        for end in IMP_END.get(rest, ()):
            if st.intrans and rest:
                continue
            w = base * (0.25 if pre == "" and not preverb else 1.0)
            for tail, treg, tw in _imperative(sph, bool(rest)):
                for bph, breg, bw in self._be(pph, pre, st, True):
                    emit(_attach(bph, tail, pre) + end.phones, end, {}, w * bw * tw, treg or breg)

    @staticmethod
    def _be(pph: str, pre: str, st: Stem, imperative: bool) -> list[tuple[str, str, float]]:
        """be- is bo- in Tehrani before a stem with /o/, and the standard for a few common imperatives."""
        if pre != "ب" or _vowel_first(st.phones):
            return [(pph, "", 1.0)]
        first = next((c for c in st.phones if c in "aeoAiu"), "")
        if imperative and st.phones in _BO:
            return [("bo", "", 1.0), ("be", LITERARY, 0.08)]
        if first == "o":
            return [("be", "", 1.0), ("bo", COLLOQUIAL, 0.9 if st.phones == "xor" else 0.25)]
        return [("be", "", 1.0)]


def _imperative(sph: str, clitic: bool) -> list[tuple[str, str, float]]:
    if clitic:
        return [(sph, "", 1.0)]
    if sph == "Senav":                                          # بشنو beSno
        return [("Sno", "", 1.0), ("Seno", "", 0.3), ("Snow", LITERARY, 0.05)]
    if sph.endswith("av") and len(sph) > 2:                     # rav > ro, Sav > So
        return [(sph[:-2] + "o", "", 1.0), (sph[:-2] + "ow", LITERARY, 0.05)]
    if sph == "dah":
        return [("de", "", 1.0), ("deh", LITERARY, 0.3)]
    if sph in ("jah", "nah", "rah"):
        return [(sph[0] + "eh", "", 1.0)]
    if len(sph) > 1 and sph[-1] == "y" and sph[-2] not in "aeoAiu":
        return [(sph[:-1] + "i", "", 1.0)]
    if sph.endswith("iy"):
        return [(sph[:-1], "", 1.0)]
    return [(sph, "", 1.0)]


def _attach(prefix: str, stem: str, letters: str) -> str:
    """mi+yAmad, bi+yA (be- before a glide), na+yAmad."""
    if stem[:1] == "y" and prefix in ("be", "bo"):
        return "bi" + stem
    return prefix + stem


def _join(preverb: str, phones: str) -> str:
    if phones[:1] == "?" and preverb[-1] not in "aeoAiu":
        return preverb + phones[1:]
    return preverb + phones


def _squeeze(word: str) -> tuple[str, frozenset[int]]:
    """The word without its ZWNJs, and where they stood."""
    if ZWNJ not in word:
        return word, frozenset()
    out: list[str] = []
    cuts: set[int] = set()
    for c in word:
        if c == ZWNJ:
            cuts.add(len(out))
        else:
            out.append(c)
    return "".join(out), frozenset(cuts)
