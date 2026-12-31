"""Evidence from many sources for the readings of ONE spelling, merged into candidates.

Two sources mean the same reading when `loose` agrees: free variation (doubled consonants, glottal stops,
ey/ei) is folded. A doubled consonant does tell some words apart: «بنا» banA / bannA, «سری» seri / serri.
Such a pair stays apart when ONE source lists both, for a careful source has two entries only for two words.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from ..phonemes import canonical
from .verbs import COLLOQUIAL, LITERARY, Analysis

# Which source's way of writing the phones is kept when several agree (gemination, glottal stops).
PREFER = {"curated": 1e6, "own": 50.0, "form": 50.0, "wiktionary": 10.0, "sokhan": 10.0, "aryanpour": 10.0, "cc0": 5.0, "morph": 400.0,
          "moein": 1.0, "dehkhoda": 0.5, "names": 1.0, "geonames": 0.5}
NAMES = {"geonames", "names"}
WEAK = {"moein", "dehkhoda"}             # they list «سختی» without a word class: that says nothing against "a hard one"
_CLASS_TRUST = {"curated": 1e8, "own": 1e6, "form": 1e6, "wiktionary": 1e3, "sokhan": 1e3, "aryanpour": 1e3}     # of the word class it gives
HEADWORDS = {"curated", "own", "wiktionary", "moein", "dehkhoda", "sokhan", "aryanpour"}
PREVERBS = ("باز", "فرا", "وا", "بر", "در", "فرو", "ور", "داده")
FINITE = ("Person", "Number", "Tense", "Aspect", "Mood", "Polarity", "Clitic", "CliticRole")


def _plain(phones: str) -> str:
    """Differences that never tell two words apart: iyya / iya, final iy / i, n said as m before b and p."""
    if phones.endswith("iy"):
        phones = phones[:-1]
    return phones.replace("iyy", "iy").replace("nb", "mb").replace("np", "mp")


def loose(phones: str) -> str:
    """Canonical form without any glottal stop: equal for two ways of saying one word. After a long vowel /i/
    has either onset, or none: jAyi, jA?i."""
    return canonical(_plain(phones)).replace("?", "").replace("ei", "ey").replace("Ayi", "Ai").replace("uyi", "ui")


def strict(phones: str) -> str:
    """Like `loose`, but doubled consonants count."""
    return _plain(phones).replace("?", "")


def is_finite(feats: dict[str, str]) -> bool:
    return feats.get("VerbForm") == "Fin"


@dataclass(slots=True)
class Cand:
    phones: dict[str, float] = field(default_factory=dict)
    pos: dict[str, float] = field(default_factory=dict)
    weight: float = 0.0
    morph: float = 0.0                       # the part of the weight that the morphology gave
    share: float = 0.0                       # given by hand, in percent
    top: float = 0.0                         # the largest of the shares given by hand: its meaning is shown
    groups: set[str] = field(default_factory=set)
    listed_as: set[str] = field(default_factory=set)      # the word classes that a dictionary gives it
    sources: dict[str, None] = field(default_factory=dict)
    registers: dict[str, float] = field(default_factory=dict)
    sense: str = ""
    explained: bool = False                  # has a hand-written meaning, so it is a word and no form of another one
    lemma: str = ""
    usual: float = 0.0                       # how common the project's own dictionary thinks it is, in its weights
    count: float = 0.0                       # occurrences in the corpus
    variant_of: str = ""                     # another way to say that reading, no other word
    liaison: bool = False                    # loses its glottal stop after a word: «(حجت) الاسلام»
    feats: dict[str, str] = field(default_factory=dict)
    feats_w: float = -1.0
    cut: dict[str, float] = field(default_factory=dict)      # from the likeliest analysis that cuts the word into two
    cut_w: float = -1.0
    built: Analysis | None = None            # the likeliest stem with an ending that sounds so
    copula: Analysis | None = None           # the word as "it is …" («آبه», «کتابه»), where that is likely enough

    @property
    def best_phones(self) -> str:
        return max(self.phones, key=self.phones.__getitem__)

    @property
    def best_pos(self) -> str:
        """A place or a person of that name says little about the word itself, unless nothing else is known."""
        if self.pos:
            return max(self.pos, key=self.pos.__getitem__)
        return "PROPN" if self.groups <= NAMES else ""

    @property
    def register(self) -> str:
        return max(self.registers, key=self.registers.__getitem__) if self.registers else ""


def _bare(c: Cand) -> bool:
    """A command without be-, «شکاف», and a present without mi- that has a preverb, «واگذاری», are nouns nine times in ten."""
    f = c.feats
    if f.get("Mood") == "Imp" and f.get("Polarity") != "Neg":
        return c.morph < 3
    return (f.get("Tense"), f.get("Mood"), f.get("Person"), f.get("Number")) == ("Pres", "Ind", "2", "Sing") and c.lemma.startswith(PREVERBS)


class Pool:
    def __init__(self) -> None:
        self.cands: dict[tuple[str, str], Cand] = {}      # (key of the sound, kind of form) -> candidate
        self._pairs: dict[str, list[str]] = {}             # loose key -> strict keys that must stay apart
        self._ow: dict[str, str] = {}                      # key with ow written o -> key of a trusted source
        self.judged = 0.0                                  # weight of the own dictionary's opinion about the shares
        self._denied: list[str] = []

    def __iter__(self):
        return iter(self.cands.values())

    def __bool__(self) -> bool:
        return bool(self.cands)

    def contrast(self, readings: Iterable[str]) -> None:
        """Declare the readings of one source, best first: those that differ in a doubled consonant only are two words."""
        by: dict[str, dict[str, str]] = {}
        for p in readings:
            by.setdefault(loose(p), {}).setdefault(strict(p), p)
        for k, s in by.items():
            if len(s) > 1 and k not in self._pairs:
                self._pairs[k] = list(s)
                phones = list(s.values())
                for (key, kind), c in list(self.cands.items()):       # filed before the contrast was known
                    if key == k:
                        del self.cands[key, kind]
                        if c.groups <= {"cc0", *NAMES}:                       # these are careless with double consonants
                            c.phones = {phones[0]: 0.01}
                        self.cands[self.key(c.best_phones), kind] = c

    def splits(self, phones: str) -> bool:
        """Is the sound one of two that only a doubled consonant tells apart?"""
        return loose(phones) in self._pairs

    def deny(self, phones: str) -> None:
        """A reviewer says that nobody reads the word so."""
        self._denied.append(phones)

    def drop_denied(self) -> None:
        """Take out what was denied, unless another reviewed source lists it."""
        gone = {self.key(p) for p in self._denied}
        for (key, kind), c in list(self.cands.items()):
            if key not in gone or c.groups & {"curated", "own", "form"} or len(self.cands) < 2:
                continue
            if "wiktionary" in c.groups:                       # two sources against one: a rarity
                c.weight *= 0.1
            else:
                del self.cands[key, kind]

    def judge(self, weights: dict[int, float]) -> dict[int, float]:
        """Mix the shares the own dictionary believes in with the evidence. `weights`: id(candidate) -> weight. Two words
        written alike: the corpus counts for more from a thousand occurrences on. Two ways to say one word: its labels only
        show what their maker preferred, so the dictionary decides."""
        believed = {id(c): c.usual for c in self}
        for c in self:                                     # «سری»: its "seri" covers serri too, which others tell apart
            if c.usual and (same := [x for x in self if not x.usual and id(x) in weights and x.groups & HEADWORDS
                                     and x.best_phones != c.best_phones and loose(x.best_phones) == loose(c.best_phones)]):
                part = sum(weights[id(x)] for x in same) + weights.get(id(c), 0.0)
                for x in (c, *same):
                    believed[id(x)] = c.usual * weights.get(id(x), 0.0) / part if part else 0.0
        for c in self:                                     # «نشست»: one entry of it means the session and "sat", told apart by hand
            if c.share and (same := [x for x in self if x is not c and is_finite(x.feats) and id(x) in weights
                                     and self.key(x.best_phones) == self.key(c.best_phones)]):
                both = (c, *same)
                part, usual = sum(weights[id(x)] for x in both), sum(believed[id(x)] for x in both)
                for x in both:
                    believed[id(x)] = usual * weights[id(x)] / part if part else 0.0
        total, all_usual = sum(weights.values()), sum(believed[i] for i in weights)
        if not self.judged or total <= 0 or all_usual <= 0:
            return weights
        n = 1000.0 * self.judged / 6.0
        mu = 0.65 if any(c.share for c in self) else n / (n + sum(c.count for c in self))
        out = {i: (1 - mu) * w + mu * total * believed[i] / all_usual for i, w in weights.items()}
        families: dict[str, list[Cand]] = {}
        linked = {self.key(c.variant_of) for c in self if c.variant_of}
        for c in self:
            if (c.usual or c.variant_of or self.key(c.best_phones) in linked and not is_finite(c.feats)) and id(c) in out:
                families.setdefault(self.key(c.variant_of or c.best_phones), []).append(c)
        for family in families.values():
            if any(c.variant_of for c in family) and (usual := sum(c.usual for c in family)):
                whole = sum(out[id(c)] for c in family)
                built = sum(c.morph for c in family)
                half = 0.5 if built and any(not c.usual for c in family) else 0.0      # «سینماست» was listed with one of the two sounds of «سینما»
                for c in family:
                    part = (1 - half) * c.usual / usual + (half * c.morph / built if half else 0.0)
                    out[id(c)] = 0.1 * out[id(c)] + 0.9 * whole * part
        return out

    def key(self, phones: str) -> str:
        k = loose(phones)
        pair = self._pairs.get(k)
        if pair:
            s = strict(phones)
            return s if s in pair else pair[0]
        return k

    def _heard(self, key: str) -> str:
        """The corpus writes "homa" for howme: the same word."""
        return self._ow.get(key, key) if "o" in key and "ow" not in key and (key, "") not in self.cands else key

    def add(self, phones: str, pos: str, weight: float, group: str, source: str, register: str = "",
            feats: dict[str, str] | None = None) -> Cand:
        feats = feats or {}
        key = self.key(phones)
        if group in ("curated", "own", "wiktionary", "sokhan", "aryanpour"):
            if "ow" in key:
                self._ow.setdefault(key.replace("ow", "o"), key)
        else:
            key = self._heard(key)
        kind = "|".join(feats.get(k, "") for k in FINITE) if is_finite(feats) else "Ezafe" if feats.get("Ezafe") else ""
        c = self.cands.setdefault((key, kind), Cand())
        w = max(weight, 0.01)
        c.phones[phones] = c.phones.get(phones, 0.0) + PREFER.get(group, 1.0) * w
        by_hand = 1.0 if pos == "VERB" and group == "wiktionary" else _CLASS_TRUST.get(group, 1.0)      # it calls infinitives verbs
        if pos and group not in NAMES:
            c.pos[pos] = c.pos.get(pos, 0.0) + w * by_hand
            if group != "morph" and group not in WEAK:           # they file «شوند» as a noun; it is "they become" all the same
                c.listed_as.add(pos)
        c.registers[register] = c.registers.get(register, 0.0) + w * by_hand
        c.weight += weight
        if group == "morph":
            c.morph += weight
        elif group == "cc0":
            c.count += weight
        c.groups.add(group)
        c.sources[source] = None
        if feats and weight > c.feats_w:
            c.feats, c.feats_w = feats, weight
        return c

    def take(self, analyses: Iterable[Analysis], joined: bool = False) -> None:
        """Add the readings the morphology generated. Two stems that differ in a doubled consonant are two words.
        `joined`: the spelling has no ZWNJ. Then a dictionary's headword stays a word of its own («باران» is not
        بار + ان), and only its frequency gains; a form that merely occurs in the corpus takes the analysis."""
        analyses = sorted(analyses, key=lambda a: -a.weight)
        nominal = [a for a in analyses if a.pos != "VERB"]
        if len(nominal) > 1:
            self.contrast(a.phones for a in nominal)
        for a in analyses:
            old = self.cands.get((self._heard(self.key(a.phones)), ""))
            own = joined and a.source == "morph:noun" and old is not None and (
                old.groups & HEADWORDS - WEAK or old.groups & WEAK and a.weight < 0.05 or old.explained
                or a.feats.get("Clitic") == "2Sing" and old.count > 10 * a.weight                       # «مراقبت» is no "your"
                or a.register == COLLOQUIAL and old.count > 100 * a.weight and a.pos not in ("PRON", "DET", "ADV"))      # «متحده» no "is united"
            # «وارون» upside down is no other way to say "are vAro", nor the name «هوگان» "the Hugs"; «پهلوانان» follows its stem
            named = own and (a.feats.get("Number") != "Plur" or old is not None and old.best_pos == "PROPN")
            c = self.add(a.phones, a.pos, a.weight, "morph", a.source, a.register, None if own else a.feats)
            if a.cut and a.weight > c.cut_w:
                c.cut, c.cut_w = a.cut, a.weight
            if a.source == "morph:noun" and (c.built is None or a.weight > c.built.weight):
                c.built = a
            if not own and a.weight >= c.feats_w:
                c.lemma = a.lemma
            if a.sense and not c.sense and (not own or a.feats.get("Number") == "Plur" or a.feats.get("Ye")):       # «بازیکنان» is listed, unexplained
                c.sense = "-i form of: " + a.sense if own and a.feats.get("Ye") else a.sense
            if "VariantOf" in a.feats and not c.variant_of and not named:
                c.variant_of = a.feats["VariantOf"]

    def classify(self, analyses: Iterable[Analysis], class_of: Callable[[Analysis], str]) -> None:
        """The corpus lists «بی‌محل» without a word class: it has the class of the formation that sounds the same."""
        for a in sorted(analyses, key=lambda a: -a.weight):
            c = self.cands.get((self._heard(self.key(a.phones)), ""))
            if c is not None and not c.pos and (pos := class_of(a)):
                c.pos[pos] = 0.01

    def spoken_is(self, analyses: Iterable[Analysis]) -> None:
        """«آبه» is a word of its own and also "it is water". A spelling keeps the second meaning beside the first
        unless the word is much more frequent than its stem lets one expect of a sentence («خانه» is no "he is a khan")."""
        for a in analyses:
            c = self.cands.get((self._heard(self.key(a.phones)), ""))
            if c is None or c.copula is not None and c.copula.weight >= a.weight:
                continue
            if c.feats.get("CliticRole") == "Cop|Def" or a.weight > max(0.05, 0.3 * (c.weight - c.morph)):
                c.copula = a

    def settle_finite(self) -> None:
        """A dictionary or the corpus says "miravad" without saying which form it is. If the generator knows the
        form, the evidence belongs to it; an infinitive that sounds like a third person (raftan) keeps its part.
        Where the generator has two verbs for the spelling (miborand / mibarand) the labels of the corpus are close to
        random, so the frequencies of the verbs decide."""
        finite = [(k, f) for (k, kind), f in self.cands.items() if kind not in ("", "Ezafe") and f.register != LITERARY]
        top = max((f.morph for _, f in finite), default=0.0)
        sounds = {k for k, f in finite if f.morph > 0.002 * top}
        for (key, kind), c in list(self.cands.items()):
            listed = c.weight - c.morph
            if kind or listed <= 0 or c.share or c.listed_as - {"VERB", "AUX", "PROPN"} or (
                    c.pos.keys() - {"VERB", "AUX", "PROPN"} and not c.morph and not c.groups <= WEAK | {"cc0", *NAMES}):
                continue
            if c.listed_as == {"PROPN"} and c.groups & {"own", "form"}:      # «جو» jo is Joe, whatever else the letters may do
                continue
            forms = [f for (k, kd), f in self.cands.items() if k == key and kd not in ("", "Ezafe")]
            total = c.morph + sum(f.morph for f in forms)
            if not forms or total <= 0:
                continue
            if not c.listed_as and "cc0" in c.groups and all(_bare(f) for f in forms):
                c.pos["NOUN"] = c.pos.get("NOUN", 0.0) + 0.01
                continue
            for f in forms:
                if len(sounds) < 2:
                    f.weight += listed * f.morph / total
                    f.groups |= c.groups - {"morph"}
                f.usual += c.usual * f.morph / total
                if c.groups & {"curated", "own", "form"}:    # else the infinitive explains it: «بود» was no "being, dasein"
                    f.sense = f.sense or c.sense
                f.variant_of = f.variant_of or c.variant_of
                f.sources = dict.fromkeys((*f.sources, *(s for s in c.sources if s.startswith("lex:"))))
                for ph, w in c.phones.items():
                    f.phones[ph] = f.phones.get(ph, 0.0) + w
            if c.morph:
                c.weight = c.morph + listed * c.morph / total
                c.usual *= c.morph / total
            else:
                del self.cands[key, kind]
