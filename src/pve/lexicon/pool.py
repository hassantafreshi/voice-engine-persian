"""Evidence from many sources for the readings of ONE spelling, merged into candidates.

Two sources mean the same reading when `loose` agrees: free variation (doubled consonants, glottal stops,
ey/ei) is folded. A doubled consonant does tell some words apart: «بنا» banA / bannA, «سری» seri / serri.
Such a pair stays apart when ONE source lists both, for a careful source has two entries only for two words.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from ..phonemes import canonical
from .verbs import LITERARY, Analysis

# Which source's way of writing the phones is kept when several agree (gemination, glottal stops).
PREFER = {"curated": 1e6, "wiktionary": 10.0, "sokhan": 10.0, "aryanpour": 10.0, "cc0": 5.0, "morph": 400.0,
          "moein": 1.0, "dehkhoda": 0.5, "names": 1.0, "geonames": 0.5}
NAMES = {"geonames", "names"}
HEADWORDS = {"curated", "wiktionary", "moein", "dehkhoda", "sokhan", "aryanpour"}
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
    groups: set[str] = field(default_factory=set)
    sources: dict[str, None] = field(default_factory=dict)
    registers: dict[str, float] = field(default_factory=dict)
    sense: str = ""
    lemma: str = ""
    feats: dict[str, str] = field(default_factory=dict)
    feats_w: float = -1.0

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


class Pool:
    def __init__(self) -> None:
        self.cands: dict[tuple[str, str], Cand] = {}      # (key of the sound, kind of form) -> candidate
        self._pairs: dict[str, list[str]] = {}             # loose key -> strict keys that must stay apart
        self._ow: dict[str, str] = {}                      # key with ow written o -> key of a trusted source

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

    def key(self, phones: str) -> str:
        k = loose(phones)
        pair = self._pairs.get(k)
        if pair:
            s = strict(phones)
            return s if s in pair else pair[0]
        return k

    def add(self, phones: str, pos: str, weight: float, group: str, source: str, register: str = "",
            feats: dict[str, str] | None = None) -> Cand:
        feats = feats or {}
        key = self.key(phones)
        if group in ("curated", "wiktionary", "sokhan", "aryanpour"):
            if "ow" in key:
                self._ow.setdefault(key.replace("ow", "o"), key)
        elif "o" in key and "ow" not in key and (key, "") not in self.cands:
            key = self._ow.get(key, key)                    # the corpus writes "homa" for howme: the same word
        kind = "|".join(feats.get(k, "") for k in FINITE) if is_finite(feats) else "Ezafe" if feats.get("Ezafe") else ""
        c = self.cands.setdefault((key, kind), Cand())
        w = max(weight, 0.01)
        c.phones[phones] = c.phones.get(phones, 0.0) + PREFER.get(group, 1.0) * w
        by_hand = 1e6 if group == "curated" else 1.0
        if pos and group not in NAMES:
            c.pos[pos] = c.pos.get(pos, 0.0) + w * by_hand
        c.registers[register] = c.registers.get(register, 0.0) + w * by_hand
        c.weight += weight
        if group == "morph":
            c.morph += weight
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
            old = self.cands.get((self.key(a.phones), ""))
            own = joined and a.source == "morph:noun" and old is not None and old.groups & HEADWORDS
            c = self.add(a.phones, a.pos, a.weight, "morph", a.source, a.register, None if own else a.feats)
            if not own and a.weight >= c.feats_w:
                c.lemma = a.lemma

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
            if kind or listed <= 0 or c.share or (c.pos.keys() - {"VERB", "PROPN"} and not c.morph):
                continue
            forms = [f for (k, kd), f in self.cands.items() if k == key and kd not in ("", "Ezafe")]
            total = c.morph + sum(f.morph for f in forms)
            if not forms or total <= 0:
                continue
            for f in forms:
                if len(sounds) < 2:
                    f.weight += listed * f.morph / total
                    f.groups |= c.groups - {"morph"}
                f.sources = dict.fromkeys((*f.sources, *(s for s in c.sources if s.startswith("lex:"))))
                for ph, w in c.phones.items():
                    f.phones[ph] = f.phones.get(ph, 0.0) + w
            if c.morph:
                c.weight = c.morph + listed * c.morph / total
            else:
                del self.cands[key, kind]
