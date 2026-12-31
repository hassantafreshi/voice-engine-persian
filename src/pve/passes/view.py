"""What the passes see of a sentence: the spoken words, their competing sounds and a coarse word class.

`View` leaves out punctuation (it becomes the `gap` after a word) and groups the readings of a word that sound
the same: a pass that weighs pronunciations weighs `Sound`s, a pass that weighs grammar weighs readings.
Nothing here is written back to the IR. Training and run time share this module, so a feature means the same
in both.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from ..ir import Kind, Reading, Sentence, Word
from ..phonemes import VOWELS, canonical

DATA = Path(__file__).resolve().parents[1] / "data"
ZWNJ = "\u200c"
SILENT = (Kind.PUNCT, Kind.SYMBOL)
_PAUSE = {"،": ",", ",": ",", "؛": ";", ";": ";", ":": ":", "…": "…", "-": "-", "–": "-", "—": "-", "/": "/",
          "«": "«", "»": "»", '"': '"', "“": "«", "”": "»", "(": "(", ")": ")", "[": "(", "]": ")"}
_TAG = {"NOUN": "N", "ADJ": "A", "PROPN": "E", "PRON": "R", "ADP": "P", "CCONJ": "K", "SCONJ": "S", "DET": "D", "NUM": "M",
        "ADV": "B", "PART": "I", "INTJ": "I", "AUX": "C", "VERB": "W", "": "X"}
_PERSON = {("1", "Sing"): "1s", ("2", "Sing"): "2s", ("3", "Sing"): "3s", ("1", "Plur"): "1p", ("2", "Plur"): "2p", ("3", "Plur"): "3p"}
_GLIDE = re.compile(f"iy*(?=[{VOWELS}])")                         # the glide between i and a vowel is always heard
COPULA = frozenset(["است", "نیست", "بود", "نبود", "هست", "هستند", "نیستند", "بودند", "باشد", "باشند", "هستم", "هستی", "هستیم", "هستید", "ام", "ای", "ایم", "اید", "اند"])


@lru_cache(maxsize=200_000)
def loose(phones: str) -> str:
    """Two readings with the same `loose` form are one sound: no glottal stop, no doubling, ow = o, iyya = iya = ia."""
    return _GLIDE.sub("iy", canonical(phones).replace("?", "").replace("ow", "o"))


@lru_cache(maxsize=200_000)
def strict(phones: str) -> str:
    return _GLIDE.sub("iy", phones.replace("?", "").replace("ow", "o"))


@dataclass(slots=True)
class Sound:
    key: str
    readings: list[int]                      # indices into Word.readings
    lex: float                               # log share of the sound among all uses of the spelling
    also: set[str] = field(default_factory=set)   # free variants, loose: «نمونه» nemune is said namune too


@dataclass(slots=True)
class Token:
    word: Word
    at: int                                  # index in Sentence.words
    form: str
    stem: str                                # lemma of a verb, else the part before the first ZWNJ
    cls: str                                 # word class by the lexicon, e.g. "N", "V", "N/A"
    person: str                              # "3s" ... when it is most likely a finite verb
    gap: str                                 # the mark between this word and the next, "" = none, "." = the end
    before: str = ""                         # the mark before this word, "^" = the start
    sounds: list[Sound] = field(default_factory=list)
    verb: str = ""                           # infinitive of the verb that `person` belongs to: رفتن for «برم», whose lemma is «برم»

    @property
    def ambiguous(self) -> bool:
        return len(self.sounds) > 1


def is_stem(r: Reading) -> bool:
    """A bare present stem: فروش، ساز، نویس، شناس. The lexicon calls it an imperative, but today's
    imperative is said with be-; alone it is the second half of a compound (آهنگ ساز) or a noun (قیمت فروش). The few that
    are still imperatives (گوش کن، ساکت شو) are listed in data/grammar.tsv."""
    if r.pos != "VERB" or r.feats.get("Mood", "Imp") != "Imp" or r.feats.get("VerbForm", "Fin") != "Fin":
        return False
    return r.phones.removeprefix("?") in _stems()


def is_finite(r: Reading) -> bool:
    if is_stem(r):
        return False
    return r.feats.get("VerbForm") == "Fin" or (r.pos == "VERB" and "VerbForm" not in r.feats)


def person_of(r: Reading) -> str:
    return _PERSON.get((r.feats.get("Person", ""), r.feats.get("Number", "")), "") if is_finite(r) else ""


def tag_of(r: Reading) -> str:
    """One letter for the class of a reading; V finite verb, C copula or auxiliary."""
    if r.pos in ("VERB", "AUX"):
        if r.lemma in ("بودن", "استن") or r.pos == "AUX":
            return "C"
        return "V" if is_finite(r) else "A" if r.feats.get("VerbForm") == "Part" else "N"
    return _TAG.get(r.pos, "X")


def infinitive(r: Reading) -> str:
    """The infinitive of a verb form. The lexicon files the most frequent colloquial forms and imperatives under themselves
    («کنه», «بده», «برم»); the list `infinitive` of data/grammar.tsv says of which verb they are."""
    return r.lemma if r.lemma.endswith(("دن", "تن")) else _infinitives().get(r.phones.removeprefix("?"), r.lemma)


def is_spoken(r: Reading) -> bool:
    """One of those colloquial forms, whatever lemma the lexicon gives it."""
    return r.phones.removeprefix("?") in _infinitives()


def main_phones(r: Reading) -> str:
    """The phones that stand for the reading: its own, or those of the reading it is a free variant of."""
    return r.feats.get("VariantOf") or r.phones


def group_sounds(word: Word) -> list[Sound]:
    """The live readings grouped by sound, most frequent first.

    A doubled consonant does not make another sound («فن» fan / fann: at the end of a word it is only heard before a
    vowel, and the choice inside a sound is made by the score) unless two words are told apart by one inside them:
    the lexicon gives both a sense («بنا» banA building / bannA mason), one is a finite verb, or the stem is in the
    list `doubled` of data/grammar.tsv («سری‌ها» serihA / serrihA). A free variant (`VariantOf`: namune beside nemune)
    belongs to the sound of the main reading."""
    live = [(i, r) for i, r in enumerate(word.readings) if not r.pruned_by]
    if any(r.hard for _, r in live):
        live = [(i, r) for i, r in live if r.hard]
    forms: dict[str, dict[str, float]] = {}                      # loose form -> strict forms with a sense -> share
    for _, r in live:
        if r.sense or r.hard or person_of(r) or r.lemma in _doubled() or word.norm.split(ZWNJ, 1)[0] in _doubled():
            main = main_phones(r)
            d = forms.setdefault(loose(main), {})
            k = _single_end(strict(main))
            d[k] = max(d.get(k, -99.0), r.scores.get("lex", 0.0))
    out: dict[str, Sound] = {}
    for i, r in live:
        main = main_phones(r)
        k = loose(main)
        apart = forms.get(k, ())
        if len(apart) > 1:
            own = _single_end(strict(main))
            k = own if own in apart else max(apart, key=apart.__getitem__)
        p = r.scores.get("lex", 0.0)
        s = out.get(k)
        if s is None:
            s = out[k] = Sound(k, [i], p)
        else:
            s.readings.append(i)
            s.lex = _logadd(s.lex, p)
        if main is not r.phones:
            s.also.add(loose(r.phones))
    return sorted(out.values(), key=lambda s: -s.lex)


@lru_cache(maxsize=1)
def _doubled() -> frozenset[str]:
    lines = (DATA / "grammar.tsv").read_text("utf-8").splitlines()
    return frozenset(w for line in lines if line.startswith("doubled\t") for w in line.split("\t")[1].split())


@lru_cache(maxsize=1)
def _infinitives() -> dict[str, str]:
    lines = (DATA / "grammar.tsv").read_text("utf-8").splitlines()
    rows = (item.partition(":") for line in lines if line.startswith("infinitive\t") for item in line.split("\t")[1].split())
    return {phones: verb for verb, _, forms in rows for phones in forms.split(",")}


@lru_cache(maxsize=1)
def _stems() -> frozenset[str]:
    """Present stems of the simple verbs, in phones, without those that are imperatives by themselves."""
    out: set[str] = set()
    for line in (DATA / "verbs.tsv").read_text("utf-8").splitlines():
        f = line.split("\t")
        if len(f) > 3 and line[0] != "#":
            out.update(f[3].split("/"))
    lines = (DATA / "grammar.tsv").read_text("utf-8").splitlines()
    return frozenset(out).difference(*(line.split("\t")[1].split() for line in lines if line.startswith("bare_imperative\t")))


def _single_end(phones: str) -> str:
    return phones[:-1] if len(phones) > 2 and phones[-1] == phones[-2] else phones


def sound_of(word_sounds: list[Sound], phones: str) -> int:
    """Index of the sound that these phones stand for, -1 when the word has none such."""
    keys = [s.key for s in word_sounds]
    for k in (_single_end(strict(phones)), loose(phones)):
        if k in keys:
            return keys.index(k)
    sound = loose(phones)
    return next((j for j, k in enumerate(keys) if loose(k) == sound), next((j for j, s in enumerate(word_sounds) if sound in s.also), -1))


def same_sound(t: Token, r: Reading, phones: str) -> bool:
    """Does reading r of word t say these phones?"""
    k = sound_of(t.sounds, phones)
    return any(t.word.readings[j] is r for j in t.sounds[k].readings) if k >= 0 else loose(r.phones) == loose(phones)


def _logadd(a: float, b: float) -> float:
    hi, lo = (a, b) if a > b else (b, a)
    return hi + math.log1p(math.exp(lo - hi))


def class_of(word: Word) -> tuple[str, str, str]:
    """(class, lemma of the verb it most likely is, person). The class names up to two likely tags."""
    if word.kind is Kind.LATIN:
        return "L", "", ""
    if word.kind is Kind.NUMBER:
        return "M", "", ""
    if word.norm in COPULA:
        r = next((r for r in word.readings if person_of(r)), None)
        return "C", "بودن", person_of(r) if r else "3s"
    mass: dict[str, float] = {}
    verb: Reading | None = None
    for r in word.live:
        p = math.exp(r.scores.get("lex", 0.0))
        t = tag_of(r)
        mass[t] = mass.get(t, 0.0) + p
        if t in "VC" and verb is None and p > 0.05:
            verb = r
    if not mass:
        return "X", "", ""
    top = sorted(mass.items(), key=lambda x: (-x[1], x[0]))
    cls = "/".join(t for t, p in top[:2] if p > 0.08 or t == top[0][0])
    return cls, verb.lemma if verb else "", person_of(verb) if verb else ""


class View:
    """The spoken words of one sentence."""

    __slots__ = ("sentence", "tokens")

    def __init__(self, sentence: Sentence):
        self.sentence = sentence
        self.tokens: list[Token] = []
        gap = "^"
        for i, w in enumerate(sentence.words):
            if w.kind in SILENT or not w.readings:
                mark = _PAUSE.get(w.norm[:1], "")
                if w.kind in SILENT and mark:
                    if self.tokens and self.tokens[-1].at < i and self.tokens[-1].gap == "":
                        self.tokens[-1].gap = mark
                    gap = mark if gap != "^" else "^"
                continue
            form = w.norm
            cls, lemma, person = class_of(w)
            stem = lemma or form.split(ZWNJ, 1)[0]
            verb = infinitive(next(r for r in w.live if person_of(r) == person and r.lemma == lemma)) if person and lemma != "بودن" else lemma
            self.tokens.append(Token(w, i, form, stem, cls, person, "", gap, group_sounds(w), verb))
            gap = ""
        if self.tokens:
            self.tokens[-1].gap = "."

    def __len__(self) -> int:
        return len(self.tokens)
