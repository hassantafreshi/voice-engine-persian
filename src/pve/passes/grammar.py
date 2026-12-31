"""Persian grammar as evidence: agreement, government, titles, numerals, light verbs, and what never links.

Two kinds of knowledge, both driven by the word lists of data/grammar.tsv and data/light_verbs.tsv:

* `annotate` fires named RULES. A rule says how much it speaks for or against a reading or an ezafe through its
  weight in `RULES`, in log-odds; the weights were fitted on development data starting from the values a
  grammarian would give, so a rule that the data does not support ends near zero. The result is
  Reading.scores["grammar"] and Word.ezafe_logit["grammar"].
* `may_link` is a CONSTRAINT: it tells `search` that no ezafe is possible between two readings. Ezafe links a
  nominal head to a modifier, so a finite verb, a conjunction or a preposition can be on neither side of it.
"""
from __future__ import annotations

import itertools
from collections.abc import Iterator
from dataclasses import replace
from functools import cached_property
from pathlib import Path

import numpy as np

from ..ir import Reading
from ..phonemes import VOWELS
from . import tense
from .linear import level
from .view import (
    ZWNJ,
    Token,
    View,
    infinitive,
    is_spoken,
    is_stem,
    person_of,
    sound_of,
    tag_of,
)

DATA = Path(__file__).resolve().parents[1] / "data"

# rule -> weight in log-odds. "r." rules speak about a reading, "e." rules about an ezafe.
RULES: dict[str, float] = {
    "r.agree": 1.5, "r.disagree": -2.0, "r.last_verb": 1.5, "r.last_no_verb": -0.5, "r.verb_before_verb": -1.0,
    "r.object_verb": -4.0, "r.object_noun": 0.5, "r.governed_verb": -2.5, "r.counted": 2.5, "r.after_counter": 1.5,
    "r.number_alone": -1.0, "r.title_name": 1.5, "r.place_name": 1.5, "r.light_noun": 0.5, "r.neither_nor": 2.5,
    "r.preposition_open": -2.0, "r.preposition_closed": 0.7, "r.colloquial": 1.5, "r.colloquial_alone": -0.7,
    "r.light_verb": 1.5, "r.subject": 1.0, "r.no_subject": -1.5, "r.particle": -1.5,
    "e.number": -2.0, "e.title": -2.5, "e.title_link": 2.0, "e.place": 2.0, "e.name_vowel": -2.0, "e.given_surname": 6.0, "e.foreign_name": -4.0, "e.light": -1.5, "e.superlative": -1.5,
    "e.indefinite": -1.5, "e.pronoun": 1.0, "e.preposition": 0.5,
    "e.clock": 2.0, "e.quantity": 1.0, "e.name_first": -1.0, "e.hour": 3.0, "e.date": 3.0, "e.compound": -3.0, "e.second_part": -1.0, "e.particle_noun": -2.0,
    "e.possessor": 5.0, "e.pronoun_owner": 4.0, "e.light_object": -3.0, "e.your_state": -6.0, "e.surname_subject": -7.0, "e.no_possessor": -3.0, "e.date_then_this": -3.0, "e.date_of_this": 4.0,
    "r.compound": 4.0, "r.after_object": 3.0, "r.place_number": 2.0, "e.indefinite_adjective": 2.0,
    "r.inside": 6.0, "r.prefix": 12.0, "r.no_prefix": 6.0, "r.me_and_you": 4.0, "r.phrase": 5.0,
    "r.tense_progressive": 8.0, "r.tense_adverb": 4.0, "r.tense_joined": 4.0, "r.tense_but_now": 5.0, "r.tense_no_modal": 2.0,
    "r.tense_until": 4.0, "r.tense_result": 3.0, "r.tense_relative": 2.5, "r.object_of": 6.0, "r.two_verbs": -4.0,
    "r.tool": 5.0, "r.subject_of": 5.0, "r.transitive": 9.0, "r.when": 2.5, "r.around": 3.0,
    "r.with_pronoun": 9.0, "r.light_object": 5.0, "r.yours": 3.0, "r.light_closes": 2.0, "r.goal": 5.0, "r.setting": 4.0, "r.when_subject": 7.0, "r.not_inside": 5.0, "r.ordinal": -2.5, "r.second_object": 5.0, "r.object_marker": 5.0, "r.lies_on": 6.0, "r.surface": 3.0, "r.opens": 6.0, "r.not_you": 5.0, "r.in_yours": 9.0, "r.place_of": 7.0, "r.you_take": 7.0, "r.before_object": 7.0, "r.only_object": 7.0, "r.no_object": 6.0, "r.your_own": 2.5, "r.letters": 6.0, "r.verb_next": 5.0,
    "e.that": 9.0, "e.larger_part": 5.0, "e.each": 6.0, "e.at_most": -5.0, "e.phrase": 8.0, "e.object_owner": 3.0,
}
PRODUCTIVE = 8                                    # a second part with so many first parts also makes new compounds
_NOMINAL = frozenset("NAEMRDLX")
DEMONSTRATIVE = frozenset(["این", "آن"])
THAT = frozenset(["اینکه", "آنکه"])
_OWNERS = ("م", "ت", "ش", "مون", "تون", "شون", "ام", "ات", "اش")
_FAMILY = ("زاده", "پور", "نژاد", "نیا", "یان", "وند", "منش", "لو")
_CLOSED_MARK = frozenset(",;:…/)»")              # an ezafe cannot cross these; it may cross an opening quotation mark


class Grammar:
    def __init__(self, data: Path | str = DATA, rules: dict[str, float] | None = None):
        self.data = Path(data)
        self.rules = RULES | (rules or {})
        self.beside_speech = False                               # of the sentence that is read now, see `annotate`
        self.sets: dict[str, frozenset[str]] = {}
        for line in (self.data / "grammar.tsv").read_text("utf-8").splitlines():
            if line and line[0] != "#":
                name, _, words = line.partition("\t")
                self.sets[name] = frozenset(words.split())
        self.pronouns = {w: k[-2:] for k, ws in self.sets.items() if k.startswith("pronoun_") for w in ws}

    @cached_property
    def light(self) -> dict[str, frozenset[str]]:
        """noun -> the verbs it forms a compound with, learned from text (tools/passes/light_verbs.py)."""
        path = self.data / "light_verbs.tsv"
        if not path.exists():
            return {}
        rows = (line.split("\t") for line in path.read_text("utf-8").splitlines() if line and line[0] != "#")
        return {r[0]: frozenset(r[1].split()) for r in rows}

    @cached_property
    def compounds(self) -> dict[str, frozenset[str]]:
        """second part -> first parts of the compounds that are also written with a space (tools/passes/compounds.py)."""
        path = self.data / "compounds.tsv"
        if not path.exists():
            return {}
        rows = (line.split("\t") for line in path.read_text("utf-8").splitlines() if line and line[0] != "#")
        return {r[0]: frozenset(r[1].split()) for r in rows}

    @cached_property
    def compound_sounds(self) -> dict[tuple[str, str], tuple[str, str]]:
        """(first part, second part) -> the sounds they have in the compound; "" for one that is no homograph."""
        path = self.data / "compounds.tsv"
        rows = (line.split("\t") for line in path.read_text("utf-8").splitlines() if line and line[0] != "#") if path.exists() else ()
        return {(x, r[0]): (a, b) for r in rows if len(r) > 2 for x, a, b in (item.split(":") for item in r[2].split())}

    @cached_property
    def phrase_sounds(self) -> dict[tuple[str, str], str]:
        """(homograph, next word) -> its sound there: «چک بی‌محل» is a cheque."""
        rows = (item.split(":") for item in self.sets.get("phrase_sound", ()))
        return {(word, x): phones for word, phones, after in rows for x in after.split(",")}

    @cached_property
    def beside(self) -> dict[tuple[str, str, int], str]:
        """(homograph, word, infinitive of a verb or two words «و_…», «به_…», «در_…» beside it, 1 after or -1 before it) -> its sound there, never with an ezafe
        between them: «سری به … زدن» sari, «چه خبره» xabare."""
        lists = ((1, self.sets.get("sound_before", ())), (-1, self.sets.get("sound_after", ())))
        return {(word, x, side): phones for side, items in lists for word, phones, near in (item.split(":") for item in items) for x in near.split(",")}

    def _beside(self, ts: list[Token], i: int) -> str:
        for side in (1, -1):
            j = i + side
            if not 0 <= j < len(ts) or ts[min(i, j)].gap:
                continue
            if side > 0 and (ts[j].cls == "P" or ts[j].person) and i and not ts[i - 1].gap and ts[i - 1].form in ("این", "آن", "اون", "هر"):
                continue                                         # «این سری به کسی نگیم»: the preposition begins another phrase
            near = [ts[j].form, ts[j].verb]
            if side > 0 and ts[j].cls[:1] in "NA":
                near.append(ts[j].stem)
                near.extend(sorted({r.lemma for r in ts[j].word.live if r.feats.get("Clitic")}))
            if ts[j].form in ("و", "به", "در") and 0 <= j + side < len(ts) and not ts[min(j, j + side)].gap:
                near.append(f"{ts[j].form}_{ts[j + side].form}")
                if len(ts[j + side].form) > 3:                   # «رو به رشدی», but «رو به روی ما»
                    near.append(f"{ts[j].form}_{ts[j + side].form.removesuffix('ی')}")
            for x in near:
                if sound := self.beside.get((ts[i].form, x, side)):
                    if side > 0 and i and not ts[i - 1].gap and ts[i - 1].cls[:1] in "DM" and any(r.phones == sound and r.feats.get("CliticRole") == "Poss" for r in ts[i].word.live):
                        continue                                 # «این کارت خوبه»: a thing pointed at is not also somebody's
                    return sound
        return ""

    @cached_property
    def pairs_of(self) -> dict[str, dict[str, frozenset[str]]]:
        """The lists "word:word,word …" by name and first word."""
        return {name: {verb: frozenset(ws.split(",")) for verb, _, ws in (item.partition(":") for item in self.sets.get(name, ()))} for name in ("verb_tool", "verb_subject", "light_object", "with_you", "verb_object")}

    @cached_property
    def noun_verbs(self) -> dict[str, tuple[str, frozenset[str]]]:
        rows = (item.split(":") for item in self.sets.get("noun_verb", ()))
        return {noun: (phones, frozenset(verbs.split(","))) for noun, phones, verbs in rows}

    def _verb_rules(self, ts: list[Token], i: int, lo: int) -> dict[str, str]:
        """lemma -> the rule that speaks for it, for a verb spelled like a form of another: «با چاقو ببرید» beborid,
        «گیاهی نمی‌روید» nemiruyad, «ظرف را بشوی» beSuy: شدن has no object."""
        out: dict[str, str] = {}
        t = ts[i]
        lemmas = {r.lemma for r in t.word.live if person_of(r)}
        if len(lemmas) < 2 or len(t.sounds) < 2:
            return out
        for lemma in lemmas:
            tools, subjects = self.pairs_of["verb_tool"].get(lemma, ()), self.pairs_of["verb_subject"].get(lemma, ())
            objects = self.pairs_of["verb_object"].get(lemma, ())
            for j in range(lo, i):
                x = ts[j]
                if objects and any(b in objects for b in (x.stem, *self._bases(x.form))) and self._object(ts, j, i):
                    out[lemma] = "r.object_of"
                if x.form in tools and j > lo and ts[j - 1].form == "با":
                    out[lemma] = "r.tool"
                if x.stem in subjects or subjects and any(b in subjects for b in self._bases(x.form)):
                    k = j
                    while k > lo and ts[k - 1].cls[:1] in "NADM" and not ts[k - 1].gap and (ts[k - 1].cls[:1] == "D" or ts[k - 1].word.ezafe_logit.get("linear", 0.0) > 0):
                        k -= 1
                    if not (k > lo and ts[k - 1].cls == "P") and not any(self.pronouns.get(y.form, "") == "2p" for y in ts[lo:i]):
                        out[lemma] = "r.subject_of"
        if {"شدن", "شستن"} <= lemmas and any(x.form in ("را", "رو") for x in ts[lo:i]) and ts[i - 1].form not in self.sets["object_adjective"]:
            out["شستن"] = "r.transitive"
        return out

    def _object(self, ts: list[Token], j: int, i: int) -> bool:
        """Is noun j the object of verb i: «طناب را … ببرید», «چاه می‌کند», «باغچه رو می‌کند»; not «با طناب», «زمین را آماده
        می‌کند», «گوشت را به آشپزخانه ببرید»?"""
        between = ts[j + 1 : i]
        if any(x.form in ("را", "رو") for x in between):
            if j and not ts[j - 1].gap and ts[j - 1].cls == "P" or ts[i - 1].form not in ("را", "رو") and (ts[i].verb == "کردن" or self.is_compound(ts[i - 1], ts[i])):
                return False
            to = [y for x, y in itertools.pairwise(between) if x.form in ("به", "تا", "پیش", "نزد")]
            return all(y.stem in self.sets["cut_to"] for y in to) and not any(x.stem in self.sets["away"] for x in between)
        k = j
        while k and not ts[k - 1].gap and ts[k - 1].cls[:1] in "NAD" and ts[k - 1].word.ezafe_logit.get("linear", 0.0) > 0:
            k -= 1
        return j + 1 == i and not (k and not ts[k - 1].gap and ts[k - 1].cls == "P")

    def _two_verbs(self, ts: list[Token], i: int) -> bool:
        """«چوپان کرد گله‌اش را پایین آورد», «تو خونه کردی حرف می‌زنه»: the clause goes on to another verb, so this word is none,
        unless it makes a verb with the word before it («شروع کرد خندید») or has its object («او را پیش پزشک نبرد»)."""
        t, a = ts[i], ts[i - 1] if i and not ts[i - 1].gap else None
        if not t.person or t.verb not in ("کردن", "کشتن", "مردن", "بردن", "خوردن", "شکستن") or a is None or a.cls[:1] not in "NE" or self.is_compound(a, t) or any(t.verb in self.light.get(x, ()) for x in {r.lemma for r in a.word.live}) or any(x.form in ("را", "رو") for x in ts[clause(ts, i)[0] : i]):
            return False
        for k in range(i + 1, len(ts)):
            x = ts[k]
            if x.cls in ("S", "K") or x.form in ("و", "که"):
                return False
            if x.person or x.cls == "C" or _is_so(x):
                return k > i + 1
            if x.gap:
                return False
        return False

    def _asks_when(self, ts: list[Token], i: int, verb: str) -> bool:
        """«کی اومدی؟», «شما کی می‌روید؟»: with a verb of the first or second person «کی» is no subject, so it is key; not
        «با کی اومدی», «کی را دیدی», «کی هستی»."""
        b = ts[i + 1] if i + 1 < len(ts) else None
        if ts[i].form != "کی" or b is None or ts[i].gap or b.form in ("را", "رو", "و"):
            return False
        _lo, hi = clause(ts, i)
        if verb[:1] not in ("1", "2"):                           # «کی این دوره تموم می‌شه؟»: the subject is there already
            return False
        end = next((x for x in ts[i + 1 : hi] if x.person), None)
        return end is not None and end.cls != "C" and end.stem not in ("شدن", "بودن") and not end.form.startswith(("هست", "نیست")) and not (i and not ts[i - 1].gap and (ts[i - 1].cls == "P" or ts[i - 1].cls[:1] in "PN" and ts[i - 1].word.ezafe_logit.get("linear", 0.0) > -3))

    def _when_subject(self, ts: list[Token], i: int, hi: int) -> bool:
        """«کی این دوره تموم می‌شه؟», «کی اون بسته می‌رسه؟»: the subject is there already, and the verb has no object."""
        if ts[i].form != "کی" or ts[i].gap or i + 1 == len(ts) or ts[i + 1].form not in ("این", "اون", "آن"):
            return False
        k = next((k for k in range(i + 3, hi) if ts[k].person), 0)
        if not k or any(x.form in ("را", "رو") or x.cls[:1] == "P" for x in ts[i:k]):
            return False
        verb = ts[k + 1].verb if ts[k].verb == "خواستن" and k + 1 < len(ts) else ts[k].verb
        return verb in ("رسیدن", "آمدن", "برگشتن", "شدن") and (verb != "شدن" or k > i + 3 and self.is_compound(ts[k - 1], ts[k]))

    @staticmethod
    def _finite_after(ts: list[Token], i: int, hi: int) -> Token | None:
        """The verb of the clause after word i: a finite verb, or «مهمه», «ایرانه». After «باید» it is the next one."""
        found = next((j for j in range(i + 1, hi) if ts[j].person or ts[j].cls == "C" or ts[j].cls[:1] == "A" and _is_so(ts[j])), -1)
        if found >= 0 and ts[found].form in ("باید", "نباید", "بایستی"):
            for x in ts[found + 1 : found + 6]:
                if x.person and not ts[found].gap:
                    return x
        return ts[found] if found >= 0 else None

    def _with_pronoun(self, ts: list[Token], i: int, hi: int) -> bool:
        """«بهت گفتم», «خیلی روش کار کردم»: is the word a preposition with its pronoun, and not the noun of the same spelling
        («در بهت فرو رفت», «این روش کار می‌کند»)? The preposition has all it needs: it stands before the verb or its noun."""
        t, a, b = ts[i], ts[i - 1] if i and not ts[i - 1].gap else None, ts[i + 1] if i + 1 < len(ts) and not ts[i].gap else None
        if a is not None and (a.cls[:1] in "PDM" and a.form != "تا" or a.form in self.sets["determiner"] or a.form.endswith("ترین")) or b is not None and b.form in ("را", "رو", "و"):
            return False
        usual = any("Clitic" in t.word.readings[k].feats and tag_of(t.word.readings[k]) == "P" for k in t.sounds[0].readings)
        if usual:                                                # «بهت»: the noun is rare
            return self._finite_after(ts, i, hi) is not None or a is not None and bool(a.person)
        if t.cls[:1] == "V" or b is None or a is not None and a.word.ezafe_logit.get("linear", 0.0) > 0 and a.cls[:1] == "N":
            return False
        j = i + 1 + (b.form in ("هم", "نمی", "می"))
        if j >= len(ts) or ts[j - 1].gap:
            return False
        if ts[j].form in self.sets["put_on"] or j + 1 < len(ts) and not ts[j].gap and ts[j].cls == "N" and ts[j + 1].verb in self.sets["put_on"]:
            return True                                          # «روش نوشته بود», «روش پتو کشید»
        verb = ts[j] if ts[j].person else ts[j + 1] if j + 1 < len(ts) and self.is_compound(ts[j], ts[j + 1]) and not ts[j].gap else None
        return verb is not None and _only_verb(verb) and not (a is None and verb.verb == "شدن")

    def _light_object(self, ts: list[Token], i: int, r: Reading) -> bool:
        """«کارت دارم», «ولش کن»: the noun of a compound verb with the pronoun that is its object, not another word that is
        spelled so («کارت», a card). With «کارت داری؟» the owner would be the subject, so it is the card."""
        clitic = r.feats.get("Clitic", "")
        t, b = ts[i], ts[i + 1] if i + 1 < len(ts) and not ts[i].gap else None
        if b is None or t.form[-1:] not in ("ش", "ت", "م", "ن") or not clitic and r.register != "colloquial" or tag_of(r) not in "NA":
            return False
        base = r.lemma if r.lemma != t.form else t.form[:-1]
        if base == t.form or not b.person or b.verb not in self.light.get(base, frozenset()) | self.pairs_of["light_object"].get(base, frozenset()):
            return False
        if clitic and b.verb in self.light.get(t.form, ()):
            return False
        return not (clitic == "2Sing" and b.person == "2s" or clitic == "1Sing" and b.person == "1s")

    def _yours(self, ts: list[Token], i: int) -> bool:
        """«همه‌ی زندگیت رو وقف کارت می‌کنی»: a word of the list `with_you` in a sentence that speaks to somebody."""
        t, a, b = ts[i], ts[i - 1] if i and not ts[i - 1].gap else None, ts[i + 1] if i + 1 < len(ts) and not ts[i].gap else None
        apart = self.pairs_of["with_you"].get(t.form)
        if apart is None or a is not None and (a.cls[:1] in "DM" or a.form in self.sets["determiner"]):
            return False
        if b is not None and b.cls[:1] in "NAE" and t.word.ezafe_logit.get("linear", 0.0) > 0:
            return False
        lo, hi = clause(ts, i)
        verb = self._finite_after(ts, i, hi)
        if verb is not None and verb.verb in apart:
            return False
        return any(x.person == "2s" or x.form == "تو" and self._nominative(ts, j) or x.word.readings and x.sounds and x.word.readings[x.sounds[0].readings[0]].feats.get("Clitic") == "2Sing"
                   for j, x in enumerate(ts[lo:hi], lo) if j != i)

    @staticmethod
    def _bases(second: str) -> list[str]:
        """«فروش», also in «کتاب فروش‌ها», «کتاب فروشی», «کتاب فروشان», «کتاب فروشا»."""
        bare = second.split(ZWNJ, 1)[0]
        return list(dict.fromkeys([second, bare, *(bare[: -len(x)] for x in ("ی", "ان", "ها", "ا") if bare.endswith(x))]))

    def _first_parts(self, second: str) -> frozenset[str]:
        return frozenset().union(*(self.compounds[x] for x in self._bases(second) if x in self.compounds))

    def _in_compound(self, ts: list[Token], i: int) -> int:
        """The sound that word i has as a part of a compound written with a space: «کشتی کار» koSti kAr; -1 when none is known.
        Not in «کشتی کار می‌کند», where the second word belongs to the verb, and not when a noun that also stands alone
        goes on as a phrase of its own: «ناخدای کشتی کار را تعطیل کرد»."""
        t = ts[i]
        for first, second, part in ((i, i + 1, 0), (i - 1, i, 1)):
            if first < 0 or second >= len(ts) or ts[first].gap or second + 1 < len(ts) and not ts[second].gap and self.is_compound(ts[second], ts[second + 1]):
                continue
            after = ts[second + 1] if second + 1 < len(ts) and not ts[second].gap else None
            if after is not None and after.cls != "C" and ts[second].form == ts[second].stem and ts[second].form in self.light:
                continue
            for base in self._bases(ts[second].form)[: 1 if part else None]:
                if sound := self.compound_sounds.get((ts[first].form, base), ("", ""))[part]:
                    return sound_of(t.sounds, sound)
        return -1

    # ---------------------------------------------------------------------------------- constraint
    def is_compound(self, noun: Token, verb: Token) -> bool:
        """«کشتی گرفت», «رخ داد»: a word and its light verb, said in one breath."""
        return bool({verb.stem, verb.verb} & self._light_of(noun))

    @staticmethod
    def _in_phrase(ts: list[Token], i: int) -> bool:
        """Does the noun before verb i belong to a preposition: «تو آشپزی برم», «به دنبال کنه عشق است»? «به پا کنه» is a verb."""
        p = ts[i - 2] if i > 1 and not ts[i - 2].gap else None
        if p is None or p.cls != "P" and p.form not in ("تو", "توی"):
            return False
        return p.form != "به" or i + 2 < len(ts) and not ts[i].gap and not ts[i + 1].gap and ts[i + 2].cls == "C"

    @staticmethod
    def _in_chain(ts: list[Token], i: int) -> bool:
        """«به دنبال کشف کنه امور بود»: linked nouns after a preposition, a noun follows, and the verb of the clause is still to come."""
        if i < 3 or i + 1 == len(ts) or any(ts[k].gap for k in range(i - 3, i + 1)):
            return False
        p = ts[i - 2]
        if ts[i - 3].cls != "P" or p.cls[:1] != "N" or p.word.ezafe_logit.get("linear", 0.0) <= 0 or ts[i + 1].cls[:1] != "N":
            return False
        for x in ts[i + 2 :]:
            if x.cls in ("K", "S") or x.form == "و":
                return False
            if x.person or x.cls == "C":
                return True
            if x.gap:
                return False
        return False

    def _light_of(self, noun: Token) -> frozenset[str]:
        """«شکست» is filed under شکستن, its reading as a verb being the more frequent one; «کمکشون کرد» is کمک کردن."""
        if found := self.light.get(noun.form) or (self.light.get(noun.stem) if noun.person else None):
            return found
        r = noun.word.live[0] if noun.word.live else None
        return self.light.get(r.lemma, frozenset()) if r and r.pos == "NOUN" and r.feats.get("Clitic") else frozenset()

    def may_link(self, t: Token, r: Reading, nxt: Token | None, n: Reading | None) -> bool:
        """Can word t, read as r, carry an ezafe to the next word, read as n?"""
        if nxt is None or n is None or t.gap in _CLOSED_MARK or t.gap == ".":
            return False
        a, b = tag_of(r), tag_of(n)
        nouns = self.sets["also_noun"]                       # «در» is a door too, and sounds the same
        if t.form in self.sets["no_ezafe"] and a not in "NE" and t.form not in nouns or nxt.form in nouns and nxt.gap == ".":
            return False
        if nxt.form in THAT and t.form in self.sets["that_ezafe"]:
            return a not in "VCKS"
        if a in "VCKS" or b in "VCKS":
            return False
        if n.feats.get("Liaison"):                           # «حجت الاسلام»: the vowel that links them is in the second word
            return False
        if a == "P" and r.feats.get("Clitic"):               # «روش آب ریخت»: on it
            return False
        if r.feats.get("CliticRole") == "Cop":               # «خوبن» they are good, «معمولن» for معمولاً: no head of a phrase
            return False
        return not (nxt.form in self.sets["no_ezafe_before"] and b in "PIOK" and nxt.form not in nouns)

    # -------------------------------------------------------------------------------------- evidence
    def is_casual(self, view: View) -> bool:
        """Is the sentence speech: a colloquial spelling or verb, or somebody who is called «you»?"""
        ts = view.tokens
        return any(self._casual(ts, -1)) or any(x.person == "2s" and x.cls[:1] == "V" for x in ts)

    def _casual(self, ts: list[Token], i: int) -> Iterator[bool]:
        """For each word but word i: is it colloquial, whatever is meant by it?"""
        for j, x in enumerate(ts):
            if j != i:
                yield x.form in self.sets["colloquial"] or bool(x.sounds) and all(x.word.readings[k].register == "colloquial" for k in x.sounds[0].readings)

    def annotate(self, view: View, casual: bool = False) -> dict[int, list[str]]:
        """Write the evidence; return the rules that fired per word, for `explain`. `casual`: a sentence beside this one is speech."""
        fired: dict[int, list[str]] = {}
        ts = view.tokens
        self.beside_speech = casual
        for i, t in enumerate(ts):
            readings = t.word.readings
            if self._phrase(ts, i):                          # «متحده» in the name of a state is not «متحد است»
                readings[:] = [replace(r, feats={k: v for k, v in r.feats.items() if k not in ("Clitic", "CliticRole")}) if r.feats.get("CliticRole") == "Cop" else r for r in readings]
            if len(readings) > 1:
                found: dict[int, list[str]] = {}
                for k, rule in self.reading_rules(ts, i):
                    found.setdefault(k, []).append(rule)
                ks = [k for s in t.sounds for k in s.readings]
                z = np.array([sum(self.rules[x] for x in found.get(k, ())) for k in ks], np.float64)
                if found:                                    # a rule cannot see a reading without a part of speech
                    z = level(z, np.array([tag_of(readings[k]) != "X" or k in found for k in ks]), np.array([readings[k].scores.get("lex", 0.0) for k in ks]))
                for k, x in zip(ks, z):
                    readings[k].scores["grammar"] = float(x)
                if found:
                    fired.setdefault(i, []).extend(sorted({f"{x}:{readings[k].phones}" for k, xs in found.items() for x in xs}))
            es = list(self.ezafe_rules(ts, i))
            t.word.ezafe_logit["grammar"] = sum(self.rules[x] for x in es)
            if es:
                fired.setdefault(i, []).extend(es)
        return fired

    def reading_rules(self, ts: list[Token], i: int) -> Iterator[tuple[int, str]]:
        """(index of a reading, name of the rule that speaks about it)"""
        t = ts[i]
        a = ts[i - 1] if i else None
        b = ts[i + 1] if i + 1 < len(ts) else None
        lo, hi = clause(ts, i)
        others = [x for j, x in enumerate(ts[lo:hi], lo) if j != i and (x.person or x.cls == "C")]
        subject = next((self.pronouns[x.form] for j, x in enumerate(ts[lo:i], lo) if x.form in self.pronouns and self._nominative(ts, j)), "")
        last = i == hi - 1
        casual = self.beside_speech or any(self._casual(ts, i)) or any(x.form == "تو" and self._you_or_in(ts, j) > 0 for j, x in enumerate(ts)) if any(r.register == "colloquial" for r in t.word.readings) else None      # «تو جیبت»: in
        your_own = self._your_own(ts, i)
        verb = next((x.person for x in ts[i + 1 : hi] if x.person), "")
        particle = bool(t.sounds) and tag_of(t.word.readings[t.sounds[0].readings[0]]) in "PKSRDI" and t.sounds[0].lex > -0.05
        object_ = b is not None and not t.gap and b.form in ("را", "رو") and "R" not in b.cls
        governed = a is not None and not a.gap and (a.cls == "P" or a.form in ("این", "آن", "هر", "یک", "چند", "همین", "همان"))
        inside = self._in_compound(ts, i)
        after_object = a is not None and not a.gap and a.form in ("را", "رو") and "R" not in a.cls and self._closes_clause(ts, i)
        uncounted = b is None or t.gap or b.cls[:1] not in "NAMX" or i + 2 < len(ts) and not b.gap and self.is_compound(b, ts[i + 2])
        in_place = uncounted and governed and a is not None and (a.form in ("در", "توی", "داخل") or a.form in DEMONSTRATIVE) and self._no_sum(ts, i)
        beside = sound_of(t.sounds, self._beside(ts, i))
        with_pronoun = len(t.sounds) > 1 and any(tag_of(r) == "P" and "Clitic" in r.feats for r in t.word.live) and self._with_pronoun(ts, i, hi)
        yours = self._yours(ts, i)
        goal = t.form == "تو" and (self._goal(ts, i) or self._placed(ts, i))
        second_object = t.form == "رو" and b is not None and not t.gap and b.cls[:1] in "NEDR" and any(x.form == "را" for x in ts[lo:i])
        on = sound_of(t.sounds, "ru") if t.form == "رو" else -1
        surface = on >= 0 and b is not None and not t.gap and self.of_set(b, "surface") and (b.gap or i + 2 == len(ts) or ts[i + 2].form not in ("را", "رو"))
        turned = on >= 0 and self._turns(ts, i)
        only_object = t.form == "رو" and self._only_object(ts, i)
        no_object = on >= 0 and not only_object and self._no_object(ts, i)
        surface = surface and not only_object
        before_object = on >= 0 and a is not None and not a.gap and b is not None and not t.gap and a.cls[:1] in "NE" and b.cls[:1] == "N" and not b.gap and i + 2 < len(ts) and ts[i + 2].form in ("را", "رو")
        opens = on >= 0 and self._opens_on(ts, i)
        letters = self._spelled(ts, i)
        verb_next = b is not None and not t.gap and len(t.sounds) > 1 and self._verb_next(t, b)
        marks_object = t.form == "رو" and self._marks_object(ts, i)
        lies_on = t.form == "رو" and b is not None and not t.gap and (a is None and b.cls[:1] in "NDE" and not (i + 2 < len(ts) and self.is_compound(b, ts[i + 2])) or i + 2 < len(ts) and self._lies(ts, i, hi))
        in_phrase = sound_of(t.sounds, self.phrase_sounds.get((t.form, b.form), "")) if b is not None and not t.gap else -1
        you_or_in = self._you_or_in(ts, i) if t.form == "تو" else 0
        within = t.form == "تو" and you_or_in >= 0 and self._inside(ts, i)
        me_and = t.form == "تو" and a is not None and not a.gap and a.form == "و" and i > 1 and not ts[i - 2].gap and ts[i - 2].form in self.pronouns
        prefix = self._prefix(ts, i) if t.form in ("می", "نمی") else 0
        lemmas = self._verb_rules(ts, i, lo) if t.cls[:1] == "V" else {}
        when_ = self._asks_when(ts, i, verb)
        when_subject = self._when_subject(ts, i, hi)
        setting = t.form == "تو" and not within and not goal and self._setting(ts, i)
        with_object = t.form == "تو" and self._not_inside(ts, i)
        in_yours = t.form == "تو" and not with_object and b is not None and not t.gap and a is not None and a.cls[:1] in "NB" and self._complete(b) and self._second_person(b) and any(b.form.removesuffix(x) in self.sets["container"] for x in ("ت", "تون"))
        not_you = t.form == "تو" and not within and not goal and not setting and not with_object and self._not_you(ts, i)
        noun, verbs = self.noun_verbs.get(t.form, ("", frozenset()))
        around = sound_of(t.sounds, noun) if verbs and b is not None and not t.gap and (b.cls[:1] in "NE" or b.form in ("هم", "به")) and any(x.person and x.stem in verbs for x in ts[i + 2 : hi]) else -1
        times = list(tense.evidence(ts, i, self.sets, self.is_compound, bool(lemmas.keys() & {tense.two_tenses(t)}))) if tense.two_tenses(t) else ()
        two_verbs = b is not None and not t.gap and len(t.sounds) > 1 and (self._two_verbs(ts, i) or bool(t.person) and self._in_chain(ts, i))
        for n, s in enumerate(t.sounds):
            for k in s.readings:
                r = t.word.readings[k]
                for rule, when in times:
                    if tense.tense_of(r) == when:
                        yield k, rule
                if r.lemma in lemmas and person_of(r):
                    yield k, lemmas[r.lemma]
                if two_verbs and person_of(r):
                    yield k, "r.two_verbs"
                if when_ and tag_of(r) == "B":
                    yield k, "r.when"
                if when_subject and tag_of(r) == "B":
                    yield k, "r.when_subject"
                if setting and tag_of(r) == "P":
                    yield k, "r.setting"
                if n == around:
                    yield k, "r.around"
                if with_object and tag_of(r) == "R":
                    yield k, "r.not_inside"
                if tag_of(r) == "P" and (within or goal):
                    yield k, "r.inside" if within else "r.goal"
                if n == beside:
                    yield k, "r.phrase"
                if with_pronoun and tag_of(r) == "P" and "Clitic" in r.feats:
                    yield k, "r.with_pronoun"
                if yours and r.feats.get("Clitic") == "2Sing":
                    yield k, "r.yours"
                if len(t.sounds) > 1 and self._light_object(ts, i, r):
                    yield k, "r.light_object"
                if marks_object and tag_of(r) == "I":
                    yield k, "r.object_marker"
                if lies_on and n == on:
                    yield k, "r.lies_on"
                if turned and n == on:
                    yield k, "r.phrase"
                if opens and n == on:
                    yield k, "r.opens"
                if not_you and tag_of(r) == "P":
                    yield k, "r.not_you"
                if in_yours and tag_of(r) == "P":                # «همیشه شارژر تو کیفت داری», in your bag
                    yield k, "r.in_yours"
                if letters and r.phones == letters:
                    yield k, "r.letters"
                if verb_next and b is not None and person_of(r) == b.person:
                    yield k, "r.verb_next"
                if only_object and tag_of(r) == "I":
                    yield k, "r.only_object"
                if no_object and n == on:
                    yield k, "r.no_object"
                if before_object and n == on:                    # «بشقاب رو میز رو بردار»: the object is marked further on
                    yield k, "r.before_object"
                if you_or_in > 0 and tag_of(r) == "P":
                    yield k, "r.place_of"
                if you_or_in < 0 and tag_of(r) == "R":
                    yield k, "r.you_take"
                if surface and n == on:
                    yield k, "r.surface"
                if second_object and n == on:
                    yield k, "r.second_object"
                if r.pos == "ADJ" and len(t.sounds) > 1 and t.form.endswith("کم") and self._no_ordinal(a):
                    yield k, "r.ordinal"
                if me_and and tag_of(r) == "R":
                    yield k, "r.me_and_you"
                if prefix and (prefix > 0) == (tag_of(r) == "I") and (prefix > 0 or r.phones == "mey"):
                    yield k, "r.prefix" if prefix > 0 else "r.no_prefix"
                if n == in_phrase:
                    yield k, "r.phrase"
                if n == inside:
                    yield k, "r.compound"
                tag, who = tag_of(r), person_of(r)
                if your_own and r.feats.get("Clitic") == "2Sing" and r.feats.get("CliticRole") == "Poss":
                    yield k, "r.your_own"
                if casual is not None and r.register == "colloquial":
                    yield k, "r.colloquial" if casual else "r.colloquial_alone"
                if particle and s is not t.sounds[0] and tag not in "PKSRDI":
                    yield k, "r.particle"
                if tag == "R" and verb and len(t.sounds) > 1 and self._nominative(ts, i) and (person := self.pronouns.get(t.form) or "3s" * (t.form in self.sets["question"])):
                    yield k, "r.subject" if verb == person else "r.no_subject"
                if who and a is not None and not a.gap and infinitive(r) in self._light_of(a) and not two_verbs and (not is_spoken(r) or not self._in_phrase(ts, i)):
                    yield k, "r.light_verb"
                    if len(t.sounds) > 1 and self._closes(ts, i, hi):
                        yield k, "r.light_closes"
                if who:
                    if subject:
                        yield k, "r.agree" if who == subject else "r.disagree"
                    if last and not others:
                        yield k, "r.last_verb"
                    if after_object:
                        yield k, "r.after_object"
                    if b is not None and not t.gap and (b.person or b.cls == "C") and b.form not in ("که",):
                        yield k, "r.verb_before_verb"
                    if object_:
                        yield k, "r.object_verb"
                    if governed:
                        yield k, "r.governed_verb"
                    continue
                if last and not others and tag in "NAE":
                    yield k, "r.last_no_verb"
                if object_ and tag in "NER":
                    yield k, "r.object_noun"
                if tag == "M":
                    if b is not None and not t.gap and b.form in self.sets["counted"]:
                        yield k, "r.counted"
                    elif a is not None and a.form in self.sets["numeral_after"]:
                        yield k, "r.after_counter"
                    elif uncounted:
                        yield k, "r.number_alone"
                if in_place and tag == "N" and any(tag_of(x) == "M" for x in t.word.live):
                    yield k, "r.place_number"
                if tag == "E" and a is not None and not a.gap:
                    if a.form in self.sets["title"] or a.form in self.sets["title_ezafe"]:
                        yield k, "r.title_name"
                    elif a.form in self.sets["place_kind"]:
                        yield k, "r.place_name"
                if b is not None and not t.gap and tag == "N" and b.person and self.is_compound(t, b):
                    yield k, "r.light_noun"
                if t.form == "نه" and tag == "I" and any(x.form == "نه" for j, x in enumerate(ts) if j != i):
                    yield k, "r.neither_nor"
                if tag == "P" and r.pos == "ADP" and len(t.sounds) > 1 and "Clitic" not in r.feats:     # «رویش» on it: has its object
                    yield k, "r.preposition_open" if b is None or t.gap or b.cls[:1] in "VCKSP" or b.form in ("را", "رو", "هم") else "r.preposition_closed"

    def _goal(self, ts: list[Token], i: int) -> bool:
        """«بری تو دل طبیعت», «ریختم تو کوله‌م», «اون رو تو وضعیتی قرار بدی»: in spoken Persian the place follows the verb of motion."""
        a, b = ts[i - 1] if i and not ts[i - 1].gap else None, ts[i + 1] if i + 1 < len(ts) and not ts[i].gap else None
        if a is not None and a.form in self.sets["moved"] and b is not None and b.cls[:1] == "N":       # «رفته تو اسپم»
            return not any(x.person == "2s" for x in ts[i + 1 : clause(ts, i + 1)[1]])
        if a is None or b is None or not a.person or a.verb not in self.sets["motion"] or b.cls[:1] not in "NAEXDM" or b.form in self.pronouns:
            return False
        hi = clause(ts, i + 1)[1]
        after = self._finite_after(ts, i, hi)
        return (b.cls != "D" or b.form in self.sets["determiner"]) and (after is None or after.person != "2s") and not any(x.form == "را" for x in ts[i + 1 : hi])

    def _setting(self, ts: list[Token], i: int) -> bool:
        """«تو این شرایط بچه می‌خوای چیکار», «فعالیت تو این شغل», «تو هر موقعیتی», «از اون تو»: said even to a «you», unless
        the phrase is the object («تو این کتاب رو خوندی»)."""
        a, b, n = ts[i - 1] if i and not ts[i - 1].gap else None, ts[i + 1] if i + 1 < len(ts) and not ts[i].gap else None, ts[i + 2] if i + 2 < len(ts) else None
        if a is not None and a.form in ("اون", "این") and (b is None or b.person and b.person != "2s"):
            return True
        if b is None or a is not None and (a.cls[:1] in "PK" or a.form == "و"):
            return False
        pointed = b.form in ("این", "اون", "یه", "همین", "همون", "هر") and n is not None and not b.gap
        _, hi = clause(ts, i + 1)
        if any(x.form in ("را", "رو") for x in ts[i + 1 : hi]) or n is None:
            return False
        if pointed and (n.stem in self.sets["setting"] or n.stem in self.sets["container"]):
            return True
        if pointed and b.form == "هر" and n.sounds and n.stem not in self.sets["time"] and n.word.readings[n.sounds[0].readings[0]].feats.get("Ye") == "i":
            return True
        spoken_to = any(self._second_person(x) for x in ts[i + 1 : hi])
        return a is not None and not spoken_to and (pointed and b.form != "یه" and n.cls[:1] == "N" and not n.word.readings[n.sounds[0].readings[0]].feats.get("Clitic") or b.stem in self.sets["setting"]) and a.stem not in self.sets["relative"]

    def _not_inside(self, ts: list[Token], i: int) -> bool:
        """«خواهر تو این لباس رو دوخت», «تو اشاره کردی»: the noun after «تو» belongs to the verb."""
        if i + 2 >= len(ts) or ts[i].gap:
            return False
        b, n = ts[i + 1], ts[i + 2]
        if b.form in ("این", "اون"):
            return n.cls[:1] == "N" and i + 3 < len(ts) and ts[i + 3].form in ("را", "رو")
        if n.form in ("را", "رو") and (i == 0 or ts[i - 1].gap) and self._complete(b) and self._second_person(b):
            return any(x.person == "2s" for x in ts[i + 3 : clause(ts, i + 1)[1]])       # «تو اتاقت رو تمیز کن»
        return b.cls[:1] == "N" and not b.gap and n.person == "2s" and self.is_compound(b, n) and not self._complete(b)

    def _placed(self, ts: list[Token], i: int) -> bool:
        """«تو یه موقعیت قرار گرفتی»: «قرار گرفتن», «قرار دادن» ask for a place, and no other word names it."""
        hi = clause(ts, i + 1)[1] if i + 1 < len(ts) and not ts[i].gap else 0
        j = next((j for j in range(i + 2, hi) if ts[j].form == "قرار" and j + 1 < len(ts) and ts[j + 1].verb in ("گرفتن", "دادن")), -1)
        return j > 0 and ts[i + 1].cls[:1] in "NDMAX" and ts[i + 1].form not in self.pronouns and not any(x.cls[:1] == "P" or x.form in ("را", "رو", "مورد", "تحت") for x in ts[i + 1 : j])

    def of_set(self, t: Token, name: str) -> bool:
        """Is the word in the list, or its bare form: «میزم», «لباش»?"""
        words = self.sets[name]
        return t.stem in words or t.form in words or any(r.lemma in words and r.feats.get("Clitic") for r in t.word.live) or any(t.form.endswith(x) and t.form.removesuffix(x) in words for x in _OWNERS)

    def _opens_on(self, ts: list[Token], i: int) -> bool:
        """«اگه رو میزم …», «و رو کتاب‌های …»: a phrase begins with «رو», so nothing stands before it that it could mark as the object."""
        a, b, n = ts[i - 1] if i and not ts[i - 1].gap else None, ts[i + 1] if i + 1 < len(ts) and not ts[i].gap else None, ts[i + 2] if i + 2 < len(ts) else None
        if a is None or b is None or not (a.cls[:1] in "KS" and a.form not in self.sets["also_noun"]):
            return False
        return b.cls[:1] in "NDE" and not b.person and b.form not in ("رو", "را") and not (n is not None and not b.gap and self.is_compound(b, n))

    def _not_you(self, ts: list[Token], i: int) -> bool:
        """«گفتن تو سایت نگاه کنین», «فیلمی درباره‌ی آشپزی تو تمام این سال‌ها ساخته نشد»: a noun phrase follows and no verb
        of the sentence speaks to a «you»; before a determiner «تو» owns nothing either."""
        a, b = ts[i - 1] if i and not ts[i - 1].gap else None, ts[i + 1] if i + 1 < len(ts) and not ts[i].gap else None
        n = ts[i + 2] if i + 2 < len(ts) else None
        if b is None or b.person or b.form in self.pronouns or a is not None and (a.cls[:1] == "P" or a.form == "و" or a.stem in self.sets["relative"]):
            return False
        determined = b.form in self.sets["all_of"] and n is not None and not b.gap and n.cls[:1] in "NDM"
        if not determined and b.cls[:1] != "N" or n is not None and not b.gap and (self.is_compound(b, n) or n.form in ("را", "رو")):
            return False
        lo, hi = clause(ts, i)
        if a is not None and a.person:
            lo = clause(ts, i - 1)[0]
        near = ts[lo:i] + ts[i + 1 : hi]
        if any(x.person == "2s" or self._complete(x) and x.word.readings[x.sounds[0].readings[0]].feats.get("Clitic") == "2Sing" for x in near):
            return False
        if any(x.cls == "C" for x in ts[i + 1 : hi]) and not (determined and n is not None and n.form in ("این", "آن", "اون")):
            return False
        verb = next((x for x in ts[i + 1 : hi] if x.person), None)
        if a is None or a.cls[:1] in "KS":
            return determined and verb is not None
        return a.person not in ("", "2s") and (verb is None or determined) or determined or a.cls[:1] in "NAX" and verb is not None and self.of_set(b, "field")

    def _only_object(self, ts: list[Token], i: int) -> bool:
        """«گربه رو دیوار دید», «نامه رو خوند»: the verb takes an object, and the noun before «رو» is the only one there is.
        An indefinite noun needs no mark («یه گربه رو دیوار دیدم»)."""
        a, b, n = ts[i - 1] if i and not ts[i - 1].gap else None, ts[i + 1] if i + 1 < len(ts) and not ts[i].gap else None, ts[i + 2] if i + 2 < len(ts) else None
        if a is None or b is None or a.cls[:1] not in "NE" or a.form in self.sets["also_noun"] or a.form in ("پیش", "پیاده"):
            return False
        if b.gap or n is None:                                   # «خوند», read as «they are …»
            return b.cls[:1] == "N" and not self.of_set(b, "surface") and any(r.feats.get("Clitic") == "3Plur" and "Cop" in r.feats.get("CliticRole", "") for r in b.word.live)
        single = a.word.readings[a.sounds[0].readings[0]].feats.get("Ye") != "i" if a.sounds else True
        done = not self.of_set(b, "surface") and n.form not in self.sets["rests"] and any(x.feats.get("VerbForm") == "Part" and x.lemma in self.sets["takes"] for x in n.word.live)       # «غذا رو مادرم پخته»
        return single and not (i > 1 and ts[i - 2].form in ("یه", "یک", "چند")) and b.cls[:1] == "N" and not self.is_compound(b, n) and (bool(n.person) and n.verb in self.sets["takes"] or done or n.form in self.sets["takes_light"] and i + 3 < len(ts) and not n.gap and ts[i + 3].verb == "کردن")

    def _no_object(self, ts: list[Token], i: int) -> bool:
        """«کلیدا رو اپنه», «لکه رو فرش مونده», «دارم رو یه طرح کار می‌کنم»: to be, to stay and to work on something have no object
        that «رو» could mark. A time has the mark even there («کل روز رو خواب بودم»)."""
        a, b = ts[i - 1] if i and (not ts[i - 1].gap or ts[i - 1].gap in "«»()") else None, ts[i + 1] if i + 1 < len(ts) and not ts[i].gap else None
        if b is None or b.cls[:1] not in "NDERM" or b.person and b.cls[:1] == "V" or b.form in ("که", "هم", "چی", "کی", "چه", "را", "رو", "همه"):
            return False
        if a is not None and (self.of_set(a, "time") or a.form in self.sets["today"] or a.form in ("از", "پیش", "پیاده", "زیر", "را", "این", "اون", "آن")):
            return False
        hi = next((k for k in range(i + 1, len(ts)) if ts[k].gap and ts[k].gap not in "«»()" or ts[k].cls in "SK" or ts[k].person or ts[k].cls == "C" or _said_of(ts[k])), len(ts) - 1)
        inner, end = ts[i + 1 : hi], ts[hi]
        if any(x.form in ("را", "رو") for x in [*inner, end]) or a is not None and a.cls[:1] in "NE" and any(x.form in ("را", "رو") for x in ts[clause(ts, i)[0] : i]):
            return False
        if hi - i > 1 and ts[hi - 1].form not in self.sets["rests"] and any(x.feats.get("VerbForm") == "Part" for x in ts[hi - 1].word.live):
            return False                                         # «دوربین رو دیده بودم»
        if any(x.form in self.sets["works_on"] for x in inner[1:]) and b.form not in self.sets["spent"] and end.verb in ("کردن", "گذاشتن", "بستن", "زدن", "داشتن"):
            return True
        if hi == i + 1:                                          # «گوشیم رو میزه»
            return b.cls[:1] == "N" and _said_of(b) == "3s" and a is not None and a.cls[:1] in "NEX"
        rests = end.cls == "C" or _said_of(end) == "3s" or bool(end.person) and end.verb in self.sets["rests"] or end.form in self.sets["rests"]
        return rests and b.cls[:1] in "NDE" and not self.is_compound(b, end) and a is not None and a.cls[:1] in "NEAX"

    def _you_or_in(self, ts: list[Token], i: int) -> int:
        """«تو» at the head of its clause: 1 in, -1 you, 0 not known.
        in: a place, a vessel or a part of the body with its owner («تو جیبت پول داری؟», «تو سرم یه فکریه»), a noun that is said
        of me, us or them («تو راهم», «تو اتاقیم»), a place beside such a predicate («تو حیاط منتظرتم»);
        you: the noun is what you have, buy or read («تو دوچرخه داری؟»)."""
        a, b = ts[i - 1] if i and not ts[i - 1].gap else None, ts[i + 1] if i + 1 < len(ts) and not ts[i].gap else None
        if b is None or b.cls[:1] not in "NA" or b.person and b.cls[:1] == "V" or a is not None and a.cls[:1] not in "KSB":
            return 0
        hi = clause(ts, i + 1)[1]
        rest = ts[i + 2 : hi] if not b.gap else []
        if rest and rest[0].form in ("را", "رو"):
            return 0
        place = any(self.of_set(b, x) for x in ("container", "setting", "body"))
        if not rest:
            if b.form.endswith("ی") and not place:               # «تو راننده‌ای؟», «تو معلمی»
                return -1
            return int(b.cls[:1] == "N" and b.stem not in self.sets["relative"] and _said_of(b) in ("1s", "1p", "2p"))
        n, end = rest[0], rest[-1]
        owned = b.form not in self.sets["container"] | self.sets["setting"] | self.sets["body"]
        if owned and place:
            if any({x.form, x.stem, x.verb} & self.sets["felt"] for x in rest):
                return -int(b.form.endswith(("ت", "تون")))       # «تو سرت درد می‌کنه؟»
            described = len(rest) == 1 and n.cls[:1] == "A" and not n.person
            return int(not described)
        if n.person == "2s" and n.verb in self.sets["takes"] and len(rest) == 1 and b.cls[:1] == "N" and not self._complete(b):
            return -1
        if place and end.person == "2s" and end.verb == "داشتن" and len(rest) > 1 and n.form in ("چی", "چه", "چند", "چندتا", "چقدر"):
            return 1
        return int(place and not any(x.person for x in rest) and (_said_of(end) in ("1s", "1p", "2p") or n.form in ("چند", "چندتا", "چی", "کی")))

    def _spelled(self, ts: list[Token], i: int) -> str:
        """«دی ان ای», «سی پی یو»: three names of Latin letters in a row are letters, whatever words they are by themselves."""
        names = self.letter_names
        if ts[i].form not in names:
            return ""
        lo = hi = i
        while lo and not ts[lo - 1].gap and ts[lo - 1].form in names:
            lo -= 1
        while hi + 1 < len(ts) and not ts[hi].gap and ts[hi + 1].form in names:
            hi += 1
        return names[ts[i].form] if hi - lo > 1 else ""

    @cached_property
    def letter_names(self) -> dict[str, str]:
        return dict(item.split(":") for item in self.sets.get("letter", ()))

    @staticmethod
    def _verb_next(t: Token, b: Token) -> bool:
        """«بیان ببینن», «بیان برن»: come and see, two verbs of one person side by side; no noun «bayAn» stands before a subjunctive."""
        return t.form in ("بیان", "برن", "بیاین", "بیایم") and b.person in ("1p", "2p", "3p") and any(person_of(r) == b.person for r in t.word.live) and any(r.phones.startswith(("be", "bo", "bi")) and person_of(r) for r in b.word.live)

    def _surname(self, ts: list[Token], i: int) -> bool:
        """«حسن روحانی», «محمد حسن گنجی»: a Persian first name and the family name after it. The word after it must be able to
        be a name, and be neither another first name nor part of the predicate («محمود راضی بود», «احمد تهران رفت», «مریم فارسی بلد است»)."""
        t, b, n = ts[i], ts[i + 1], ts[i + 2] if i + 2 < len(ts) else None
        if t.gap or b.form in self.sets["given"] or b.form in self.sets["given_other"] or b.form in self.sets["title"] or b.form in self.sets["title_ezafe"] or b.form in self.sets["no_family"] or b.cls[:1] not in "ENA" or b.cls == "C":
            return False
        if i and not ts[i - 1].gap and ts[i - 1].cls[:1] == "E" and ts[i - 1].form not in self.sets["given"] | self.sets["given_other"] | self.sets["title"]:
            return False                                         # «روحانی حسن …»: this name is no first one
        if n is not None and not b.gap and (self.is_compound(b, n) or b.cls[:1] != "E" and (n.cls == "C" or n.verb in ("شدن", "کردن", "بودن"))):
            return False
        return b.cls[:1] == "E" or b.form in self.sets["family"] or b.cls[:1] in "NA" and (b.form.endswith(_FAMILY) or any(r.pos == "PROPN" or r.feats.get("AltPOS") == "PROPN" for r in b.word.live) and b.form.endswith("ی"))

    def _lies(self, ts: list[Token], i: int, hi: int) -> bool:
        """«گربه رو دیوار نشسته بود», «فروش رو به کاهش است»: the verb has no object, so «رو» is no mark of one."""
        b = ts[i + 1]
        if b.form == "به":
            end = next((x for x in ts[i + 2 :] if x.person or x.cls in "CSK" or x.gap), None)
            return end is not None and (end.cls == "C" or end.gap != "" and _said_of(end) == "3s" or end.verb in ("رفتن", "داشتن", "آوردن", "نشستن"))
        if b.cls[:1] not in "NED" or b.form.startswith("یاد"):
            return False
        verb = next((x for x in ts[i + 2 : hi + 1] if x.person or x.form in self.sets["lies"]), None)
        if verb is not None and verb.verb == "شدن" and b.cls[:1] == "N" and not self.is_compound(b, ts[i + 2]) and i and ts[i - 1].cls[:1] == "N":
            return not any(x.form in ("را", "رو") for x in ts[i + 1 : hi])       # «برف رو پشت‌بوم آب شد»: to become has no object
        return verb is not None and bool({verb.form, verb.verb} & self.sets["lies"]) and not any(x.form in ("را", "رو") for x in ts[i + 1 : hi])

    def _so(self, t: Token) -> bool:
        """«خوبه», «سرده», «زیاده»: can it be an adjective with the spoken «is»?"""
        return t.form in self.sets["is_so"] or any(tag_of(r) == "A" and r.feats.get("Clitic") == "3Sing" and "Cop" in r.feats.get("CliticRole", "") for r in t.word.live)

    def _your_own(self, ts: list[Token], i: int) -> bool:
        """«حالت خوبه؟», «کارت چطور پیش می‌ره؟»: in speech «حالت» is «your health» more often than «state», unless a determiner
        stands before it or the noun phrase goes on («این حالت», «کارت ملی»)."""
        t, a, b = ts[i], ts[i - 1] if i and not ts[i - 1].gap else None, ts[i + 1] if i + 1 < len(ts) and not ts[i].gap else None
        if len(t.sounds) < 2 or not any(r.feats.get("Clitic") == "2Sing" and r.feats.get("CliticRole") == "Poss" for r in t.word.live) or all(r.feats.get("Clitic") for r in t.word.live):
            return False
        if any(r.phones.endswith("et") and not r.feats.get("Clitic") and x.phones == r.phones[:-2] + "at" for r in t.word.live for x in t.word.live):
            return False                                         # «مامانت»: both are hers
        n = ts[i + 2] if b is not None and not b.gap and i + 2 < len(ts) else None
        if b is not None and b.cls[:1] == "N" and n is not None and n.verb == "کردن" and n.person != "3s":
            return False                                         # «کارت بازی می‌کردیم»: your own would be «کارت رو»
        if any(tag_of(r) in "AB" and not r.feats.get("Clitic") for r in t.word.live) or t.form in self.sets["also_noun"]:
            return False                                         # «درست می‌کنه»: the other word is no noun, and far more frequent
        if a is not None and (a.cls[:1] in "PA" or a.form.endswith("ترین")) or b is not None and (self.is_compound(t, b) or b.form in ("را", "رو") or b.person == "2s" and b.cls[:1] == "V"):
            return False                                         # «با کارت», «گوشت رو بذار», «درست می‌گی» say nothing about whose it is
        if a is not None and (a.cls[:1] in "DM" or a.form in self.sets["determiner"]) or b is not None and b.cls[:1] in "NAE" and not self._so(b) and not _said_of(b) and t.word.ezafe_logit.get("linear", 0.0) > 0:
            return False
        return self.beside_speech or b is not None and self._so(b) or any(self._casual(ts, i)) or any(x.person == "2s" and x.cls[:1] == "V" for j, x in enumerate(ts) if j != i)

    @staticmethod
    def _turns(ts: list[Token], i: int) -> bool:
        """«از این رو», «از همین رو»; «به معلمی رو آوردن», to turn to."""
        a = ts[i - 1] if i and not ts[i - 1].gap else None
        if a is None or i < 2:
            return False
        if a.form in ("این", "آن", "همین", "همان") and ts[i - 2].form == "از" and not ts[i - 2].gap:
            return i < 3 or bool(ts[i - 3].gap) or ts[i - 3].form not in ("یکی", "بعضی", "هیچ‌کدام", "هیچ‌کدوم", "کدام", "کدوم", "هرکدوم")
        if i + 1 == len(ts) or ts[i].gap or ts[i + 1].verb != "آوردن":
            return False
        j = i - 1                                                # back over the noun phrase, to its preposition
        while j and ts[j].cls[:1] in "NAE" and not ts[j - 1].gap and i - j < 4 and (ts[j - 1].cls[:1] not in "NAE" or ts[j - 1].word.ezafe_logit.get("linear", 0.0) > 0):
            j -= 1
        return j < i - 1 and ts[j].form == "به"

    def _marks_object(self, ts: list[Token], i: int) -> bool:
        """«خودش رو پس کشید», «جایی رو پیدا کرد», «اینا رو ولشون کن»: no noun follows that «on» could belong to."""
        a, b, n = ts[i - 1] if i and not ts[i - 1].gap else None, ts[i + 1] if i + 1 < len(ts) and not ts[i].gap else None, ts[i + 2] if i + 2 < len(ts) else None
        if a is not None and b is None:                          # «نه فقط آهنگ آخری رو.»
            return a.cls[:1] == "N" and a.form not in ("پیاده", "زیر", "پشت") and not (i > 1 and not ts[i - 2].gap and ts[i - 2].cls[:1] == "P")
        if a is None or b is None or a.cls[:1] == "P" and a.form not in self.sets["also_noun"] or a.form in ("پیش", "و") or a.form in ("این", "آن", "همین", "همان") and i > 1 and ts[i - 2].form == "از":
            return False                                         # «پیش رو», «پشت و رو», «از این رو»
        if b.form == "به" and not self._beside(ts, i):           # «کتاب رو به مدرسه برد», «توجه همه رو به این جلب کرد»
            k = next((k for k in range(i + 2, len(ts)) if ts[k].person or ts[k].cls in "CSK" or ts[k].gap), 0)
            return bool(ts[k].person) and (ts[k].verb in self.sets["gives"] or k > i + 2 and ts[k].verb == "کردن" and self.is_compound(ts[k - 1], ts[k]))
        if b.form == "در" and i + 2 < len(ts) and ts[i + 2].form == "رو":
            return False                                         # «رو در رو»
        if b.cls == "P" and b.form != "به":                      # «کنترلم رو از دست دادم», but «رو به شمال»
            return True
        if b.person and b.cls[:1] == "V":
            return b.verb not in ("زدن", "آوردن", "کردن", "شدن") # «به کسی رو زدن», «رو آوردن»
        if n is None or b.gap or b.form in ("هم", "تا"):
            return False
        if n.person and n.verb in ("کردن", "دادن", "زدن") and (self.is_compound(b, n) or a.cls[:1] == "N" and b.cls == "N" and b.stem not in self.sets["surface"]):
            return True                                          # «ایران رو چک می‌کردم»
        return b.cls in ("D", "B") and n.cls[:1] not in "N" or bool(n.person) and b.cls[:1] in "ADB" and self.is_compound(b, n)

    @staticmethod
    def _no_ordinal(a: Token | None) -> bool:
        """«یکم صبر کن», «میشه یکم بخوابم»: yekam, a little. The ordinal follows a noun, a name or a number: «قرن بیست و یکم»."""
        return a is None or a.form != "و" and a.cls[:1] not in "NEMX"

    @staticmethod
    def _closes(ts: list[Token], i: int, hi: int) -> bool:
        """Is word i the last of its clause, «گوش بدی و …» included?"""
        return i == hi - 1 or bool(ts[i].gap) or ts[i + 1].form in ("و", "که", "تا", "یا")

    @staticmethod
    def _prefix(ts: list[Token], i: int) -> int:
        """Is a «می» that stands alone the prefix of the verb after it (1), or wine (-1)? «می شد», «می و معشوق»; 0 not known."""
        b = ts[i + 1] if i + 1 < len(ts) else None
        if b is not None and not ts[i].gap and any(r.pos in ("VERB", "AUX") for r in b.word.live):
            return 1
        return -1 if b is None or ts[i].gap in ("", ".") and b.cls[:1] in "NAEKRIPC" else 0

    def _inside(self, ts: list[Token], i: int) -> bool:
        """«بچه‌ها تو حیاط بازی می‌کنند», «کتاب تو کیف من است»: is «تو» tu, in? It is when a noun phrase follows and the verb
        shows that «you» is not the subject. After a noun it can be the possessor («این مشکل تو نیست», «رفتار تو مدرسه را
        تعطیل کرد»): there the noun phrase must be a place or a vessel, and no object."""
        t, a = ts[i], ts[i - 1] if i and not ts[i - 1].gap else None
        j = i + 1
        while j < len(ts) and not ts[j - 1].gap and ts[j].cls[:1] in "DM":
            j += 1
        if t.gap or j >= len(ts) or ts[j - 1].gap or ts[j].cls[:1] not in "NAEX" or a is not None and (a.cls[:1] in "PK" or a.form == "و"):
            return False
        _, hi = clause(ts, j)
        if self._finite_after(ts, j, hi) is None or any(self._second_person(x) for x in ts[i + 1 : hi]):
            return False
        end = j
        while end + 1 < hi and not ts[end].gap and ts[end + 1].cls[:1] in "NAER" and not ts[end + 1].person:
            end += 1
        owned = a is not None and not self._complete(a) and (a.cls[:1] in "NAX" or any(tag_of(r) == "N" for r in a.word.live) or i > 1 and ts[i - 2].cls == "P" and not ts[i - 2].gap)
        if owned and end + 1 < len(ts) and not ts[end].gap and ts[end + 1].form in ("را", "رو"):
            return False
        if a is None or not owned:
            verb = self._finite_after(ts, j, hi)
            return a is not None or ts[j].stem in self.sets["container"] or ts[i + 1].form in DEMONSTRATIVE or verb is not None and verb.person[:1] in ("1", "2") or self._complete(ts[j])
        r = ts[j].word.readings[ts[j].sounds[0].readings[0]] if ts[j].sounds else None
        if r is not None and r.feats.get("Clitic", "2Sing") != "2Sing" and a.stem not in self.sets["relative"]:
            return True                                          # «شیمی تو زندگیمون مهمه»: the noun has its possessor
        return ts[j].stem in self.sets["container"] and a.stem not in self.sets["relative"] and not (j + 1 < hi and self.is_compound(ts[j], ts[j + 1]))

    @staticmethod
    def _second_person(t: Token) -> bool:
        return any(r.feats.get("Person") == "2" and r.feats.get("Number") == "Sing" or r.feats.get("Clitic") == "2Sing" for r in t.word.live)

    @staticmethod
    def _complete(t: Token) -> bool:
        """«پدرم», «کتابی»: a noun that has its possessor, or an indefinite one, takes no other."""
        r = t.word.readings[t.sounds[0].readings[0]] if t.sounds else None
        return r is not None and (bool(r.feats.get("Clitic")) or r.feats.get("Ye") == "i")

    def _phrase(self, ts: list[Token], i: int) -> bool:
        """Are words i and i + 1 in a unit or the name of a state that is one phrase? «چند سالِ نوری», «ایالاتِ متحده‌یِ آمریکا»."""
        for name, size in (("unit", 2), ("state", 3)):
            for lo in range(max(0, i + 2 - size), i + 1):
                part = ts[lo : lo + size]
                counted = lo > 0 and (ts[lo - 1].cls[:1] == "M" or ts[lo - 1].form in ("چند", "هر", "یک"))
                if len(part) == size and (name == "state" or counted) and not any(x.gap for x in part[:-1]) and "_".join(x.form for x in part) in self.sets[name]:
                    return True
        return False

    def _larger_part(self, ts: list[Token], i: int) -> bool:
        """«بیشترِ وقتمون تلف شد», «اکثرِ دوستانم»: a part of what somebody has, not more of an action («بیشتر کمکم کن»)."""
        t, b = ts[i], ts[i + 1]
        if t.form not in ("بیشتر", "اکثر", "تمام") or not b.sounds or i + 2 < len(ts) and not b.gap and self.is_compound(b, ts[i + 2]):
            return False
        r = b.word.readings[b.sounds[0].readings[0]]
        if not r.feats.get("Clitic") or tag_of(r) != "N":
            return False
        return t.form != "بیشتر" or r.lemma in self.sets["divisible"] or b.stem in self.sets["divisible"] or f"{ZWNJ}ها" in b.form

    def _each(self, ts: list[Token], i: int) -> bool:
        """«تک تکِ اعضا», «یکایکِ ما»; not «تک تک آمدند»."""
        t, b = ts[i], ts[i + 1]
        if t.form not in self.sets["each"] and not (t.form == "تک" and i and ts[i - 1].form == "تک" and not ts[i - 1].gap):
            return False
        return b.cls[:1] in "NDR" and not b.person and not (i + 2 < len(ts) and not b.gap and self.is_compound(b, ts[i + 2]))

    def _equation(self, ts: list[Token], i: int) -> bool:
        """«مشکل گرانی است»: one noun is the other. With another subject it is noun and adjective: «ایران کشور پهناوری است»."""
        first = i == 0 or bool(ts[i - 1].gap) or ts[i - 1].cls[:1] in "KSCV"
        return first and i + 2 < len(ts) and ts[i + 2].cls == "C"

    def _closes_clause(self, ts: list[Token], i: int) -> bool:
        """After an object with را the clause needs its verb. Is word i the last that can be it? «پشه را کشتی؟», «پشه را کشتی و
        پنجره را نبستی»; not «او را کشتی نجات داد», «او را کشتی و هواپیما نجات داد»."""
        t = ts[i]
        if i + 1 == len(ts) or t.gap and t.gap not in "«»()" or ts[i + 1].cls == "S" or ts[i + 1].form == "که":
            return True
        if ts[i + 1].form != "و" or i + 2 == len(ts):
            return False
        who = {person_of(r) for r in t.word.live} - {""}
        for x in ts[i + 2 :]:                                    # the second clause has an object of its own, or the same subject
            if x.form in ("را", "رو") or x.person in who:
                return True
            if x.person or x.gap:
                break
        return False

    @staticmethod
    def _no_sum(ts: list[Token], i: int) -> bool:
        """«پنج ضرب در ده می‌شود پنجاه», «یک در ده»: the number is a number."""
        sums = ("ضرب", "تقسیم", "ضربدر")
        return not (i > 1 and ts[i - 2].cls == "M") and not any(x.form in sums for x in ts[max(0, i - 3) : i + 3])

    def _nominative(self, ts: list[Token], j: int) -> bool:
        """Is the pronoun a subject: no preposition or possible ezafe before it, no را after it?"""
        a = ts[j - 1] if j else None
        b = ts[j + 1] if j + 1 < len(ts) else None
        if b is not None and b.form in ("را", "رو"):
            return False
        return a is None or bool(a.gap) or a.cls[:1] in "KSBVCIM" or a.form in ("هم", "نیز", "را", "رو")

    def ezafe_rules(self, ts: list[Token], i: int) -> Iterator[str]:
        t = ts[i]
        b = ts[i + 1] if i + 1 < len(ts) else None
        if b is None or t.gap in _CLOSED_MARK:
            return
        if t.form in self.sets["that_ezafe"] and not t.gap and (b.form in THAT or b.form in DEMONSTRATIVE and not b.gap and i + 2 < len(ts) and ts[i + 2].form == "که"):
            yield "e.that"
        if t.form in ("حداکثر", "حداقل", "دست‌کم") and b.cls[:1] == "M":
            yield "e.at_most"
        if self._larger_part(ts, i):
            yield "e.larger_part"
        if self._each(ts, i):
            yield "e.each"
        if self._phrase(ts, i) or not t.gap and (t.form, b.form) in self.phrase_sounds:
            yield "e.phrase"
        if self._object_owner(ts, i):
            yield "e.object_owner"
        r = t.word.readings[t.sounds[0].readings[0]] if t.sounds else None
        name = b.cls.startswith("E")
        surname = t.form in self.sets["given"] and self._surname(ts, i)
        date = self._date(ts, i)
        if date:
            yield "e.date"
        elif b.form in self.sets["daypart"] and self._clock_time(ts, i):
            yield "e.hour"
        elif t.cls == "M" and b.cls[:1] in "NAEM":
            yield "e.number"
        if t.form == "ساعت" and b.cls == "M" and not (i and ts[i - 1].cls == "M"):
            yield "e.clock"
        if t.form in self.sets["quantity"] and b.cls[:1] in "NE":
            yield "e.quantity"
        if t.cls[:1] == "E" and not name and not surname and b.cls[:1] in "NAX" and self._opens_clause(ts, i):
            yield "e.name_first"
        if t.form in self.sets["also_noun"] or b.form in self.sets["also_noun"]:
            yield "e.particle_noun"
        if surname:
            yield "e.given_surname"
        elif "E" in b.cls and (t.form in self.sets["foreign_given"] or any(x.feats.get("GivenName") == "Foreign" for x in t.word.live)):
            yield "e.foreign_name"
        if name:
            if t.form in self.sets["title"]:
                yield "e.title"
            elif t.form in self.sets["title_ezafe"]:
                yield "e.title_link"
            elif t.form in self.sets["place_kind"]:
                yield "e.place"
            elif t.cls == "E" and r is not None and r.phones[-1:] in VOWELS:
                yield "e.name_vowel"
        if self.is_compound(t, b) or (b.cls[:1] in "NA" and b.form.endswith(("ن", "ه")) and self._participle(t, b)):
            yield "e.light"
        firsts = self._first_parts(b.form)
        if t.form in firsts:
            yield "e.compound"
        elif len(firsts) >= PRODUCTIVE and any(is_stem(r) for r in b.word.live):
            yield "e.second_part"
        if t.form.endswith("ترین"):
            yield "e.superlative"
        if r is not None and (r.feats.get("Ye") == "i" or r.feats.get("Clitic")) and t.cls[:1] == "N":
            yield "e.indefinite"
        elif t.cls[:1] == "N" and b.cls[:1] == "A" and b.sounds and not (i and ts[i - 1].form in DEMONSTRATIVE) and not self._equation(ts, i):
            q = b.word.readings[b.sounds[0].readings[0]]
            if q.pos == "ADJ" and q.feats.get("Ye") == "i":
                yield "e.indefinite_adjective"
        if b.form in self.pronouns and t.cls[:1] == "N":
            yield "e.pronoun"
        n = ts[i + 2] if i + 2 < len(ts) else None
        inside = i > 0 and not ts[i - 1].gap and ts[i - 1].word.ezafe_logit.get("linear", 0.0) > 0      # «دوره‌ی آموزشِ آشپزی»
        if n is not None and not inside and not t.gap and not b.gap and t.cls == b.cls == "N" and n.verb == "کردن" and self.is_compound(b, n) and not self.is_compound(t, n):
            yield "e.light_object"                               # «کارت | بازی می‌کنن», «متن | ترجمه می‌کنه»; not «احساسِ غم می‌کنه»
        if self._so(b) and any(x.feats.get("CliticRole") == "Poss" for x in t.word.live) or r is not None and r.feats.get("CliticRole") == "Poss" and ( b.cls[:1] == "A" and n is not None and n.cls == "C" and not b.gap):
            yield "e.your_state"                                 # «حالت خوبه؟», «حالم بد است»: subject and predicate
        if self._surname_subject(ts, i):
            yield "e.surname_subject"
        if self._pronoun_owner(ts, i):
            yield "e.pronoun_owner"
        if t.cls[:1] in "ANB" and (b.form in self.pronouns or b.form in DEMONSTRATIVE):
            owner = self._owner(ts, i)
            if owner:
                yield "e.possessor" if owner > 0 else "e.no_possessor"
        if b.form in DEMONSTRATIVE and self._dated(ts, i):
            yield "e.date_of_this" if i + 2 < len(ts) and ts[i + 2].stem in self.sets["time"] else "e.date_then_this"
        if t.form in ("بدون", "بین", "زیر", "کنار", "پشت", "مثل", "مانند", "طبق", "درباره", "پیش", "نزد", "ضد", "طی", "سوی", "داخل", "بیرون"):
            yield "e.preposition"

    def _owner(self, ts: list[Token], i: int) -> int:
        """«صدای بلندِ او را شنیدم»: is the pronoun after noun and adjective their possessor? 1 yes, -1 no, 0 not certain.

        It is when it cannot be anything else: the person of the verb shows that neither the pronoun nor the noun is the
        subject. «صدای بلند او را ترساند» has two readings. Before «او را» a phrase of time has ended, «هفته گذشته | او را
        دیدم», and one with a preposition, «در بازار شلوغ | او را دیدم», unless that is a part of the object: «یکی از
        دوستان قدیمیِ او را دیدم»."""
        head = i
        while head and not ts[head - 1].gap and ts[head - 1].cls[:1] in "NAEMX" and ts[head - 1].word.ezafe_logit.get("linear", 0.0) > 0:
            head -= 1
        if ts[head].cls[:1] != "N" or head == i or ts[i].gap or ts[i].form in self.sets["address"]:
            return 0
        occasion = ts[i].form in self.sets["occasion"]
        time = ts[head].stem in self.sets["time"] or occasion and ts[head].stem in self.sets["turn"]
        portion = ts[head].stem in self.sets["portion"] and ts[i + 1].form in DEMONSTRATIVE      # «فصل دومِ این کتاب را خواندم»
        if not time and not portion and occasion:       # «جلسه قبل | او را ندیدم», «خانه قبلِ او را ندیدم»
            return 0
        b, after = ts[i + 1], ts[i + 2] if i + 2 < len(ts) else None
        if after is None or b.gap or after.form == "و" or b.form == "تو" and after.cls[:1] in "NEAD":     # «تو پارک»: in
            return 0
        _, hi = clause(ts, i + 1)
        verb = next((x.person for x in ts[i + 2 : hi] if x.person), "")
        governed = head > 0 and ts[head - 1].cls == "P" and not ts[head - 1].gap
        part = governed and head > 1 and ts[head - 1].form == "از" and ts[head - 2].form in self.sets["part"]
        attribute = ts[i].cls[:1] == "A"
        if b.form in DEMONSTRATIVE:                              # «کتاب جدیدِ این نویسنده را خواندم»
            return int(attribute and verb[:1] in ("1", "2") and not governed and not time and any(x.form in ("را", "رو") for x in ts[i + 2 : hi]))
        if after.form in ("را", "رو"):
            topic = governed and not part and head > 1 and (self._indefinite(ts[head - 2]) or ts[head - 2].cls == "A" and ts[head - 2].form.endswith("ی")) and clause(ts, i)[0] == head - 2
            if topic and verb[:1] in ("1", "2"):                 # «کتابی درباره زندگی سختِ او را خواندم»: the noun is no subject
                return 1
            if time or governed and not part:
                return -int(time or attribute and not (head > 1 and ts[head - 2].cls[:1] in "NAR" and not ts[head - 2].gap))
            return int(attribute and verb[:1] in ("1", "2"))
        if not verb:
            return 0
        person = self.pronouns[b.form]
        return -int(time) if verb == person else int(attribute and verb[0] != person[0] and not time)

    @staticmethod
    def _indefinite(t: Token) -> bool:
        return any(r.pos == "NOUN" and r.feats.get("Ye") == "i" for r in t.word.live)

    def _surname_subject(self, ts: list[Token], i: int) -> bool:
        """«وارن بافت | پولدار است», «جورج بست | فوتبالیست بود»: the name opens the clause, and all that follows is what the person
        is. With an adjective and more after it the name may go on: «جان اسمیتِ آمریکایی رئیس است»."""
        t, b = ts[i], ts[i + 1]
        if t.gap or b.cls[:1] not in "NA" or not any(r.feats.get("Surname") == "Foreign" for r in t.word.live):
            return False
        lo, hi = clause(ts, i)
        k = i
        while k > lo and any(r.feats.get("GivenName") == "Foreign" or r.pos == "PROPN" for r in ts[k - 1].word.live):
            k -= 1
        end = next((j for j in range(i + 1, hi) if ts[j].cls == "C" or ts[j].verb in ("بودن", "شدن") and ts[j].person or _said_of(ts[j]) or self._so(ts[j])), -1)
        if k > lo or end < 0 or any(x.person or x.form in ("را", "رو") for x in ts[i + 1 : end]):
            return False
        return b.cls[:1] == "N" or end <= i + 2

    def _pronoun_owner(self, ts: list[Token], i: int) -> bool:
        """«خواهرِ تو این لباس رو دوخت»: a noun opens the clause, a pronoun follows, and the verb speaks of somebody else."""
        t, b, after = ts[i], ts[i + 1], ts[i + 2] if i + 2 < len(ts) else None
        if t.cls[:1] != "N" or t.gap or b.gap or after is None or b.form not in self.pronouns or after.form in ("را", "رو", "هم", "و", "که"):
            return False
        if t.stem in self.sets["time"] or t.form in self.sets["daypart"] | self.sets["today"] | self.sets["address"] or self._indefinite(t):
            return False
        lo, hi = clause(ts, i)
        if lo != i or b.form == "تو" and not (after.cls[:1] == "D" and any(x.form in ("را", "رو") for x in ts[i + 3 : i + 5])):     # «خواهر تو این اتاق خوابید»: in
            return False
        verb = self._finite_after(ts, i + 1, hi)
        return verb is not None and verb.person in ("3s", "3p") and self.pronouns[b.form][0] in "12" and t.word.readings[t.sounds[0].readings[0]].feats.get("Clitic") is None

    def _object_owner(self, ts: list[Token], i: int) -> bool:
        """«فضای بازِ پارک را دوست دارم», «کتاب جدیدِ استاد را خواندم»: noun, adjective, noun, را and a verb of the first or
        second person. The first noun is not the subject, so all is one object; not after a preposition («در فضای باز | کتاب را
        خواندم») and not a time («هفته گذشته | کتاب را خواندم»)."""
        if not 0 < i < len(ts) - 2:
            return False
        head, t, b = ts[i - 1], ts[i], ts[i + 1]
        r = head.word.readings[head.sounds[0].readings[0]] if head.sounds else None
        adjective = t.cls[:1] == "A" or r is not None and bool(r.feats.get("Ezafe")) and any("ADJ" in (x.pos, *x.feats.get("AltPOS", "").split("|")) for x in t.word.live)
        if head.gap or t.gap or b.gap or not adjective or head.cls[:1] != "N" or b.cls[:1] not in "NE" or ts[i + 2].form not in ("را", "رو"):
            return False
        if head.word.ezafe_logit.get("linear", 0.0) <= 0 and not (r is not None and r.feats.get("Ezafe")) or t.form in self.sets["occasion"] or head.stem in self.sets["time"] | self.sets["turn"]:
            return False
        if i > 1 and not ts[i - 2].gap and (ts[i - 2].cls[:1] not in "RKSB" or ts[i - 2].form == "و"):
            return False
        _, hi = clause(ts, i + 1)
        return next((x.person for x in ts[i + 3 : hi] if x.person), "")[:1] in ("1", "2")

    def _dated(self, ts: list[Token], i: int) -> bool:
        """«در قرن نهم | این شهر», «در آبان | این جاده», «شنبه | آن قرارداد»: the date is complete, unless a longer
        time follows («خردادِ این سال»). Not every ordinal is a date: «فصل دومِ این کتاب», «جلسه دوم»."""
        t = ts[i]
        if t.form in self.sets["month"]:
            return t.form not in self.sets["month_or_word"] or i > 0 and ts[i - 1].cls == "M"
        if t.form.endswith("شنبه") or t.form == "جمعه":
            return True
        k = i
        while k and not ts[k - 1].gap and (ts[k - 1].cls == "M" or ts[k - 1].form == "و"):
            k -= 1
        if not k or t.gap:
            return False
        return ts[k - 1].form == "سال" and t.cls == "M" or k == i and ts[k - 1].form in ("قرن", "سده") and t.form.endswith("م")

    def _date(self, ts: list[Token], i: int) -> bool:
        """«پنجِ تیرِ هزار و …», «خردادِ سالِ گذشته»: day, month and year are linked. «تیر» alone is also a bullet."""
        t, b = ts[i], ts[i + 1]
        months = self.sets["month"]
        if b.form in months:
            return t.cls == "M" and (i + 2 == len(ts) or ts[i + 2].cls == "M" or ts[i + 2].form in ("سال", "ماه") or b.form not in self.sets["month_or_word"])
        if t.form not in months:
            return False
        dated = i > 0 and ts[i - 1].cls == "M" or t.form not in self.sets["month_or_word"]
        return dated and (b.form in ("سال", "ماه") or b.cls == "M" and (b.form.startswith("هزار") or b.form == "دو"))

    def _clock_time(self, ts: list[Token], i: int) -> bool:
        """«ساعت پنجِ عصر», «یک و نیمِ بعدازظهر», not «دو شب» (two nights)."""
        t = ts[i]
        if t.form in ("نیم", "ربع"):
            return i > 1 and ts[i - 1].form in ("و", "به")
        return t.cls == "M" and any(x.form == "ساعت" for x in ts[max(0, i - 4) : i])

    def _opens_clause(self, ts: list[Token], i: int) -> bool:
        """The word is where a subject stands, and a verb is still to come: «رضا | معلم است»."""
        lo, hi = clause(ts, i)
        return lo == i and any(x.person or x.cls == "C" for x in ts[i + 1 : hi])

    def _participle(self, t: Token, b: Token) -> bool:
        """«شرکت کردن», «انجام شده»: the compound in a form that is no finite verb."""
        verbs = self._light_of(t)
        if not verbs:
            return False
        if b.form in verbs:
            return True
        return any(r.lemma in verbs for r in b.word.live[:2] if r.feats.get("VerbForm") in ("Inf", "Part"))


def _said_of(t: Token) -> str:
    """The person of the «am, are» at the end of a word that is no verb: «منتظرم» 1s, «اتاقیم» 1p."""
    r = t.word.readings[t.sounds[0].readings[0]] if t.sounds else None
    if r is None or person_of(r) or "Cop" not in r.feats.get("CliticRole", ""):
        return ""
    return {"1Sing": "1s", "2Sing": "2s", "3Sing": "3s", "1Plur": "1p", "2Plur": "2p", "3Plur": "3p"}.get(r.feats.get("Clitic", ""), "")


def _is_so(t: Token) -> bool:
    """«مهمه», «خوبه»: an adjective with the spoken «is»."""
    r = t.word.readings[t.sounds[0].readings[0]] if t.sounds else None
    return r is not None and tag_of(r) == "A" and r.feats.get("Clitic") == "3Sing" and r.register == "colloquial"


def _only_verb(t: Token) -> bool:
    """A finite verb that is nothing else: not «ساختن», «بیان», nor the second part of «روش شناسی»."""
    return bool(t.person) and all(tag_of(r) in "VC" for r in t.word.live if r.scores.get("lex", 0.0) > -4) and not any(
        r.feats.get("Tense") == "Pres" and r.feats.get("Mood", "Ind") == "Ind" and r.feats.get("Aspect") != "Imp" for r in t.word.live[:1])


def clause(ts: list[Token], i: int) -> tuple[int, int]:
    """The bounds of the clause around word i: a mark, a conjunction, or the word after a finite verb."""
    lo = i
    while lo > 0:
        x = ts[lo - 1]
        if x.gap and x.gap not in "«»()" or x.person or x.cls in ("C", "S") or x.form in ("و", "که", "یا"):
            break
        lo -= 1
    hi = i + 1
    while hi < len(ts):
        x = ts[hi - 1]
        if x.gap and x.gap not in "«»()" or ts[hi].cls == "S" or ts[hi].form in ("که",) or (hi - 1 != i and (x.person or x.cls == "C")):
            break
        hi += 1
    return lo, hi
