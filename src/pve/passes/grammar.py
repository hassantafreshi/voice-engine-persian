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

from collections.abc import Iterator
from dataclasses import replace
from functools import cached_property
from pathlib import Path

import numpy as np

from ..ir import Reading
from ..phonemes import VOWELS
from . import tense
from .linear import level
from .view import ZWNJ, Token, View, is_stem, person_of, sound_of, tag_of

DATA = Path(__file__).resolve().parents[1] / "data"

# rule -> weight in log-odds. "r." rules speak about a reading, "e." rules about an ezafe.
RULES: dict[str, float] = {
    "r.agree": 1.5, "r.disagree": -2.0, "r.last_verb": 1.5, "r.last_no_verb": -0.5, "r.verb_before_verb": -1.0,
    "r.object_verb": -4.0, "r.object_noun": 0.5, "r.governed_verb": -2.5, "r.counted": 2.5, "r.after_counter": 1.5,
    "r.number_alone": -1.0, "r.title_name": 1.5, "r.place_name": 1.5, "r.light_noun": 0.5, "r.neither_nor": 2.5,
    "r.preposition_open": -2.0, "r.preposition_closed": 0.7, "r.colloquial": 1.5, "r.colloquial_alone": -0.7,
    "r.light_verb": 1.5, "r.subject": 1.0, "r.no_subject": -1.5, "r.particle": -1.5,
    "e.number": -2.0, "e.title": -2.5, "e.title_link": 2.0, "e.place": 2.0, "e.name_vowel": -2.0, "e.light": -1.5, "e.superlative": -1.5,
    "e.indefinite": -1.5, "e.pronoun": 1.0, "e.preposition": 0.5,
    "e.clock": 2.0, "e.quantity": 1.0, "e.name_first": -1.0, "e.hour": 3.0, "e.date": 3.0, "e.compound": -3.0, "e.second_part": -1.0, "e.particle_noun": -2.0,
    "e.possessor": 3.5, "e.no_possessor": -3.0, "e.date_then_this": -3.0, "e.date_of_this": 4.0,
    "r.compound": 4.0, "r.after_object": 3.0, "r.place_number": 2.0, "e.indefinite_adjective": 2.0,
    "r.inside": 6.0, "r.prefix": 12.0, "r.no_prefix": 6.0, "r.me_and_you": 4.0, "r.phrase": 5.0,
    "r.tense_progressive": 8.0, "r.tense_adverb": 4.0, "r.tense_joined": 4.0, "r.tense_but_now": 5.0, "r.tense_no_modal": 2.0,
    "r.tool": 5.0, "r.subject_of": 5.0, "r.transitive": 6.0, "r.when": 2.5, "r.around": 3.0,
    "e.that": 9.0, "e.larger_part": 5.0, "e.each": 6.0, "e.at_most": -5.0, "e.phrase": 8.0, "e.object_owner": 3.0,
}
PRODUCTIVE = 8                                    # a second part with so many first parts also makes new compounds
_NOMINAL = frozenset("NAEMRDLX")
DEMONSTRATIVE = frozenset(["این", "آن"])
THAT = frozenset(["اینکه", "آنکه"])
_CLOSED_MARK = frozenset(",;:…/)»")              # an ezafe cannot cross these; it may cross an opening quotation mark


class Grammar:
    def __init__(self, data: Path | str = DATA, rules: dict[str, float] | None = None):
        self.data = Path(data)
        self.rules = RULES | (rules or {})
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
    def pairs_of(self) -> dict[str, dict[str, frozenset[str]]]:
        """The lists "verb:word,word …" by name and verb."""
        return {name: {verb: frozenset(ws.split(",")) for verb, _, ws in (item.partition(":") for item in self.sets.get(name, ()))} for name in ("verb_tool", "verb_subject")}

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
            for j in range(lo, i):
                x = ts[j]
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

    def _asks_when(self, ts: list[Token], i: int, verb: str) -> bool:
        """«کی اومدی؟», «شما کی می‌روید؟»: with a verb of the first or second person «کی» is no subject, so it is key; not
        «با کی اومدی», «کی را دیدی», «کی هستی»."""
        b = ts[i + 1] if i + 1 < len(ts) else None
        if ts[i].form != "کی" or b is None or ts[i].gap or verb[:1] not in ("1", "2") or b.form in ("را", "رو", "و"):
            return False
        _, hi = clause(ts, i)
        end = next((x for x in ts[i + 1 : hi] if x.person), None)
        return end is not None and end.cls != "C" and end.stem not in ("شدن", "بودن") and not (i and not ts[i - 1].gap and ts[i - 1].cls[:1] in "PN" and ts[i - 1].word.ezafe_logit.get("linear", 0.0) > -3)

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
        return verb.stem in self._light_of(noun)

    def _light_of(self, noun: Token) -> frozenset[str]:
        """«شکست» is filed under شکستن, its reading as a verb being the more frequent one."""
        return self.light.get(noun.form) or (self.light.get(noun.stem) if noun.person else None) or frozenset()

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
        if r.feats.get("CliticRole") == "Cop":               # «خوبن» they are good, «معمولن» for معمولاً: no head of a phrase
            return False
        return not (nxt.form in self.sets["no_ezafe_before"] and b in "PIOK" and nxt.form not in nouns)

    # -------------------------------------------------------------------------------------- evidence
    def annotate(self, view: View) -> dict[int, list[str]]:
        """Write the evidence; return the rules that fired per word, for `explain`."""
        fired: dict[int, list[str]] = {}
        ts = view.tokens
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
        casual = any(x.form in self.sets["colloquial"] or x.sounds and all(x.word.readings[k].register == "colloquial" for k in x.sounds[0].readings)
                     for j, x in enumerate(ts) if j != i) if any(r.register == "colloquial" for r in t.word.readings) else None
        verb = next((x.person for x in ts[i + 1 : hi] if x.person), "")
        particle = bool(t.sounds) and tag_of(t.word.readings[t.sounds[0].readings[0]]) in "PKSRDI" and t.sounds[0].lex > -0.05
        object_ = b is not None and not t.gap and b.form in ("را", "رو") and "R" not in b.cls
        governed = a is not None and not a.gap and (a.cls == "P" or a.form in ("این", "آن", "هر", "یک", "چند", "همین", "همان"))
        inside = self._in_compound(ts, i)
        after_object = a is not None and not a.gap and a.form in ("را", "رو") and "R" not in a.cls and self._closes_clause(ts, i)
        uncounted = b is None or t.gap or b.cls[:1] not in "NAM" or i + 2 < len(ts) and not b.gap and self.is_compound(b, ts[i + 2])
        in_place = uncounted and governed and a is not None and (a.form in ("در", "توی", "داخل") or a.form in DEMONSTRATIVE) and self._no_sum(ts, i)
        in_phrase = sound_of(t.sounds, self.phrase_sounds.get((t.form, b.form), "")) if b is not None and not t.gap else -1
        within = t.form == "تو" and self._inside(ts, i)
        me_and = t.form == "تو" and a is not None and not a.gap and a.form == "و" and i > 1 and not ts[i - 2].gap and ts[i - 2].form in self.pronouns
        prefix = self._prefix(ts, i) if t.form in ("می", "نمی") else 0
        lemmas = self._verb_rules(ts, i, lo) if t.cls[:1] == "V" else {}
        when_ = self._asks_when(ts, i, verb)
        noun, verbs = self.noun_verbs.get(t.form, ("", frozenset()))
        around = sound_of(t.sounds, noun) if verbs and b is not None and not t.gap and b.cls[:1] in "NE" and any(x.person and x.stem in verbs for x in ts[i + 2 : hi]) else -1
        times = list(tense.evidence(ts, i, self.sets, self.is_compound)) if tense.two_tenses(t) else ()
        for n, s in enumerate(t.sounds):
            for k in s.readings:
                r = t.word.readings[k]
                for rule, when in times:
                    if tense.tense_of(r) == when:
                        yield k, rule
                if r.lemma in lemmas and person_of(r):
                    yield k, lemmas[r.lemma]
                if when_ and tag_of(r) == "B":
                    yield k, "r.when"
                if n == around:
                    yield k, "r.around"
                if within and tag_of(r) == "P":
                    yield k, "r.inside"
                if me_and and tag_of(r) == "R":
                    yield k, "r.me_and_you"
                if prefix and (prefix > 0) == (tag_of(r) == "I") and (prefix > 0 or r.phones == "mey"):
                    yield k, "r.prefix" if prefix > 0 else "r.no_prefix"
                if n == in_phrase:
                    yield k, "r.phrase"
                if n == inside:
                    yield k, "r.compound"
                tag, who = tag_of(r), person_of(r)
                if casual is not None and r.register == "colloquial":
                    yield k, "r.colloquial" if casual else "r.colloquial_alone"
                if particle and s is not t.sounds[0] and tag not in "PKSRDI":
                    yield k, "r.particle"
                if tag == "R" and verb and len(t.sounds) > 1 and self._nominative(ts, i) and (person := self.pronouns.get(t.form) or "3s" * (t.form in self.sets["question"])):
                    yield k, "r.subject" if verb == person else "r.no_subject"
                if who and a is not None and not a.gap and r.lemma in self._light_of(a):
                    yield k, "r.light_verb"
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
        if not any(x.person or x.cls == "C" for x in ts[j + 1 : hi]) or any(self._second_person(x) for x in ts[i + 1 : hi]):
            return False
        end = j
        while end + 1 < hi and not ts[end].gap and ts[end + 1].cls[:1] in "NAER" and not ts[end + 1].person:
            end += 1
        owned = a is not None and not self._complete(a) and (a.cls[:1] in "NAX" or any(tag_of(r) == "N" for r in a.word.live) or i > 1 and ts[i - 2].cls == "P" and not ts[i - 2].gap)
        if owned and end + 1 < len(ts) and not ts[end].gap and ts[end + 1].form in ("را", "رو"):
            return False
        if a is None or not owned:
            return a is not None or ts[j].stem in self.sets["container"] or ts[i + 1].form in DEMONSTRATIVE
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
        if t.cls[:1] == "E" and not name and b.cls[:1] in "NAX" and self._opens_clause(ts, i):
            yield "e.name_first"
        if t.form in self.sets["also_noun"] or b.form in self.sets["also_noun"]:
            yield "e.particle_noun"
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
            if time or governed and not part:
                return -int(time or attribute and not (head > 1 and ts[head - 2].cls[:1] in "NAR" and not ts[head - 2].gap))
            return int(attribute and verb[:1] in ("1", "2"))
        if not verb:
            return 0
        person = self.pronouns[b.form]
        return -int(time) if verb == person else int(attribute and verb[0] != person[0] and not time)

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
