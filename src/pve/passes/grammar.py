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
from functools import cached_property
from pathlib import Path

from ..ir import Reading
from ..phonemes import VOWELS
from .view import Token, View, person_of, tag_of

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
    "e.hour": 3.0, "e.particle_noun": -2.0,
}
_NOMINAL = frozenset("NAEMRDLX")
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
        if a in "VCKS" or b in "VCKS":
            return False
        return not (nxt.form in self.sets["no_ezafe_before"] and b in "PIOK" and nxt.form not in nouns)

    # -------------------------------------------------------------------------------------- evidence
    def annotate(self, view: View) -> dict[int, list[str]]:
        """Write the evidence; return the rules that fired per word, for `explain`."""
        fired: dict[int, list[str]] = {}
        ts = view.tokens
        for i, t in enumerate(ts):
            readings = t.word.readings
            if len(readings) > 1:
                found: dict[int, list[str]] = {}
                for k, rule in self.reading_rules(ts, i):
                    found.setdefault(k, []).append(rule)
                for s in t.sounds:
                    for k in s.readings:
                        readings[k].scores["grammar"] = sum(self.rules[x] for x in found.get(k, ()))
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
        for s in t.sounds:
            for k in s.readings:
                r = t.word.readings[k]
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
                    elif b is None or b.cls[:1] not in "NAM":
                        yield k, "r.number_alone"
                if tag == "E" and a is not None and not a.gap:
                    if a.form in self.sets["title"] or a.form in self.sets["title_ezafe"]:
                        yield k, "r.title_name"
                    elif a.form in self.sets["place_kind"]:
                        yield k, "r.place_name"
                if b is not None and not t.gap and tag == "N" and b.person and self.is_compound(t, b):
                    yield k, "r.light_noun"
                if t.form == "نه" and tag == "I" and any(x.form == "نه" for j, x in enumerate(ts) if j != i):
                    yield k, "r.neither_nor"
                if tag == "P" and r.pos == "ADP" and len(t.sounds) > 1:
                    yield k, "r.preposition_open" if b is None or t.gap or b.cls[:1] in "VCKSP" or b.form in ("را", "رو", "هم") else "r.preposition_closed"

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
        r = t.word.readings[t.sounds[0].readings[0]] if t.sounds else None
        name = b.cls.startswith("E")
        if t.cls == "M" and b.form in self.sets["daypart"] and i and ts[i - 1].form == "ساعت":
            yield "e.hour"
        elif t.cls == "M" and b.cls[:1] in "NAEM":
            yield "e.number"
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
        if t.form.endswith("ترین"):
            yield "e.superlative"
        if r is not None and (r.feats.get("Ye") == "i" or r.feats.get("Clitic")) and t.cls[:1] == "N":
            yield "e.indefinite"
        if b.form in self.pronouns and t.cls[:1] == "N":
            yield "e.pronoun"
        if t.form in ("بدون", "بین", "زیر", "کنار", "پشت", "مثل", "مانند", "طبق", "درباره", "پیش", "نزد", "ضد", "طی", "سوی", "داخل", "بیرون"):
            yield "e.preposition"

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
