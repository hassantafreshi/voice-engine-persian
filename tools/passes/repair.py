"""Labels of the corpus that were given without looking at the sentence.

HomoRich was romanised by a machine. For some spellings it knows one reading only: «بهت» is boht (astonishment) 170 times
and behet (to you) three times, «تو» is mostly «you» where it means «in», and a verb with one spelling for two tenses gets
its present («دیروز … می‌برد»). A scorer learns the wrong usual reading from them. Repairs, used by prep.py:

  * `Repair.label`: where a rule of the grammar pass that is nearly certain (`SURE`) asks for another reading, the sample
    gets that one. Where nothing tells whether the «تو» of a spoken sentence is «you», it is left out.
  * The tense of a two-tense verb is not learned from the words around it: they do not tell, and those rows whose tense is
    certain are mostly past. The sample is left out; where another verb has the same spelling («می‌برد» cuts), it teaches the
    verb, with a tense drawn by its frequency.
  * `restyled`: the written language keeps apart what the spoken spelling merges. «توی» gives a sentence with «تو» in,
    «روی» one with «رو» on, «را» one with «رو» for the object; their labels are certain.
"""
from __future__ import annotations

import math
import random
import re

from pve.passes import tense
from pve.passes.view import Token, View, person_of, tag_of

SURE = frozenset({
    "r.with_pronoun", "r.light_object", "r.yours", "r.goal", "r.inside", "r.phrase", "r.setting", "r.second_object", "r.when_subject",
    "r.me_and_you", "r.object_of"})
LEAST = 3.0                                      # the rules must prefer a sound by so much
SPOKEN = {"توی": ("تو", "tu"), "روی": ("رو", "ru"), "را": ("رو", "ro")}
RATE = {"توی": 1.0, "روی": 0.03, "را": 0.015}     # part of the sentences with the word that is restyled


def suspect(t: Token) -> bool:
    """Is it worth asking the rules about this word?"""
    if len(t.sounds) < 2:
        return False
    return t.form in ("تو", "رو", "کی") or bool(tense.two_tenses(t)) or any(r.feats.get("Clitic") for r in t.word.live)


def rare(t: Token) -> bool:
    """Is the verb with two tenses not the usual one of this spelling? «چاه می‌کند»: that it is the rare one is worth knowing."""
    return max(t.word.live, key=lambda r: r.scores.get("lex", 0.0)).lemma != tense.two_tenses(t)


class Repair:
    def __init__(self):
        from public import public_shards

        from pve.compiler import Compiler
        self.random = random.Random(3)
        self.compiler = Compiler.load(structure="", shards=public_shards())

    def views(self, text: str) -> list[View]:
        """The sentence with everything the rules look at."""
        return [v for v in (View(s) for s in self.compiler.compile(text).sentences) if v.tokens]

    def label(self, v: View, i: int, gold: int) -> int:
        """The sound of word i that its sentence asks for; `gold` when the rules say nothing, -1 when nobody can tell."""
        grammar, t = self.compiler.grammar, v.tokens[i]
        two = tense.two_tenses(t)
        if two and not rare(t) and any(t.word.readings[k].lemma == two for k in t.sounds[gold].readings):
            own = [n for n, s in enumerate(t.sounds) if any(t.word.readings[k].lemma == two for k in s.readings)]
            if not any(person_of(t.word.readings[k]) for n, s in enumerate(t.sounds) if n not in own for k in s.readings):
                return -1
            return self.random.choices(own, [math.exp(t.sounds[n].lex) for n in own])[0]
        found = list(grammar.reading_rules(v.tokens, i))
        sure = {rule for _, rule in found} & SURE
        score = [max(sum(grammar.rules[rule] for k, rule in found if k == j) for j in s.readings) if s.readings else -99.0 for s in t.sounds]
        best = max(range(len(score)), key=lambda n: (score[n], t.sounds[n].lex))
        if sure and best != gold and score[best] - score[gold] >= LEAST:
            return best
        if sure:
            return gold
        readings = [t.word.readings[k] for k in t.sounds[gold].readings]
        if t.form == "تو" and any(tag_of(r) == "R" for r in readings) and _spoken(v) and not any(x.person == "2s" for x in v.tokens):
            return -1
        return gold


def _spoken(v: View) -> bool:
    return any(x.sounds and all(x.word.readings[k].register == "colloquial" for k in x.sounds[0].readings) for x in v.tokens)


def restyled(text: str, phones: list[str], words: list[str], rng: random.Random) -> tuple[str, dict[int, str]] | None:
    """The sentence with one of the written words in its spoken spelling, and {index of the word: its sound}."""
    at = [k for k, (w, p) in enumerate(zip(words, phones)) if w in SPOKEN and (w != "روی" or p == "ruye") and rng.random() < RATE[w]]
    if len(words) != len(phones) or not at:
        return None
    k = rng.choice(at)
    before = sum(w == words[k] for w in words[:k])
    places = [m.start() for m in re.finditer(rf"(?<!\S){words[k]}(?!\S)", text)]
    if len(places) != sum(w == words[k] for w in words):
        return None
    new, sound = SPOKEN[words[k]]
    return text[: places[before]] + new + text[places[before] + len(words[k]) :], {k: sound}
