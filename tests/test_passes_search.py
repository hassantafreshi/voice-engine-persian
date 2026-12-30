"""The decision on small hand-made lattices: no lexicon and no trained weights are involved."""
import math

import pytest

from pve.ir import Ezafe, Kind, Reading, Sentence, Word
from pve.passes.grammar import Grammar
from pve.passes.search import Lattice, Weights, decide, posteriors
from pve.passes.view import View

W = Weights({"lex": 1.0, "grammar": 1.0, "collocation": 1.0}, {"linear": 1.0, "grammar": 1.0})


def word(text, *readings, z=-5.0, kind=Kind.WORD):
    return Word(text, text, 0, 0, kind, readings=list(readings), ezafe_logit={"linear": z})


def r(phones, pos="NOUN", lex=0.0, **k):
    return Reading(phones, pos, scores={"lex": lex}, **k)


def solve(*words, weights=W, grammar=None):
    s = Sentence(list(words), 0, 0)
    lattice = Lattice(View(s), grammar or Grammar(), weights)
    decide(lattice)
    return s, lattice


def said(s):
    return [w.phones for w in s.words]


def test_most_probable_reading_and_its_probability():
    s, _ = solve(word("کشتی", r("kaSti", lex=math.log(0.7)), r("koSti", lex=math.log(0.3))))
    assert said(s) == ["kaSti"]
    assert s.words[0].p == pytest.approx(0.7) and s.words[0].margin == pytest.approx(0.4)
    assert "W-AMBIG" in s.words[0].flags


def test_readings_that_sound_alike_support_each_other():
    s, _ = solve(word("x", r("sar", "NOUN", math.log(0.4)), r("ser", "NOUN", math.log(0.3)), r("ser", "PROPN", math.log(0.3))))
    assert s.words[0].reading.phones == "ser" and s.words[0].p == pytest.approx(0.6)


def test_hard_reading_wins_against_any_score():
    hard = r("koSti", lex=-40.0, hard=True)
    s, _ = solve(word("کشتی", r("kaSti"), hard))
    assert s.words[0].reading is hard and s.words[0].p == pytest.approx(1.0) and not s.words[0].flags


def test_hard_ezafe_wins_and_takes_the_form_of_the_reading():
    a, b = word("خانه", r("xAne"), z=-30.0), word("پدر", r("pedar"))
    a.ezafe_hard = Ezafe.E
    s, _ = solve(a, b)
    assert a.ezafe is not Ezafe.NONE
    c = word("کتاب", r("ketAb"), z=30.0)
    c.ezafe_hard = Ezafe.NONE
    solve(c, word("پدر", r("pedar")))
    assert c.ezafe is Ezafe.NONE


def test_ezafe_needs_a_head_and_a_modifier():
    s, _ = solve(word("کتاب", r("ketAb"), z=4.0), word("پدر", r("pedar"), z=4.0))
    assert said(s) == ["ketAbe", "pedar"]                                          # never on the last word
    s, _ = solve(word("کتاب", r("ketAb"), z=4.0), word("به", r("be", "ADP")), word("پدر", r("pedar")))
    assert said(s)[0] == "ketAb"
    verb = r("raft", "VERB", feats={"VerbForm": "Fin", "Person": "3", "Number": "Sing"})
    s, _ = solve(word("علی", r("?ali", "PROPN"), z=4.0), word("رفت", verb))
    assert said(s)[0] == "?ali"


def test_no_ezafe_across_a_comma():
    s, _ = solve(word("کتاب", r("ketAb"), z=4.0), Word("،", "،", 0, 0, Kind.PUNCT), word("پدر", r("pedar")))
    assert s.words[0].phones == "ketAb"


def test_reading_and_ezafe_are_decided_together():
    """A strong ezafe before the word rules out its reading as a finite verb."""
    verb = r("mord", "VERB", math.log(0.6), feats={"VerbForm": "Fin", "Person": "3", "Number": "Sing"})
    noun = r("mard", "NOUN", math.log(0.4))
    s, _ = solve(word("صدای", r("sedA", feats={"Ezafe": "ye"})), word("مرد", verb, noun))
    assert said(s)[1] == "mord"                                                    # a written ezafe leaves both open
    s, _ = solve(word("کتاب", r("ketAb"), z=3.0), word("مرد", verb, noun))
    assert said(s) == ["ketAbe", "mard"]


def test_marginals_sum_to_one_and_nbest_is_ordered():
    s, lattice = solve(word("کشتی", r("kaSti", lex=math.log(0.7)), r("koSti", lex=math.log(0.3)), z=0.5), word("آزاد", r("?AzAd", "ADJ")))
    for d in posteriors(lattice):
        assert sum(d.values()) == pytest.approx(1.0)
    best = lattice.nbest(10)
    assert len(best) == 4
    assert [x for x, _ in best] == sorted((x for x, _ in best), reverse=True)
    assert sum(math.exp(x) for x, _ in best) == pytest.approx(1.0, abs=1e-6)
    assert best[0][1] == [("kaSti", True), ("AzAd", False)]


def test_empty_sentence():
    lattice = Lattice(View(Sentence([], 0, 0)), Grammar(), W)
    decide(lattice)
    assert lattice.nbest(3) == [] and lattice.states == []
