"""Rules of grammar as evidence, on real readings from the lexicon."""
import pytest

from pve.lexicon import Lexicon
from pve.passes.grammar import RULES, Grammar, clause
from pve.passes.view import View
from pve.text import parse

LEX, G = Lexicon(), Grammar()


def view(text):
    return View(LEX.annotate(parse(text)).sentences[0])


def fired(text, form, phones):
    v = view(text)
    i = next(i for i, t in enumerate(v.tokens) if t.form == form)
    readings = v.tokens[i].word.readings
    return {rule for k, rule in G.reading_rules(v.tokens, i) if readings[k].phones == phones}


def ezafe_rules(text, form):
    v = view(text)
    return set(G.ezafe_rules(v.tokens, next(i for i, t in enumerate(v.tokens) if t.form == form)))


def test_agreement():
    assert "r.agree" in fired("من از خستگی مردم.", "مردم", "mordam")
    assert "r.agree" in fired("من فردا به خانه برم.", "برم", "beram")
    assert "r.disagree" in fired("او از خستگی مردم.", "مردم", "mordam")


def test_object_is_no_verb():
    assert "r.object_verb" in fired("مردم را دیدم.", "مردم", "mordam")


def test_numeral():
    assert "r.counted" in fired("نه نفر آمدند.", "نه", "noh")
    assert "e.hour" in ezafe_rules("ساعت پنج عصر آمد.", "پنج")
    assert "e.number" in ezafe_rules("پنج کتاب خرید.", "پنج")


def test_titles_and_names():
    assert "e.title" in ezafe_rules("دکتر احمدی آمد.", "دکتر")
    assert "e.title_link" in ezafe_rules("آقای احمدی آمد.", "آقای") or view("آقای احمدی").tokens[0].word.readings[0].feats.get("Ezafe")
    assert "e.place" in ezafe_rules("شهر تهران بزرگ است.", "شهر")


def test_light_verb_blocks_ezafe():
    assert "e.light" in ezafe_rules("حادثه رخ داد.", "رخ")


@pytest.mark.parametrize("text, form, ok", [
    ("کتاب پدر من گم شد.", "کتاب", True), ("کتاب را خواند.", "کتاب", False), ("کتاب و دفتر خرید.", "کتاب", False),
    ("علی رفت.", "علی", False), ("از خانه رفت.", "از", False), ("کلید در ورودی گم شد.", "در", True)])
def test_link_constraint(text, form, ok):
    v = view(text)
    i = next(i for i, t in enumerate(v.tokens) if t.form == form)
    t, n = v.tokens[i], v.tokens[i + 1]
    best = lambda t: t.word.readings[t.sounds[0].readings[0]]                      # noqa: E731
    assert G.may_link(t, best(t), n, best(n)) is ok


def test_clause_stops_at_a_mark_and_after_a_verb():
    v = view("علی آمد، ولی من ندیدم.")
    assert clause(v.tokens, 0) == (0, 2)


def test_every_rule_has_a_weight_and_a_sign():
    assert all(isinstance(v, float) and v for v in RULES.values())
    assert set(Grammar(rules={"r.agree": 9.0}).rules) == set(RULES)
