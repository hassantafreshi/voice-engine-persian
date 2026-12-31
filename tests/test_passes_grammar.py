"""Rules of grammar as evidence, on real readings from the lexicon."""
from dataclasses import replace

import pytest

from pve.lexicon import Lexicon
from pve.passes.grammar import RULES, Grammar, clause
from pve.passes.view import View
from pve.text import parse

LEX, G = Lexicon(), Grammar()


@pytest.fixture
def written_apart(monkeypatch):
    """The lexer joins no «کتاب فروش»: the rules have to do for the compounds that its list does not have."""
    monkeypatch.setattr("pve.text.lexer.one_word", lambda *_: False)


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
    best = lambda t: t.word.readings[t.sounds[0].readings[0]]
    assert G.may_link(t, best(t), n, best(n)) is ok


def test_clause_stops_at_a_mark_and_after_a_verb():
    v = view("علی آمد، ولی من ندیدم.")
    assert clause(v.tokens, 0) == (0, 2)


def test_every_rule_has_a_weight_and_a_sign():
    assert all(isinstance(v, float) and v for v in RULES.values())
    assert set(Grammar(rules={"r.agree": 9.0}).rules) == set(RULES)


@pytest.mark.parametrize("text, first, second", [("قایق ساز معروف", "ساز", "معروف"), ("مدیر فروش", "مدیر", "فروش"), ("درس آموز ممتاز", "آموز", "ممتاز")])
def test_a_bare_present_stem_is_a_noun(written_apart, text, first, second):
    """The lexicon calls «ساز» an imperative; alone it is the end of a compound or a noun, and may link."""
    v = View(LEX.annotate(parse(text)).sentences[0])
    i = next(k for k, t in enumerate(v.tokens) if t.form == first)
    t, n = v.tokens[i], v.tokens[i + 1]
    assert n.form == second and not t.person and not n.person
    assert any(G.may_link(t, a, n, b) for a in t.word.live for b in n.word.live)


def test_the_true_imperatives_stay_verbs():
    v = View(LEX.annotate(parse("گوش کن و ساکت باش")).sentences[0])
    assert [t.form for t in v.tokens if t.person] == ["کن", "باش"]


def test_a_compound_written_with_a_space(written_apart):
    """«قایق‌ساز» is in the list; «برف فروش» is not, but «فروش» makes many such words; «قیمت خانه» is neither. The most
    frequent ones, «کتاب فروش», are one word already for the lexer (text/agents.py)."""
    assert "e.compound" in ezafe_rules("او قایق ساز است", "قایق")
    assert "e.compound" in ezafe_rules("قایق سازها آمدند", "قایق")
    assert "e.second_part" in ezafe_rules("او برف فروش است", "برف")
    assert not {"e.compound", "e.second_part"} & ezafe_rules("قیمت خانه بالاست", "قیمت")


def test_a_name_that_opens_the_clause():
    assert "e.name_first" in ezafe_rules("رضا معلم است", "رضا")
    assert "e.name_first" not in ezafe_rules("خانه رضا معلم دارد", "خانه")


@pytest.mark.parametrize("text, form, rule", [
    ("پنج تیر هزار و سیصد و پنجاه", "پنج", "e.date"), ("پنج تیر هزار و سیصد و پنجاه", "تیر", "e.date"), ("خرداد سال گذشته", "خرداد", "e.date"),
    ("یک و نیم بعدازظهر", "نیم", "e.hour"), ("ساعت پنج عصر", "پنج", "e.hour")])
def test_dates_and_times_are_linked(text, form, rule):
    assert rule in ezafe_rules(text, form)


def test_two_nights_are_no_time_of_day():
    assert "e.hour" not in ezafe_rules("دو شب ماندیم", "دو")
    assert "e.date" not in ezafe_rules("سرباز پنج تیر شلیک کرد", "پنج")


def test_compounds_in_the_plural_and_words_with_their_own_copula(written_apart):
    assert "e.compound" in ezafe_rules("درس آموزان آمدند", "درس") and "e.compound" in ezafe_rules("درس آموزا اومدن", "درس")
    v = view("معمولن کتاب می‌خواند")
    t, n = v.tokens[:2]
    assert not any(G.may_link(t, a, n, b) for a in t.word.live for b in n.word.live)


@pytest.mark.parametrize("text, surname, closed", [
    ("وارن بافت پولدار است", "بافت", True), ("جورج بست فوتبالیست بود", "بست", True), ("آلبرت اینشتین فیزیکدان بزرگی بود", "اینشتین", True),
    ("جان اسمیت آمریکایی آمد", "اسمیت", False), ("جان اسمیت آمریکایی رئیس شد", "اسمیت", False), ("کتاب جان اسمیت پرفروش است", "اسمیت", False)])
def test_nothing_belongs_to_a_name_that_is_the_subject(text, surname, closed):
    """names.py marks the parts of a foreign name; the marks are set here by hand."""
    v = view(text)
    i = next(k for k, t in enumerate(v.tokens) if t.form == surname)
    for t, mark in ((v.tokens[i - 1], "GivenName"), (v.tokens[i], "Surname")):
        t.word.readings[:] = [replace(r, feats=r.feats | {mark: "Foreign"}) for r in t.word.readings]
    assert ("e.surname_subject" in G.ezafe_rules(v.tokens, i)) is closed
