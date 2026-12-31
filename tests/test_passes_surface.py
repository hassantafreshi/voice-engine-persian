"""What is said: post-lexical phonology, phrase breaks, melody."""
from itertools import pairwise

import pytest

from pve.compiler import Compiler
from pve.ir import Break, Ezafe, Reading, Sentence, Word
from pve.passes.postlex import Style, surface
from pve.passes.view import View, group_sounds, sound_of


@pytest.fixture(scope="module")
def c():
    return Compiler.load()


def fixed(*items):
    ws = []
    for x in items:
        phones, _, ez = x.partition("-")
        w = Word(phones, "و" if phones == "va" else phones, 0, 0, readings=[Reading(phones, "NOUN")], chosen=0)
        w.ezafe = Ezafe(ez)
        ws.append(w)
    return Sentence(ws, 0, 0)


def test_ezafe_forms():
    assert surface(fixed("ketAb-e", "xAne-e", "?Ahu-e", "man")) == ["ketAbe", "xAneye", "?Ahuye", "man"]


def test_nasal_assimilation_is_a_switch():
    assert surface(fixed("Sanbe")) == ["Sambe"]
    assert surface(fixed("Sanbe"), Style(assimilate=False)) == ["Sanbe"]


def test_a_doubled_consonant_is_heard_only_before_a_vowel():
    assert surface(fixed("haqq-e", "man")) == ["haqqe", "man"]
    assert surface(fixed("haqq", "dArad")) == ["haq", "dArad"]
    assert surface(fixed("dArad", "xatt")) == ["dArad", "xat"]
    assert surface(fixed("mard", "dArad")) == ["mard", "dArad"]
    assert surface(fixed("mohemmtarin", "darre")) == ["mohemtarin", "darre"]
    assert surface(fixed("haqq", "va", "hadd")) == ["haqq", "o", "had"]


def test_linking_o():
    assert surface(fixed("zan", "va", "mard")) == ["zan", "o", "mard"]
    assert surface(fixed("mA", "va", "to")) == ["mA", "vo", "to"]
    assert surface(fixed("zan", "va", "mard"), Style(link_o="never")) == ["zan", "va", "mard"]
    s = fixed("zan", "va", "mard")
    s.words[0].brk = Break.MINOR
    assert surface(s)[1] == "va"


def test_style_never_changes_the_decision(c):
    u = c.compile("می‌خواهم به خانه آن‌ها بروم.")
    before = [w.phones for w in u.words]
    said = c.phones(u, Style(colloquial=True))
    assert "mixAm" in said and "xune" in said
    assert [w.phones for w in u.words] == before


def test_no_break_inside_an_ezafe_chain_or_a_compound(c):
    for text in ("مدیر کل اداره آموزش استان تهران از همه مدرسه‌های بزرگ شهر بازدید کرد و گزارش مفصلی نوشت.",
                 "تیم ملی فوتبال ایران در بازی دیشب از حریف قدرتمند خود با نتیجه سنگین شکست خورد."):
        u = c.compile(text)
        words = [w for w in u.words if w.reading]
        for a, b in pairwise(words):
            if a.ezafe is not Ezafe.NONE or b.norm in ("کرد", "خورد", "را"):
                assert a.brk is Break.NONE, (a.norm, b.norm)
        assert any(w.brk is Break.MINOR for w in words)


@pytest.mark.parametrize("text, melody", [
    ("علی آمد.", "statement"), ("آیا علی آمد؟", "yes-no question"), ("علی آمد؟", "yes-no question"), ("کی آمد؟", "wh-question"),
    ("چه خوب!", "exclamation"), ("علی آمد", "open")])
def test_melody(c, text, melody):
    assert c.json(c.compile(text))["sentences"][0]["contour"] == melody


def test_a_free_variant_is_no_ambiguity():
    """«نمونه» nemune, namune: one word said in two ways."""
    word = Word("نمونه", "نمونه", 0, 5, readings=[Reading("nemune", "NOUN", scores={"lex": -0.1}),
                                                  Reading("namune", "NOUN", feats={"VariantOf": "nemune"}, scores={"lex": -2.0}),
                                                  Reading("nomune", "NOUN", scores={"lex": -6.0})])
    sounds = group_sounds(word)
    assert [s.key for s in sounds] == ["nemune", "nomune"] and sounds[0].readings == [0, 1]
    assert sound_of(sounds, "namune") == 0 and sound_of(sounds, "nomune") == 1 and sound_of(sounds, "nimune") == -1


def test_the_article_leans_on_the_word_before():
    def said(first):
        words = [Word(p, p, 0, 0, readings=[Reading(p, "NOUN", feats=f)], chosen=0) for p, f in ((first, {}), ("?ol?eslAm", {"Liaison": "1"}))]
        return surface(Sentence(words, 0, 0))
    assert said("hojjat") == ["hojjat", "ol?eslAm"]
    assert said("ruhA") == ["ruhA", "?ol?eslAm"]                            # after a vowel the stop stays


def test_no_ezafe_before_a_word_that_leans(c):
    """«حجت الاسلام»: the joint vowel is in the second word, hojjat-oleslAm, never hojjate."""
    u = c.compile("حجت الاسلام آمد.")
    assert u.words[1].reading.feats.get("Liaison") == "1"
    assert u.words[0].ezafe is Ezafe.NONE and u.words[0].ezafe_p < 1e-9
    assert "ol?eslAm" in c.phones(u) and "?ol?eslAm" not in c.phones(u)


def test_a_preposition_with_its_pronoun_needs_nothing_after_it(c):
    """«زیرش» under it: the object is in the word, unlike «زیر» under."""
    def rules(feats):
        words = [Word(f, f, 0, 0, readings=r) for f, r in (("آن", [Reading("?An", "PRON", scores={"lex": 0.0})]),
                                                          ("رویش", [Reading("ruyaS", "ADP", feats=feats, scores={"lex": -0.2}), Reading("ruyeS", "NOUN", scores={"lex": -1.6})]),
                                                          ("بود", [Reading("bud", "VERB", feats={"VerbForm": "Fin", "Person": "3", "Number": "Sing"}, scores={"lex": 0.0})]))]
        return {rule for _, rule in c.grammar.reading_rules(View(Sentence(words, 0, 0)).tokens, 1)}
    assert "r.preposition_open" in rules({}) and "r.preposition_open" not in rules({"Clitic": "3Sing"})
