"""What is said: post-lexical phonology, phrase breaks, melody."""
from itertools import pairwise

import pytest

from pve.compiler import Compiler
from pve.ir import Break, Ezafe, Reading, Sentence, Word
from pve.passes.postlex import Style, surface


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
