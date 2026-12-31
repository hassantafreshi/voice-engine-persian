"""Persons of other languages, nouns with the stem of a verb written apart, and the joins and possessives of colloquial spelling."""
import pytest

from pve.compiler import Compiler
from pve.ir import Kind
from pve.lexicon import Lexicon, people
from pve.lexicon.guess import RuleGuesser
from pve.passes import names
from pve.passes.view import View, loose
from pve.phonemes import is_valid
from pve.text import agents, parse
from pve.text.agents import one_word

PUBLIC = ("own", "wiktionary", "cc0", "geonames", "titles")


@pytest.fixture(scope="module")
def lex() -> Lexicon:
    return Lexicon(shards=[*PUBLIC])


@pytest.fixture(scope="module")
def compiler() -> Compiler:
    return Compiler.load()


def persons(lex: Lexicon, text: str, data=people.DATA) -> dict[str, str]:
    """What the pass takes for a name, with its first reading; the first names have the mark."""
    sentence = parse(text).sentences[0]
    words = sentence.words
    for w in words:
        if w.kind is Kind.WORD:
            w.readings = lex.lookup(w)
    names.annotate(View(sentence), data)
    return {w.norm: loose(max(w.readings, key=lambda r: r.scores["lex"]).phones) for w in words if any(names.GIVEN in r.feats for r in w.readings)}


# ------------------------------------------------------------------------- the table

def test_table() -> None:
    who = people.load()
    assert len(who.firsts) > 1000 and len(who.families) > 5000
    for first in who.firsts.values():
        assert is_valid(first.phones) if first.phones else True
    assert who.person("جف", "باکلی") and who.person("کیت", "کت") is None and who.person("تیم", "ملی") is None


@pytest.mark.parametrize(("text", "given"), [
    ("مارک زاکربرگ و جف بزوس ثروتمندند.", {"مارک": "mArk", "جف": "jef"}),
    ("تام کروز بازی کرد.", {"تام": "tAm"}),
    ("بن افلک کارگردان است.", {"بن": "ben"}),
    ("کیت میدلتون آمد.", {"کیت": "keyt"}),
])
def test_persons(lex, text, given) -> None:
    assert persons(lex, text) == given


@pytest.mark.parametrize("text", [
    "جان مادرت بس کن.", "پل چوبی شکست.", "بیل را بردار.", "مارک لباس مهم است.", "تیم ملی برد.", "شکلات کیت کت خوردم.",
    "به چه جرمی دستگیرش کرده‌اید؟", "پل ورسک در شمال است.", "جان داد و رفت.", "جان هم رفت.",
])
def test_no_persons(lex, text) -> None:
    assert not persons(lex, text)


def test_without_the_table(lex, tmp_path) -> None:
    assert not persons(lex, "جف بزوس آمد.", tmp_path)


def test_a_first_name_takes_no_ezafe(compiler) -> None:
    assert "jef bezos servat" in compiler.phones(compiler.compile("جف بزوس ثروتمند است."))
    assert "jAne mAdarat" in compiler.phones(compiler.compile("جان مادرت بس کن."))


# ------------------------------------------------------------------------- «موتور سوار»

@pytest.mark.parametrize(("noun", "stem", "after"), [
    ("موتور", "سوار", "تصادف"), ("فوتبال", "باز", "حرفه‌ای"), ("کتاب", "فروش", ""), ("آهنگ", "سازان", "جوان"), ("تصمیم", "گیری", "سخت"),
    ("هزینه", "بر", "است"), ("سرمایه", "داری", "در"), ("دانش", "آموزان", "کلاس"), ("پول", "دار", "است"),
])
def test_one_word(noun, stem, after) -> None:
    assert one_word(noun, stem, after)


@pytest.mark.parametrize(("noun", "stem", "after"), [
    ("پدر", "سوار", "ماشین"), ("در", "باز", "است"), ("مغازه", "باز", "است"), ("پول", "دار", "و"), ("بار", "کش", "آمد"), ("موتور", "سوار", "شدم"),
    ("پول", "داری", ""), ("بار", "بر", "دوش"), ("برق", "کار", "می‌کند"), ("فوتبال", "بازی", "کردیم"), ("فوتبال", "باز", "است"),
])
def test_two_words(noun, stem, after) -> None:
    assert not one_word(noun, stem, after)


def test_the_compounds_have_a_reading(lex) -> None:
    """Every noun with its stem, «نان‌فروش», «جمع‌بندی», is said by more than a guess."""
    table = agents._table()
    assert sum(map(len, table.values())) > 3500
    for key, nouns in table.items():
        ending = agents.endings(key.removesuffix("+ی"))[1][0] if key.endswith("+ی") else ""
        for noun in nouns:
            word = parse(f"{noun}\u200c{key.removesuffix('+ی')}{ending}").sentences[0].words[0]
            readings = lex.lookup(word)
            assert "W-GUESS" not in word.flags and "guess" not in readings[0].sources, word.norm


@pytest.mark.parametrize(("noun", "stem", "after", "one"), [
    ("نان", "فروش", "محل", True), ("جمع", "بندی", "کرد", True), ("امکان", "پذیر", "است", True), ("صرفه", "جویی", "در", True),
    ("ملی", "گرایان", "", True), ("پاسخ", "گوی", "ما", True), ("انعطاف", "پذیرتر", "", True), ("معذرت", "خواهی", "کرد", True), ("متن", "باز", "", True),
    ("دیر", "باز", "شد", False), ("آب", "بند", "آمد", False), ("آهنگ", "ساز", "ندارد", False), ("هم", "کاری", "ندارم", False),
    ("معدن", "کار", "می‌کند", False), ("رای", "زنان", "", False), ("نفر", "برتر", "", False), ("بچه", "بازی", "می‌کند", False),
])
def test_counted_compounds(noun, stem, after, one) -> None:
    assert one_word(noun, stem, after) is one


def test_without_the_table_of_compounds(monkeypatch, tmp_path) -> None:
    for cached in (agents._table, agents._forms):
        cached.cache_clear()
    monkeypatch.setattr(agents, "_FILE", tmp_path / "none.tsv")
    try:
        assert not one_word("کتاب", "فروش", "")
    finally:
        monkeypatch.undo()
        for cached in (agents._table, agents._forms):
            cached.cache_clear()


@pytest.mark.parametrize(("text", "said"), [
    ("موتور سوار تصادف کرد.", "motorsavAr tasAdof"), ("پدر سوار ماشین شد.", "pedar savAre mASin"), ("در باز است.", "dar bAz"),
    ("مغازه باز است.", "maqAze bAz"), ("بار کش آمد.", "bAr keS"), ("پول دار و ندارم رفت.", "pul dAr"),
])
def test_agents_in_sentences(compiler, text, said) -> None:
    assert said in compiler.phones(compiler.compile(text))


# ------------------------------------------------------------------------- colloquial spelling

def sounds(lex: Lexicon, word: str) -> list[str]:
    return [loose(r.phones) for r in lex.readings(word)]


@pytest.mark.parametrize(("word", "first"), [
    ("شمامثلا", "SomAmasalan"), ("براتونه", "barAtune"), ("علتشم", "?ellateSam"), ("کانالمون", "kAnAlemun"), ("بندازه", "bendAze"),
    ("ننداز", "nandAz"), ("بندازمش", "bendAzamaS"), ("می‌خوند", "mixund"), ("داشبورد", "dASbord"), ("گله‌دار", "galledAr"),
])
def test_first_reading(lex, word, first) -> None:
    assert sounds(lex, word)[0] == loose(first)


@pytest.mark.parametrize(("word", "yours", "alone"), [
    ("حالت", "hAlet", "hAlat"), ("سنت", "sennet", "sonnat"), ("کارت", "kAret", "kArt"), ("گوشت", "guSet", "guSt"), ("درست", "darset", "dorost"),
])
def test_your_x_is_offered(lex, word, yours, alone) -> None:
    """The spoken possessive stands beside the listed word of the same letters, and behind it."""
    found = sounds(lex, word)
    assert loose(yours) in found and found[0] == loose(alone)


def test_rules_need_no_table() -> None:
    found = RuleGuesser().guess("فلاترون")
    assert found and is_valid(found[0][0])


@pytest.mark.parametrize(("text", "said"), [
    ("نان فروش محل ما خوش اخلاق است.", "nAnforuSe mahalle"), ("مطالب را جمع بندی کرد.", "jam?bandi"),
    ("برت استیونز آمد.", "beret"), ("برت رینولدز آمد.", "bert"), ("کیت ریچاردز آمد.", "kit"), ("کیت وینسلت آمد.", "keyt"),
    ("جین فوندا آمد.", "jeyn"), ("جین هکمن آمد.", "jin"),
])
def test_names_and_compounds_in_sentences(compiler, text, said) -> None:
    from pve.passes.view import loose
    assert loose(said) in loose(" ".join(w.phones for s in compiler.compile(text).sentences for w in s.words))


def test_the_last_word_of_a_name_is_marked(compiler) -> None:
    words = compiler.compile("برت رینولدز آمد.").sentences[0].words
    assert any(r.feats.get("Surname") for r in words[1].readings) and not any(r.feats.get("Surname") for r in words[0].readings)


@pytest.mark.parametrize(("word", "phones"), [
    ("فیدبک", "fidbak"), ("کامنت", "kAment"), ("دیپلوی", "diploy"), ("ریلیز", "riliz"), ("تارگت", "tArget"), ("مود", "mud"), ("کانسپت", "kAnsept"),
    ("ذینفع", "zinaf?"), ("سوآپ", "sevAp"), ("لاکچری", "lAkCeri"), ("فیک", "feyk"),
])
def test_loan_words(lex, word, phones) -> None:
    from pve.passes.view import loose
    w = parse(word).sentences[0].words[0]
    assert loose(lex.lookup(w)[0].phones) == loose(phones) and "W-GUESS" not in w.flags


@pytest.mark.parametrize(("word", "phones"), [
    ("iPhone", "?Ayfon"), ("WhatsApp", "vAtsAp"), ("PDF", "pidi?ef"), ("update", "?Apdeyt"), ("release", "riliz"), ("feedback", "fidbak"), ("target", "tArget"),
])
def test_latin_words(word, phones) -> None:
    from pve.text import latin
    assert latin.read(word) == (phones, False)
    assert latin.read("WHO") == ("dabelyu?eCo", True)
