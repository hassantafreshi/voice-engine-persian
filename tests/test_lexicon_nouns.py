"""Noun and adjective endings, compounds and spellings, written from the grammar."""
from __future__ import annotations

import pytest

from pve.lexicon import Lexicon
from pve.lexicon.pool import loose

Z = "\u200c"


@pytest.fixture(scope="module")
def lex() -> Lexicon:
    """Only the CC0 stems, so that the endings and not the dictionaries are tested."""
    return Lexicon(shards=["cc0"])


@pytest.fixture(scope="module")
def full() -> Lexicon:
    return Lexicon()


# one stem of each kind of final sound; "|" lists accepted sounds, the first must be there
TABLE = """
کتاب کتاب‌ها ketAbhA | کتابها ketAbhA | کتاب‌های ketAbhA | کتابی ketAbi | کتابم ketAbam | کتابت ketAbat | کتابش ketAbaS | کتابمان ketAbemAn | کتابشان ketAbeSAn | کتاب‌هایم ketAbhAyam | کتاب‌هایشان ketAbhAyeSAn | کتاب‌هایی ketAbhAyi
خانه خانه‌ها xAnehA | خانه‌ای xAne?i | خانه‌ام xAne?am | خانه‌اش xAne?aS | خانه‌مان xAnemAn | خانه‌هایشان xAnehAyeSAn | خانه‌ی xAne | خانهٔ xAne
دانشجو دانشجوها dAneSjuhA | دانشجویان dAneSjuyAn | دانشجویی dAneSjuyi | دانشجویم dAneSjuyam | دانشجوی dAneSju | دانشجویش dAneSjuyaS
صدا صداها sedAhA | صدایی sedAyi | صدایم sedAyam | صدایش sedAyaS | صدای sedA | صدایشان sedAyeSAn
ماهی ماهی‌ها mAhihA | ماهی‌ای mAhi?i | ماهی‌ام mAhi?am | ماهی‌اش mAhi?aS
بزرگ بزرگ‌تر bozorgtar | بزرگتر bozorgtar | بزرگ‌ترین bozorgtarin | بزرگترین bozorgtarin | بزرگان bozorgAn | بزرگی bozorgi | بزرگ‌ترها bozorgtarhA
پرنده پرندگان parandegAn | پرنده‌ها parandehA | پرنده‌ای parande?i
خسته خسته‌ام xaste?am | خستگی xastegi | خسته‌ایم xaste?im | خسته‌اند xaste?and | خسته‌ای xaste?i
دوست دوستان dustAn | دوستانم dustAnam | دوستانش dustAnaS | دوستی dusti | دوستیم dustim
"""
CASES = [tuple(x.split()) for line in TABLE.strip().splitlines() for x in line.split(" ", 1)[1].split(" | ")]


@pytest.mark.parametrize("word, phones", CASES, ids=[w for w, _ in CASES])
def test_endings(lex, word, phones):
    assert loose(phones) == loose(lex.readings(word)[0].phones)


@pytest.mark.parametrize("word, phones", [
    ("کتابو", "ketAbo"), ("کتابا", "ketAbA"), ("خونه", "xune"), ("خونمون", "xunamun"), ("کتابشون", "ketAbeSun"), ("بچه‌ها", "baCCehA"),
    ("کتابامون", "ketAbAmun"), ("خوبه", "xube"), ("کجاست", "kojAst"), ("چیه", "Ciye"), ("آقاهه", "?AqAhe"), ("دستشو", "dasteSo"),
])
def test_spoken_endings(lex, word, phones):
    got = [loose(r.phones) for r in lex.readings(word)]
    assert loose(phones) in got[:4], got


@pytest.mark.parametrize("word, phones", [
    ("کتاب‌خوان", "ketAbxAn"), ("بی‌ادب", "bi?adab"), ("گفت‌وگو", "goftogu"), ("رفت‌وآمد", "rafto?Amad"), ("تصمیم‌گیری", "tasmimgiri"),
    ("غیرقانونی", "qeyreqAnuni"), ("هم‌کلاسی", "hamkelAsi"), ("خوش‌اخلاق", "xoS?axlAq"), ("دارالفنون", "dArolfonun"), ("حق‌الزحمه", "haqqozzahme"),
    ("احتمالا", "?ehtemAlan"), ("نسبتا", "nesbatan"), ("حتما", "hatman"), ("خیابون", "xiyAbun"), ("آروم", "?Arum"),
])
def test_compounds_and_spellings(full, word, phones):
    got = [loose(r.phones) for r in full.readings(word)]
    assert loose(phones) in got[:2], got


def test_written_ezafe_is_reported_not_spoken(lex):
    """The phones never contain the ezafe; that the spelling shows it is a feature."""
    for word in ("خانه‌ی", "صدای", "کتاب‌های", "دانشجوی"):
        r = lex.readings(word)[0]
        assert r.feats.get("Ezafe") == "ye" and not r.phones.endswith("ye"), (word, r)


def test_features_of_nouns(lex):
    r = lex.readings("کتاب‌هایشان")[0]
    assert (r.pos, r.lemma, r.feats["Number"], r.feats["Clitic"]) == ("NOUN", "کتاب", "Plur", "3Plur")
    assert lex.readings("بزرگ‌ترین")[0].feats["Degree"] == "Sup"


@pytest.mark.parametrize("word, sounds", [
    ("کشتی", {"kaSti", "koSti"}), ("مردی", {"mardi", "mordi"}), ("گلی", {"goli", "geli"}), ("شیری", {"Siri"}), ("سرم", {"saram", "serom"}),
    ("ملکه", {"maleke"}), ("کرمی", {"kermi", "keremi", "karami"}), ("خواهرم", {"xAharam"}), ("پرش", {"paraS", "poraS", "pareS"}),
])
def test_endings_keep_the_homographs_of_the_stem(full, word, sounds):
    assert {loose(s) for s in sounds} <= {loose(r.phones) for r in full.readings(word)}


@pytest.mark.parametrize("a, b", [("کتاب" + Z + "ها", "كتاب" + Z + "ها"), ("خانه" + Z + "ی", "خانۀ"), ("مسئول", "مسوول"), ("آن", "آن")])
def test_other_encodings_of_the_same_word(lex, a, b):
    assert loose(lex.readings(a)[0].phones) == loose(lex.readings(b)[0].phones)
