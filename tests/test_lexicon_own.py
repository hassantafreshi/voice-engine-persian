"""The project's own dictionary, the rules its writers found wrong, and which readings are worth showing."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

from pve.ir import Reading
from pve.lexicon import SHARDS, Lexicon, all_glossed
from pve.lexicon.guess import by_pattern
from pve.lexicon.lexicon import DATA
from pve.lexicon.pool import loose
from pve.lexicon.spelling import silent_h
from pve.phonemes import is_valid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "lexicon"))
import own as own_words

PUBLIC = ("own", "wiktionary", "cc0", "geonames")


@pytest.fixture(scope="module")
def lex() -> Lexicon:
    return Lexicon(shards=PUBLIC)


@pytest.fixture(scope="module")
def without() -> Lexicon:
    """The rules have to do without the words of the own dictionary."""
    return Lexicon(shards=[n for n in PUBLIC if n != "own"])


def z(word: str) -> str:
    return word.replace("_", "\u200c")


def first(lex: Lexicon, word: str) -> Reading:
    return lex.readings(z(word))[0]


def sounds(lex: Lexicon, word: str) -> set[str]:
    return {r.phones for r in lex.readings(z(word))}


def share(r: Reading) -> float:
    return math.exp(r.scores["lex"])


# ------------------------------------------------------------------------------------------------ the shard
def test_shard_file_is_sound():
    n = 0
    for line in (DATA / "own.tsv").read_text("utf-8").splitlines():
        _, *items = line.split("\t")
        for item in items:
            phones, _, weight, register, _, feats = (item.split("|") + [""] * 6)[:6]
            assert is_valid(phones.removesuffix("+ye")), line
            assert float(weight) >= 0 and register in ("", "l", "c")
            assert {f.split("=")[0] for f in feats.split(",") if f} <= {"VariantOf", "Form", "Part", "Liaison"}
            n += 1
    assert n > 8000


def test_origin_is_stated():
    info = json.loads((DATA / "sources.json").read_text("utf-8"))["own.tsv"]
    assert info["origin"] == "written by an AI model, reviewed by a second model, not by a native speaker"
    assert info["licence"] == "project licence" and SHARDS["own"].default


def test_can_be_switched_off(lex, without):
    assert "lex:own" in first(lex, "ارکستر").sources
    assert all("lex:own" not in r.sources for w in ("ارکستر", "کشتی", "وزرای") for r in without.readings(w))


def test_written_ezafe_is_a_feature_and_no_sound(lex):
    r = first(lex, "وزرای")
    assert (r.phones, r.feats.get("Ezafe")) == ("vozarA", "ye")


@pytest.mark.parametrize("word, phones, expected", [
    ("وزرای", "vozarA", "vozarA+ye"), ("وزرای", "vozarAye", "vozarA+ye"), ("کتاب_های", "ketAbhA", "ketAbhA+ye"), ("چای", "CAy", "CAy"), ("خارجی", "xAreji", "xAreji"),
])
def test_writers_ezafe(word, phones, expected):
    assert own_words.written_ezafe(z(word), phones) == expected


def test_builder_makes_stem_sense_variant_and_denial(tmp_path):
    (tmp_path / "words_n1_1.jsonl").write_text(json.dumps(
        {"word": "پانلهای", "readings": [{"phones": "pAnelhA", "pos": "NOUN", "usual": 1.0, "gloss_en": "panels"}], "stem": "پانل", "sure": True}) + "\n", "utf-8")
    (tmp_path / "senses_w0_1.jsonl").write_text(json.dumps({"word": "کره", "readings": [
        {"phones": "kare", "pos": "NOUN", "gloss_en": "butter", "gloss_fa": "چربی شیر", "usual": 0.9, "real": True},
        {"phones": "kere", "pos": "NOUN", "gloss_en": "butter", "gloss_fa": "", "usual": 0.1, "real": True, "variant_of": "kare"},
        {"phones": "kura", "pos": "NOUN", "gloss_en": "", "gloss_fa": "", "usual": 0.0, "real": False}]}, ensure_ascii=False) + "\n", "utf-8")
    problems: list[str] = []
    table = own_words.build(tmp_path, problems)
    text = json.dumps(table, ensure_ascii=False, default=str)
    assert "پانل" in table and "pAnelhA+ye" in text                       # the stem is learned, the ezafe is marked
    rows = {r[0]: r for r in (table["کره"].values() if isinstance(table["کره"], dict) else table["کره"])}
    assert "butter / چربی شیر" in map(str, rows["kare"]) and rows["kere"][5] == {"VariantOf": "kare"} and 0 in rows["kura"]


# ------------------------------------------------------------------------------------------------ meanings
@pytest.mark.parametrize("word, phones, gloss", [
    ("کشتی‌ها", "kaStihA", "ship"), ("کشتی‌هایشان", "kaStihAyeSAn", "ship"), ("گل‌ها", "golhA", "flower"), ("گل‌ها", "gelhA", "mud"),
    ("می‌کشد", "mikoSad", "kill"), ("می‌کشد", "mikeSad", "pull"), ("می‌لرزاند", "milarzAnad", "causing"),
])
def test_an_inflected_form_has_the_meaning_of_its_stem(lex, word, phones, gloss):
    found = [r.sense for r in lex.readings(word) if loose(r.phones) == loose(phones)]
    assert found and any(gloss in s for s in found), found


def test_grammar_is_no_meaning(lex):
    for word in ("کتاب‌ها", "می‌رود", "مردان", "فشار"):
        assert not any(x in r.sense for r in lex.readings(word) for x in ("plural of", "stem form", "third-person"))


def test_free_variants_are_no_ambiguity(lex):
    readings = {r.phones: r for r in lex.readings("پیشنهاد")}
    assert readings["piSnehAd"].feats["VariantOf"] == "piSnahAd" and "VariantOf" not in readings["piSnahAd"].feats
    assert readings["piSnehAd"].sense == readings["piSnahAd"].sense


def test_a_form_listed_with_one_sound_keeps_the_other_sound_of_its_stem(lex):
    assert {"sinamAst", "sinemAst"} <= sounds(lex, "سینماست")


@pytest.mark.parametrize("word, phones", [("معمولن", "ma?mulan"), ("قبلن", "qablan"), ("اصلن", "?aslan"), ("واقعن", "vAqe?an")])
def test_adverbs_written_as_they_are_said(lex, word, phones):
    r = first(lex, word)
    assert (r.phones, r.pos) == (phones, "ADV") and "Clitic" not in r.feats and "W-GUESS" not in lex._known(word).flags


def test_a_variant_names_a_reading_of_the_same_list(lex):
    for word in ("پیشنهاد", "کتابت", "بشنود", "بکند", "دوستت", "نوامبر", "بخواهند"):
        rs = lex.readings(word)
        assert all(r.feats["VariantOf"] in {x.phones for x in rs} - {r.phones} for r in rs if "VariantOf" in r.feats)


def test_all_glossed():
    a, b = Reading("kerm", sense="worm"), Reading("karam", sense="generosity")
    bare, variant = Reading("kerem"), Reading("karem", feats={"VariantOf": "karam"})
    pruned = Reading("korom", pruned_by="marks")
    assert all_glossed([a, b]) and all_glossed([a, b, variant, pruned])
    assert not all_glossed([a, bare]) and not all_glossed([])


@pytest.mark.parametrize("word", ["مورد", "ارائه", "درک", "گل", "پر", "چای", "گربه", "سر", "گرم", "جلو", "مسئله", "مرد", "شکر", "سرد", "ملی", "خلق", "حل", "کره", "کارگر", "نقش", "تلاش"])
def test_frequent_words_have_a_meaning_for_every_reading(lex, word):
    assert all_glossed(lex.readings(word)), [(r.phones, r.sense) for r in lex.readings(word)]


def test_the_first_meaning_is_that_of_the_larger_share(lex):
    assert first(lex, "مردم").sense == "people"


# ------------------------------------------------------------------------------------------------ rules that were wrong
@pytest.mark.parametrize("word, phones", [
    ("پانل_های", "pAnelhA"), ("میانه_های", "miyAnehA"), ("پهنه_های", "pahnehA"), ("محدوده_ای", "mahdude?i"), ("برندهای", "berandhA"), ("پرهای", "parhA"),
    ("شوهای", "SohA"), ("می_خواسته", "mixAste"), ("این_گونه", "?ingune"), ("ورساچه", "versACe"), ("فیلمنامه_نویس", "filmnAmenevis"), ("واقع_گرا", "vAqe?garA"),
])
def test_reported_words(lex, word, phones):
    assert loose(first(lex, word).phones) == loose(phones)


@pytest.mark.parametrize("word, bad", [
    ("پانل_های", "hA?i"), ("میانه_های", "hA?i"), ("کتابخانه_های", "hA?i"), ("محدوده_ای", "?A"), ("دکترا", "an"), ("ریتا", "an"), ("روزا", "an"),
])
def test_endings_that_do_not_exist(without, word, bad):
    assert not first(without, word).phones.endswith(bad)


@pytest.mark.parametrize("word, phones", [("خبرنویس", "xabarnevis"), ("ملی_گرا", "melligarA"), ("طبیعت_گرایی", "tabi?atgarA?i")])
def test_agent_nouns(without, word, phones):
    assert loose(phones) in {loose(p) for p in sounds(without, word)}


@pytest.mark.parametrize("word, phones", [("شیشه_بر", "SiSebor"), ("فوم_بر", "fombor"), ("انرژی_بر", "?enerZibar"), ("زمان_بر", "zamAnbar"), ("شیشه_بری", "SiSebori")])
def test_cutting_and_carrying(lex, word, phones):
    assert loose(first(lex, word).phones) == loose(phones)


@pytest.mark.parametrize("word", ["مراقبت", "معاونت", "اهمیت", "مالکیت"])
def test_nouns_in_at_are_not_your(without, word):
    r = first(without, word)
    assert r.phones.endswith("at") and "Clitic" not in r.feats


@pytest.mark.parametrize("word, phones, expected", [
    ("شده", "Sodeh", "Sode"), ("چهره_ها", "CehrehhA", "CehrehA"), ("گره", "gereh", "gereh"), ("متوجه", "motevajjeh", "motevajjeh"), ("راه", "rAh", "rAh"), ("ده", "dah", "dah"),
])
def test_silent_h(word, phones, expected):
    assert silent_h(z(word), phones) == expected


@pytest.mark.parametrize("word, phones", [("آمیزش", "?AmizeS"), ("انگیزش", "?angizeS"), ("گرانش", "gerAneS"), ("سازش", "sAzeS"), ("آموزش", "?AmuzeS")])
def test_verbal_nouns(without, word, phones):
    assert loose(first(without, word).phones) == loose(phones)


@pytest.mark.parametrize("word, phones", [("بوستون", "buston"), ("چارت", "CArt"), ("بازو", "bAzu"), ("باکو", "bAku"), ("بزم", "bazm"), ("ابرو", "?abru")])
def test_a_written_reading_beats_an_invented_one(word, phones):
    assert loose(Lexicon(shards=["cc0"]).readings(word)[0].phones) == loose(phones)


@pytest.mark.parametrize("word", ["دید", "گذشت", "ساخت", "پرداخت", "نشست", "برد", "داد", "شکست"])
def test_past_stems_that_are_nouns(lex, word):
    assert {"NOUN", "VERB"} <= {r.pos for r in lex.readings(word) if share(r) > 0.02}


@pytest.mark.parametrize("word, phones", [("داد", "dAd"), ("گرفت", "gereft"), ("رسید", "resid")])
def test_common_verbs_are_verbs(lex, word, phones):
    assert (first(lex, word).phones, first(lex, word).pos) == (phones, "VERB")


# ------------------------------------------------------------------------------------------------ candidates
@pytest.mark.parametrize("word, pair", [("سری", "seri serri"), ("بنا", "banA bannA"), ("کره", "kore korre"), ("کلیه", "koliye kolliyye")])
def test_doubled_consonants_that_tell_words_apart(lex, word, pair):
    assert set(pair.split()) <= sounds(lex, word)


@pytest.mark.parametrize("word, cut", [("نقش", "naqaS"), ("تلاش", "talA?aS"), ("درخت", "deraxat"), ("ماشین", "mASiyan")])
def test_a_cut_into_an_unknown_stem_is_no_rival_of_a_listed_word(lex, word, cut):
    assert cut not in sounds(lex, word)
    assert all(r.lemma == word or r.sense for r in lex.readings(word))


def test_rare_words_that_somebody_explains_stay(lex):
    assert {"mardam", "mordam"} <= sounds(lex, "مردم")


def test_liaison(lex):
    r = first(lex, "الاسلام")
    assert r.phones[0] == "?" and r.feats["Liaison"] == "1"


def test_guesses_are_flagged(lex):
    assert "W-GUESS" in lex._known("قسطنطین‌پلاک").flags or "W-GUESS" in lex._known("زوبلاکوم").flags
    for word in ("کتاب", "کتاب‌هایشان", "ورساچه", "می‌روم", "بی‌ادب", "قابل‌مشاهده"):
        assert "W-GUESS" not in lex._known(word).flags, word


@pytest.mark.parametrize("word, phones", [("نمیپوسند", "nemipusand"), ("میتراشیدیم", "mitarASidim"), ("بیاویزند", "biyAvizand"), ("نمیبلعیدند", "nemibal?idand"), ("میلرزیدند", "milarzidand")])
def test_rare_verb_forms_beat_a_guess(lex, word, phones):
    assert loose(first(lex, word).phones) == loose(phones) and "W-GUESS" not in lex._known(word).flags


@pytest.mark.parametrize("word, phones", [("استادان", ""), ("استاران", ""), ("استفاده", "?estefAde"), ("استعاره", "?este?Are")])
def test_arabic_patterns_have_as_many_roots_as_they_use(word, phones):
    assert not phones or phones in by_pattern(word)
    by_pattern(word)


def test_a_verb_with_the_sound_of_a_listed_noun_stays_rare(lex):
    assert first(lex, "بازرسی").pos == "NOUN" and share(first(lex, "بازرسی")) > 0.8


def test_a_correct_cut_beats_garbage(lex):
    k = lex._known("برافزایشی")
    assert loose(k.readings[0].phones) == loose("bar?afzAyeSi")
