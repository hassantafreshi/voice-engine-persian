"""The project's own dictionary, the rules its writers found wrong, and which readings are worth showing."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

from pve.ir import Kind, Reading, Sentence, Utterance, Word
from pve.lexicon import SHARDS, Lexicon, all_glossed
from pve.lexicon.guess import by_pattern
from pve.lexicon.lexicon import DATA, _relations
from pve.lexicon.pool import loose, strict
from pve.lexicon.spelling import silent_h
from pve.phonemes import is_valid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "lexicon"))
import own as own_words

PUBLIC = ("own", "wiktionary", "cc0", "geonames", "titles")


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
    ("کشتی‌ها", "keStihA", "ship"), ("کشتی‌هایشان", "keStihAyeSAn", "ship"), ("گل‌ها", "golhA", "flower"), ("گل‌ها", "gelhA", "mud"),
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
    ("شوهای", "SohA"), ("می_خواسته", "mixAste"), ("این_گونه", "?ingune"), ("ورساچه", "versACe"), ("فیلمنامه_نویس", "filmnAmenevis"), ("واقع_گرا", "vAqe?gerA"),
])
def test_reported_words(lex, word, phones):
    assert loose(first(lex, word).phones) == loose(phones)


@pytest.mark.parametrize("word, bad", [
    ("پانل_های", "hA?i"), ("میانه_های", "hA?i"), ("کتابخانه_های", "hA?i"), ("محدوده_ای", "?A"), ("دکترا", "an"), ("ریتا", "an"), ("روزا", "an"),
])
def test_endings_that_do_not_exist(without, word, bad):
    assert not first(without, word).phones.endswith(bad)


@pytest.mark.parametrize("word, phones", [("خبرنویس", "xabarnevis"), ("ملی_گرا", "melligerA"), ("طبیعت_گرایی", "tabi?atgerA?i")])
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


def test_a_correct_cut_is_among_the_guesses(lex):
    k = lex._known("برافزایشی")
    assert "W-GUESS" in k.flags and next(share(r) for r in k.readings if loose(r.phones) == loose("bar?afzAyeSi")) > 0.2


# ------------------------------------------------------------------------------------------------ after the audit of 20,000 words
def test_a_stem_is_cut_off_whole():
    """surateS is surat + eS: the e belongs to the ending. A stem that ends in a short vowel or -iy was cut wrongly."""
    assert own_words.stem_of("صورتش", "صورت", "surateS") in ("surat", None)
    assert not own_words.ends_well("صورت", "surate") and own_words.ends_well("صورت", "surat") and own_words.ends_well("خانه", "xAne")


@pytest.mark.parametrize("word", ["صورت", "کار", "دختر", "کشور", "کتاب", "رنگ", "آخر", "مادر", "سر", "کردن", "گوش", "تحت", "فاز"])
def test_no_ezafe_sticks_to_a_bare_word(lex, word):
    assert not [p for p in sounds(lex, word) if p.endswith("e")]


@pytest.mark.parametrize("word, gloss", [
    ("صورت", "face"), ("پدر", "father"), ("بود", "to be"), ("می_دهند", "to give"), ("نماز", "prayer"), ("بازیکنان", "player"), ("خدمات", "service"),
    ("نامه_ای", "letter"), ("اقتصادی", "economic"),
])
def test_the_meaning_belongs_to_the_bare_word(lex, word, gloss):
    sense = first(lex, word).sense
    assert gloss in sense and not any(x in sense for x in ("his or her", "my ", "your "))


@pytest.mark.parametrize("word, phones", [
    ("نامه_ای", "nAme?i"), ("خانه_ای", "xAne?i"), ("هسته_ای", "haste?i"), ("نهادهای", "nahAdhA"), ("کردهای", "kordhA"), ("نمودهای", "nemudhA"),
])
def test_he_before_a_half_space_is_no_plural(lex, word, phones):
    assert loose(first(lex, word).phones) == loose(phones)
    wrong = "hA" if word.endswith("ه_ای") else "e?i"
    assert not [p for p in sounds(lex, word) if p.endswith(wrong)]


@pytest.mark.parametrize("word, phones", [
    # a long i at the end of a word is a vowel
    ("غیرنظامی", "qeyrenezAmi"), ("فاطمی", "fAtemi"), ("والی", "vAli"), ("ایوبی", "?ayyubi"), ("غزنوی", "qaznavi"), ("زی", "zi"),
    # ئ between two vowels, and no other word instead of a foreign one
    ("سئول", "se?ul"), ("لئو", "le?o"), ("نوئل", "no?el"), ("سئو", "se?o"), ("سائو", "sA?o"), ("نئو", "ne?o"),
    ("سی_دی", "sidi"), ("بیت_کوین", "bitkoyn"), ("بوش", "buS"), ("مش", "maS"),
    # what is written down beats a guess
    ("نیوجرسی", "niyujersi"), ("آلفا", "?AlfA"), ("راگبی", "rAgbi"), ("تایم", "tAym"), ("لوپز", "lopez"), ("پاتر", "pAter"), ("برایان", "berAyAn"),
    # خود, دوران, the article
    ("خودکشی", "xodkoSi"), ("خودمختار", "xodmoxtAr"), ("دوران", "dowrAn"), ("دورانی", "dowrAni"), ("نورالدین", "nuroddin"), ("العمل", "?ol?amal"), ("الانوار", "?ol?anvAr"),
    ("ملی_گرا", "melligerA"), ("واقع_گرایی", "vAqe?gerAyi"),
    # the verb "-aS" is no rival of a verbal noun
    ("گسترش", "gostareS"), ("پرورش", "parvareS"), ("بلند", "boland"), ("بروند", "beravand"),
    ("پلیموث", "pelimus"),
    ("عمان", "?omAn"), ("بدو", "badv"), ("طیب", "tayyeb"), ("مصرع", "mesra?"), ("هزاره", "hezAre"), ("نبی", "nabi"), ("یکم", "yekom"), ("مفتخر", "moftaxar"), ("یوحنا", "yuhannA"),
    ("کشتی", "keSti"), ("کشتی_کار", "koStikAr"), ("کشتی_کاران", "koStikArAn"), ("ناوگان", "nAvgAn"), ("تیرانداز", "tirandAz"),
])
def test_first_readings_that_the_audit_corrected(lex, word, phones):
    assert first(lex, word).phones == phones


@pytest.mark.parametrize("word, phones", [
    ("قومیت", "qowmiyyat"), ("ذهنیت", "zehniyyat"), ("جنسیت", "jensiyyat"), ("محققان", "mohaqqeqAn"), ("اطلاعات", "?ettelA?At"), ("مسرت", "masarrat"),
    ("بعلت", "be?ellat"), ("تقویت", "taqviyat"), ("تولیت", "towliyat"), ("تربیت", "tarbiyat"), ("ادبیات", "?adabiyyAt"), ("مالیات", "mAliyAt"),
])
def test_doubled_consonants_of_arabic_patterns(lex, word, phones):
    assert first(lex, word).phones == phones


def test_gera_and_gara_are_one_word(lex):
    for word, stem in (("ملی_گرا", "melli"), ("درونگرا", "darun")):
        readings = {r.phones: r for r in lex.readings(z(word))}
        assert readings[stem + "garA"].feats["VariantOf"] == stem + "gerA"


@pytest.mark.parametrize("word, phones", [("کارگران", "kArgarAn"), ("بازیگران", "bAzigarAn"), ("تماشاگران", "tamASAgarAn"), ("ملی_گرایان", "melligerAyAn")])
def test_gar_is_not_gera(lex, word, phones):
    assert first(lex, word).phones == phones


def test_the_hand_written_variant_wins(lex):
    readings = {r.phones: r for r in lex.readings("کشتی") if r.pos == "NOUN"}
    assert readings["kaSti"].feats["VariantOf"] == "keSti" and "VariantOf" not in readings["koSti"].feats


def test_a_stem_judged_by_hand_decides_its_forms(lex):
    for word, phones in (("ادعاهای", "?edde?AhA"), ("کمپین_های", "kampeynhA"), ("چشم_اندازی", "CeSmandAzi"), ("سنسورهای", "sensorhA")):
        assert first(lex, word).phones == phones


@pytest.mark.parametrize("word", ["ناوگان", "بزرگان", "سازندگان", "گذشتگان", "بیگانگان", "وابستگان", "فرهیختگان", "محکومان"])
def test_people_are_nouns(lex, word):
    assert first(lex, word).pos == "NOUN"


@pytest.mark.parametrize("word, main, variant", [
    ("نقاط", "noqAt", "neqAt"), ("علاوه", "?alAve", "?elAve"), ("فیلسوفان", "filsufAn", "filasufAn"), ("نوامبر", "novAmbr", "novambr"), ("خلا", "xala?", "xalA"),
    ("کشتی_ها", "keStihA", "kaStihA"), ("کشتیهای", "keStihA", "kaStihA"), ("کشتی_هایشان", "keStihAyeSAn", "kaStihAyeSAn"),
])
def test_a_second_sound_of_one_word_is_a_variant(lex, word, main, variant):
    readings = {r.phones: r for r in reversed(lex.readings(z(word)))}
    assert lex.readings(z(word))[0].phones == main and "VariantOf" not in readings[main].feats
    assert readings[variant].feats["VariantOf"] == main


@pytest.mark.parametrize("word, phones", [
    ("لوپز", "lopez"), ("رئال", "re?Al"), ("نئو", "ne?o"), ("بمبئی", "bamba?i"), ("نمودهای", "nemudhA"), ("گوستاو", "gustAv"), ("کپنهاگ", "kopenhAg"), ("ترا", "torA"),
    ("منثور", "mansur"), ("تشیع", "taSayyo?"), ("کشتیرانی", "keStirAni"), ("کشتی_سازی", "keStisAzi"), ("دسامبر", "desAmbr"),
])
def test_wrong_sounds_that_the_writers_found(lex, word, phones):
    assert first(lex, word).phones == phones


@pytest.mark.parametrize("word, wrong", [("پرده", "porde"), ("قوس", "qus"), ("نکن", "nakan"), ("نام_های", "nAme?i"), ("برگ_های", "barge?i")])
def test_a_denied_sound_is_no_reading(lex, word, wrong):
    assert wrong not in {r.phones for r in lex.readings(z(word))}


@pytest.mark.parametrize("word, sounds", [
    ("ترکان", ["torkAn", "tarkAn"]), ("صدیقی", ["seddiqi", "sadiqi"]), ("استن", ["?estan", "?oston"]), ("هزاره", ["hezAre", "hazAre"]), ("کشتی", ["keSti", "koSti"]),
    ("کشتی_ها", ["keStihA", "koStihA"]),
])
def test_two_words_stay_a_choice(lex, word, sounds):
    readings = [r for r in lex.readings(z(word)) if "VariantOf" not in r.feats]
    assert [r.phones for r in readings if r.phones in sounds][:2] == sounds
    assert all(r.sense for r in readings if r.phones in sounds)


def test_ship_and_wrestling(lex):
    sense = {r.phones: r.sense for r in lex.readings("کشتی") if r.pos == "NOUN"}
    assert "ship" in sense["keSti"] and "wrestling" in sense["koSti"]


def test_relations_of_sounds():
    assert _relations("mAn=man,men | -mun,min") == ({"man": "mAn", "men": "mAn"}, {"mun", "min"})


def test_every_relation_names_a_living_main_reading(lex):
    for word, (variants, wrong) in lex.related.items():
        sounds = {strict(r.phones) for r in lex.readings(word)}
        assert {strict(m) for m in variants.values()} <= sounds and not sounds & wrong, word


@pytest.mark.parametrize("word, phones", [
    ("جریان_های", "jarayAnhA"), ("ایالت_های", "?eyAlathA"), ("یادگاری", "yAdegAri"), ("سینما", "sinemA"), ("تهیه", "tahiyye"), ("رایانه", "rAyAne"), ("سوزان", "suzAn"),
])
def test_the_main_reading_comes_before_its_variant(lex, word, phones):
    assert first(lex, word).phones == phones and "VariantOf" not in first(lex, word).feats


@pytest.mark.parametrize("word", ["ارثیه_ای", "هوایت_ای", "زیباست_ای", "ابزارهای_ای_اف_ال", "عصای_ای_تی_سی", "_", "_ای", "کتاب_", "_کتاب", "کتاب__ها"])
def test_no_place_of_the_half_space_crashes(lex, word):
    assert isinstance(lex.readings(z(word)), list)


# ------------------------------------------------------------------------------- words that nobody lists, forms and their grammar
@pytest.mark.parametrize("word, phones", [
    ("کمرشکن", "kamarSekan"), ("قندشکن", "qandSekan"), ("غیردیجیتال", "qeyredijitAl"), ("مقصودمان", "maqsudemAn"), ("ضدویروس", "zeddevirus"),
    ("آدم_کشی", "?AdamkoSi"), ("نفت_کش", "naftkeS"), ("کاغذ_بر", "kAqazbor"), ("گردو_شکن", "gerduSekan"),
])
def test_known_parts_beat_a_guess(lex, word, phones):
    assert loose(lex.readings(word.replace("_", "\u200c"))[0].phones) == loose(phones)


def test_a_loan_word_is_reported_as_a_guess(lex):
    for word in ("کوبیلد", "آیشتت"):
        assert "W-GUESS" in lex._known(word).flags


@pytest.mark.parametrize("person, words", [
    ("1Sing", "برایم رویم زیرم برام بهم ازم"), ("2Sing", "برایت رویت زیرت روت برات بهت ازت"), ("3Sing", "برایش رویش روش زیرش براش بهش ازش"),
    ("1Plur", "برایمان رویمان زیرمان رومون برامون"), ("2Plur", "برایتان رویتان زیرتان روتون براتون"),
    ("3Plur", "برایشان رویشان زیرشان روشون براشون"),
])
def test_prepositions_with_a_pronoun(lex, person, words):
    for word in words.split():
        rs = [r for r in lex.readings(word) if r.pos == "ADP" and r.feats.get("Clitic") == person]
        assert rs and rs[0].feats["CliticRole"].startswith("Poss"), word


def test_it_is(lex):
    for word, share in (("آبه", 0.1), ("کتابه", 0.1), ("خوبه", 1.1)):
        found = [r for r in lex.readings(word) if (r.feats.get("Clitic"), r.feats.get("CliticRole")) == ("3Sing", "Cop")]
        assert len(found) == 1 and math.exp(found[0].scores["lex"]) < share, word
    assert not any("Clitic" in r.feats for r in lex.readings("خانه"))


def test_every_personal_form_has_its_person(lex):
    words = "بخوان نخوان برو بیا بنویس بشین پاشو شوی گردم نامند برانگیخت به_دست_آورد رسانده_اند بگذره اند ام بروند نرویم"
    for word in words.split():
        r = next(r for r in lex.readings(word.replace("_", "\u200c")) if r.pos in ("VERB", "AUX"))
        assert r.feats.get("Person") and r.feats.get("Number") and r.feats.get("Mood"), word
    imperative = lex.readings("بخوان")[0]
    assert (imperative.feats["Mood"], imperative.feats["Person"], imperative.feats["Number"]) == ("Imp", "2", "Sing")


def test_another_word_is_no_variant(lex):
    on_him = next(r for r in lex.readings("برش") if r.phones == "bareS")
    assert "VariantOf" not in on_him.feats and on_him.feats["Clitic"] == "3Sing"
    butter = next(r for r in lex.readings("کره_ها".replace("_", "\u200c")) if r.phones == "karehA")
    assert "VariantOf" not in butter.feats


@pytest.mark.parametrize("word, second", [("کره", "korre"), ("کره_اش", "korre?aS"), ("سر", "serr"), ("کشتی", "koSti")])
def test_well_known_second_words_stay_within_reach(lex, word, second):
    rs = lex.readings(word.replace("_", "\u200c"))
    assert rs[0].scores["lex"] - max(r.scores["lex"] for r in rs if r.phones == second) < 2.2


# ------------------------------------------------------------------------------------------------ the second word list
def _table(tmp_path: Path, *rows: str, classes: str = "") -> tuple[dict[str, dict[str, list]], list[str]]:
    (tmp_path / "final_0.tsv").write_text("".join(z(r).replace(" ", "\t").replace("~", " ") + "\n" for r in rows), "utf-8")
    if classes:
        (tmp_path / "pos.tsv").write_text(z(classes), "utf-8")
    problems: list[str] = []
    table = own_words.build(tmp_path, problems)
    return {w: {r[0]: r for r in items} for w, items in table.items()}, problems


def test_table_weights_variants_and_second_words(tmp_path):
    table, problems = _table(
        tmp_path, "تریسی tereysi teresi  person Tracy 1", "پنگ peng   person Peng 0", "منا menA  mennA:0.1:of~us place Mina 1",
        "وضیعت vazi?at   misspelling situation 1", "ادسخر -   fragment unknown 0", "شکسته row", classes="منا\tNOUN\nوضیعت\tNOUN\n")
    main, variant = table["تریسی"]["tereysi"], table["تریسی"]["teresi"]
    assert main[1] == "PROPN" and main[2] > 5 * variant[2] and variant[5] == {"VariantOf": "tereysi"}
    assert 0 < table["پنگ"]["peng"][2] < 0.5 * main[2]
    assert table["منا"]["mennA"][4] == "of us" and "VariantOf" not in table["منا"]["mennA"][5]
    assert table["وضیعت"]["vazi?at"][2] < table["پنگ"]["peng"][2]
    assert "ادسخر" not in table and sum("seven columns" in p for p in problems) == 1


def test_table_marks_second_halves_and_written_ezafe(tmp_path):
    table, _ = _table(
        tmp_path, "وگو ?ogu vagu  fragment (goft)~o~gu 1", "الادب ?al?adab ?ol?adab  native literature 1", "الیگارشی ?oligArSi   loan oligarchy 1",
        "الفتی ?olfati   person Olfati 1", "پانل_های pAnelhAy   inflected panels 1")
    liaison = {ph for by in table.values() for ph, r in by.items() if "Liaison" in r[5]}
    assert liaison == {"?ogu", "?ol?adab"}
    assert "pAnelhA+ye" in table[z("پانل_های")] and "pAnel" in table["پانل"]


def test_an_older_entry_keeps_its_line_and_gains_the_new_word(tmp_path):
    (tmp_path / "words_n1_1.jsonl").write_text(json.dumps(
        {"word": "منا", "readings": [{"phones": "monA", "pos": "NOUN", "usual": 1.0}], "sure": True}, ensure_ascii=False) + "\n", "utf-8")
    table, problems = _table(tmp_path, "منا menA  mennA:0.1:of~us place Mina 1")
    assert set(table["منا"]) == {"monA", "mennA"} and any("both lists" in p for p in problems)


# ------------------------------------------------------------------------------------------------ what is written down beats what is made up
def _private(tmp_path: Path, **shards: str) -> Lexicon:
    for path in DATA.iterdir():
        if path.name not in ("moein.tsv", "dehkhoda.tsv", "names.tsv", *(f"{n}.tsv" for n in shards)):
            (tmp_path / path.name).symlink_to(path)
    for name, text in shards.items():
        (tmp_path / f"{name}.tsv").write_text(text, "utf-8")
    return Lexicon(tmp_path, shards=(*PUBLIC, *(n for n in shards if n not in PUBLIC)))


def test_the_weakest_dictionary_beats_a_made_up_word(tmp_path):
    lexicon = _private(tmp_path, dehkhoda="کمرشکن\tkamarSekan||0.1\n")
    assert first(lexicon, "کمرشکن").phones == "kamarSekan" and share(first(lexicon, "کمرشکن")) > 0.9


def test_two_listed_parts_beat_a_bare_guess(lex):
    for word, phones in (("گردوشکن", "gerduSekan"), ("کمرشکن", "kamarSekan"), ("مهرورزی", "mehrvarzi")):
        assert first(lex, word).phones == phones


def test_old_dictionaries_do_not_overrule_our_own_entry(tmp_path):
    """Measured on 22 words that we were unsure of: the old dictionaries had another, older word nearly every time."""
    old = "پنگ\tpang||0.3\nکروم\tkarum||0.3\n"
    lexicon = _private(tmp_path, own="پنگ\tpeng|PROPN|1.5||Peng\nکروم\tkorom|NOUN|6||chrome\n", wiktionary="", cc0="", geonames="", moein=old, dehkhoda=old)
    assert first(lexicon, "پنگ").phones == "peng" and first(lexicon, "کروم").phones == "korom"


@pytest.mark.parametrize("word, phones", [("بندهای", "bande?i"), ("تیرهای", "tire?i"), ("خانهای", "xAne?i")])
def test_a_lost_half_space_is_within_reach(lex, word, phones):
    assert phones in sounds(lex, word)
    assert not any(p.endswith("e?i") for p in sounds(lex, word[:-3] + "_های"))


def _said(lex: Lexicon, text: str) -> list[Reading]:
    words = [Word(w, w, 0, 0, Kind.WORD if w != "." else Kind.PUNCT) for w in text.split()]
    lex.annotate(Utterance(text, [Sentence(words, 0, 0)]))
    return [w.readings[0] for w in words if w.readings]


def test_second_halves_need_a_first_one(lex):
    assert [r.phones for r in _said(lex, "گفت وگو")][1] == "?ogu" and [r.phones for r in _said(lex, "آب وهوا")][1] == "?ohavA"
    for text in ("وگو", "وهوا", "الادب", "آب . وهوا"):
        r = _said(lex, text)[-1]
        assert "Liaison" not in r.feats and "VariantOf" not in r.feats, text
    assert _said(lex, "علم الادب")[1].phones == "?ol?adab" and _said(lex, "از الادب")[1].phones == "?al?adab"
    assert [r.phones for r in _said(lex, "گفت و گو")][1:] == [lex.readings("و")[0].phones, lex.readings("گو")[0].phones]


@pytest.mark.parametrize("word, second", [
    ("قوام", "qavAm"), ("یون", "yon"), ("نیچه", "neyCe"), ("آرد", "?Arad"), ("غلات", "qolAt"), ("ربع", "rab?"), ("رسد", "rasad"), ("سموم", "samum"),
    ("عقیلی", "?oqeyli"), ("باین", "bAyen"),
])
def test_rare_words_are_offered(lex, word, second):
    assert second in sounds(lex, word)


@pytest.mark.parametrize("shards", [None, ("own", "wiktionary", "cc0", "geonames", "titles")])
@pytest.mark.parametrize("word", ["پهناوری", "سختی", "جدیدی", "عجیبی", "زیادی", "مختلفی", "بیشتری", "گرانی", "نادانی", "زیبنده‌ای"])
def test_an_adjective_keeps_its_i_whoever_lists_it(shards, word):
    first = Lexicon(shards=shards).readings(word)[0]
    assert (first.pos, first.feats.get("Ye")) == ("ADJ", "i")


@pytest.mark.parametrize("word", ["گرانی", "نادانی", "سختی", "پهناوری", "بزرگی", "زیبایی"])
def test_an_adjective_with_i_is_also_the_name_of_the_quality(word):
    found = {(r.pos, r.feats.get("Ye")) for r in Lexicon().readings(word)}
    assert {("ADJ", "i"), ("NOUN", None)} <= found


@pytest.mark.parametrize("word", ["مختلفی", "بیشتری", "دومی"])
def test_no_quality_from_participles_comparatives_and_ordinals(word):
    assert all(r.pos != "NOUN" for r in Lexicon().readings(word))


def test_the_second_class_does_not_put_another_sound_first():
    assert Lexicon().readings("شادمانی")[0].phones == "SAdmAni"


def test_a_weak_shard_does_not_make_a_verb_a_noun():
    assert Lexicon().readings("شوند")[0].pos == "VERB"


@pytest.mark.parametrize(("word", "phones"), [("تله‌کابین", "telekAbin"), ("تک‌بعدی", "takbo?di"), ("ری‌استارت", "ri?estArt")])
def test_wrong_labels_of_the_corpus_are_corrected(word, phones):
    assert [r.phones for r in Lexicon().readings(word)] == [phones]


def test_you_planted():
    assert any(r.phones == "keSti" and r.pos == "VERB" for r in Lexicon().readings("کشتی"))


@pytest.mark.parametrize(("word", "pos"), [("بی‌محل", "ADJ"), ("بی‌نتیجه", "ADJ"), ("سنگین‌وزن", "ADJ"), ("توصیف‌شده", "ADJ"), ("طرح‌ریزی", "NOUN"),
                                           ("رمان‌نویس", "NOUN"), ("پژوهشگاه", "NOUN"), ("علی‌اکبر", "PROPN"), ("به‌شدت", "ADV")])
def test_a_formation_gives_its_class_to_a_word_without_one(word, pos):
    assert Lexicon().readings(word)[0].pos == pos


def test_other_classes_of_frequent_words():
    assert "ADJ" in Lexicon().readings("باز")[0].feats["AltPOS"].split("|")


@pytest.mark.parametrize(("word", "phones"), [
    ("میافته", "miyofte"), ("بیافته", "biyofte"), ("نمیافته", "nemiyofte"), ("میافتم", "miyoftam"), ("نیافتاد", "nayoftAd"),       # افتادن
    ("بیابد", "biyAbad"), ("می‌یافت", "miyAft"),                                                                                # یافتن
    ("همونطور", "hamuntowr"), ("هرطور", "hartowr"), ("اینطور", "?intowr"), ("گرونترین", "geruntarin"), ("مهربونتر", "mehrabuntar"),
    ("پیشرفته‌ست", "piSraftast"), ("خسته‌ست", "xastast"), ("اونیکه", "?unike"), ("چیزیکه", "Cizike"), ("جوونا", "javunA"),
    ("وانگذاشته", "vAnagozASte"), ("سایزش", "sAyzaS"), ("ادمایی", "?AdamAyi"), ("تایمتو", "tAymeto"), ("شوریشو", "SuriSo")])
def test_spoken_words_written_joined(word, phones):
    assert Lexicon().readings(word)[0].phones == phones


@pytest.mark.parametrize("word, sound", [
    ("دیدنمان", "didanemAn"), ("بودن‌مان", "budanemAn"), ("رفتنشان", "raftaneSAn"), ("آمدنتان", "?AmadanetAn"), ("مادرمان", "mAdaremAn"),
    ("برادرتان", "barAdaretAn"), ("دل‌شان", "deleSAn"), ("توانایی‌تان", "tavAnAyitAn"), ("کمکمون", "komakemun"),
    ("درمان", "darmAn"), ("تیرکمان", "tirkamAn"), ("پرلمان", "parlamAn"), ("بی‌گمان", "bigomAn"), ("آنیستون", "?Aniston"), ("جلوشون", "jelowSun")])
def test_the_ending_of_our_your_their_is_no_guess(lex, word, sound):
    """A label of the corpus that drops the link («didanmAn») gives way to the grammar; words that only look so do not."""
    assert lex.readings(word)[0].phones == sound


@pytest.mark.parametrize("word, sound", [
    ("تسلا", "teslA"), ("تویوتا", "toyotA"), ("سیکو", "seyko"), ("ایسوس", "?eysus"), ("سامسونگ", "sAmsung"), ("جی‌پگ", "jeypeg"),
    ("انسولین", "?ansulin"), ("صندوقدار", "sanduqdAr"), ("صندوق‌دار", "sanduqdAr"), ("سمایی", "samAyi"), ("مایکروسافت", "mAykrosAft"),
    ("کیان", "kiyAn"), ("کیانی", "kiyAni"), ("سامسونگی", "sAmsungi"), ("گلی‌اش", "geliyaS")])
def test_names_and_loans_of_the_first_blind_test(lex, word, sound):
    assert lex.readings(word)[0].phones == sound
