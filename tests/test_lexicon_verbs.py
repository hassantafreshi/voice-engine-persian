"""Verb paradigms, written from the grammar and not from the engine's output."""
from __future__ import annotations

import math

import pytest

from pve.lexicon import Lexicon
from pve.lexicon.pool import loose


@pytest.fixture(scope="module")
def lex() -> Lexicon:
    """Without any dictionary: what is tested here is the morphology."""
    return Lexicon(shards=[])


def shares(lex: Lexicon, word: str) -> dict[str, float]:
    """Sound -> its share; one sound can belong to several analyses."""
    out: dict[str, float] = {}
    for r in lex.readings(word):
        out[loose(r.phones)] = out.get(loose(r.phones), 0.0) + math.exp(r.scores["lex"])
    return out


# infinitive | present 1sg | subjunctive 3sg | negative past 3pl | perfect 1sg | past progressive 2sg
PARADIGMS = """
رفتن raftan | می‌روم miravam | برود beravad | نرفتند naraftand | رفته‌ام rafte?am | می‌رفتی mirafti
آمدن ?Amadan | می‌آیم mi?Ayam | بیاید biyAyad | نیامدند nayAmadand | آمده‌ام ?Amade?am | می‌آمدی mi?Amadi
گفتن goftan | می‌گویم miguyam | بگوید beguyad | نگفتند nagoftand | گفته‌ام gofte?am | می‌گفتی migofti
کردن kardan | می‌کنم mikonam | بکند bekonad | نکردند nakardand | کرده‌ام karde?am | می‌کردی mikardi
شدن Sodan | می‌شوم miSavam | بشود beSavad | نشدند naSodand | شده‌ام Sode?am | می‌شدی miSodi
دادن dAdan | می‌دهم midaham | بدهد bedahad | ندادند nadAdand | داده‌ام dAde?am | می‌دادی midAdi
زدن zadan | می‌زنم mizanam | بزند bezanad | نزدند nazadand | زده‌ام zade?am | می‌زدی mizadi
دیدن didan | می‌بینم mibinam | ببیند bebinad | ندیدند nadidand | دیده‌ام dide?am | می‌دیدی mididi
خواستن xAstan | می‌خواهم mixAham | بخواهد bexAhad | نخواستند naxAstand | خواسته‌ام xAste?am | می‌خواستی mixAsti
خواندن xAndan | می‌خوانم mixAnam | بخواند bexAnad | نخواندند naxAndand | خوانده‌ام xAnde?am | می‌خواندی mixAndi
خوردن xordan | می‌خورم mixoram | بخورد bexorad | نخوردند naxordand | خورده‌ام xorde?am | می‌خوردی mixordi
نوشتن neveStan | می‌نویسم minevisam | بنویسد benevisad | ننوشتند naneveStand | نوشته‌ام neveSte?am | می‌نوشتی mineveSti
گرفتن gereftan | می‌گیرم migiram | بگیرد begirad | نگرفتند nagereftand | گرفته‌ام gerefte?am | می‌گرفتی migerefti
دانستن dAnestan | می‌دانم midAnam | بداند bedAnad | ندانستند nadAnestand | دانسته‌ام dAneste?am | می‌دانستی midAnesti
توانستن tavAnestan | می‌توانم mitavAnam | بتواند betavAnad | نتوانستند natavAnestand | توانسته‌ام tavAneste?am | می‌توانستی mitavAnesti
رسیدن residan | می‌رسم miresam | برسد beresad | نرسیدند naresidand | رسیده‌ام reside?am | می‌رسیدی miresidi
گذاشتن gozAStan | می‌گذارم migozAram | بگذارد begozArad | نگذاشتند nagozAStand | گذاشته‌ام gozASte?am | می‌گذاشتی migozASti
گذشتن gozaStan | می‌گذرم migozaram | بگذرد begozarad | نگذشتند nagozaStand | گذشته‌ام gozaSte?am | می‌گذشتی migozaSti
نشستن neSastan | می‌نشینم mineSinam | بنشیند beneSinad | ننشستند naneSastand | نشسته‌ام neSaste?am | می‌نشستی mineSasti
شنیدن Senidan | می‌شنوم miSenavam | بشنود beSnavad | نشنیدند naSenidand | شنیده‌ام Senide?am | می‌شنیدی miSenidi
فروختن foruxtan | می‌فروشم miforuSam | بفروشد beforuSad | نفروختند naforuxtand | فروخته‌ام foruxte?am | می‌فروختی miforuxti
شناختن SenAxtan | می‌شناسم miSenAsam | بشناسد beSenAsad | نشناختند naSenAxtand | شناخته‌ام SenAxte?am | می‌شناختی miSenAxti
ساختن sAxtan | می‌سازم misAzam | بسازد besAzad | نساختند nasAxtand | ساخته‌ام sAxte?am | می‌ساختی misAxti
سوختن suxtan | می‌سوزم misuzam | بسوزد besuzad | نسوختند nasuxtand | سوخته‌ام suxte?am | می‌سوختی misuxti
پختن poxtan | می‌پزم mipazam | بپزد bepazad | نپختند napoxtand | پخته‌ام poxte?am | می‌پختی mipoxti
ریختن rixtan | می‌ریزم mirizam | بریزد berizad | نریختند narixtand | ریخته‌ام rixte?am | می‌ریختی mirixti
خریدن xaridan | می‌خرم mixaram | بخرد bexarad | نخریدند naxaridand | خریده‌ام xaride?am | می‌خریدی mixaridi
فرستادن ferestAdan | می‌فرستم miferestam | بفرستد beferestad | نفرستادند naferestAdand | فرستاده‌ام ferestAde?am | می‌فرستادی miferestAdi
افتادن ?oftAdan | می‌افتم mi?oftam | بیفتد biyoftad | نیفتادند nayoftAdand | افتاده‌ام ?oftAde?am | می‌افتادی mi?oftAdi
آوردن ?Avardan | می‌آورم mi?Avaram | بیاورد biyAvarad | نیاوردند nayAvardand | آورده‌ام ?Avarde?am | می‌آوردی mi?Avardi
ایستادن ?istAdan | می‌ایستم mi?istam | بایستد be?istad | نایستادند na?istAdand | ایستاده‌ام ?istAde?am | می‌ایستادی mi?istAdi
خوابیدن xAbidan | می‌خوابم mixAbam | بخوابد bexAbad | نخوابیدند naxAbidand | خوابیده‌ام xAbide?am | می‌خوابیدی mixAbidi
پذیرفتن paziroftan | می‌پذیرم mipaziram | بپذیرد bepazirad | نپذیرفتند napaziroftand | پذیرفته‌ام pazirofte?am | می‌پذیرفتی mipazirofti
برگشتن bargaStan | برمی‌گردم barmigardam | برگردد bargardad | برنگشتند barnagaStand | برگشته‌ام bargaSte?am | برمی‌گشتی barmigaSti
برداشتن bardAStan | برمی‌دارم barmidAram | بردارد bardArad | برنداشتند barnadAStand | برداشته‌ام bardASte?am | برمی‌داشتی barmidASti
درآوردن dar?Avardan | درمی‌آورم darmi?Avaram | درآورد dar?Avarad | درنیاوردند darnayAvardand | درآورده‌ام dar?Avarde?am | درمی‌آوردی darmi?Avardi
"""
ROWS = [[f.split(maxsplit=1) for f in line.split("|")] for line in PARADIGMS.strip().splitlines()]


@pytest.mark.parametrize("row", ROWS, ids=[r[0][0] for r in ROWS])
def test_paradigm(lex, row):
    for word, phones in row:
        phones = phones.replace(" ", "")
        got = shares(lex, word)
        assert got.get(loose(phones), 0.0) > 0.01, (word, phones, got)


SIX = {
    "می‌رو": ("mirav", ["م am", "ی i", "د ad", "یم im", "ید id", "ند and"], "Pres"),
    "نمی‌رفت": ("nemiraft", ["م am", "ی i", " ", "یم im", "ید id", "ند and"], "Past"),
    "گفته‌": ("gofte", ["ام ?am", "ای ?i", "است ?ast", "ایم ?im", "اید ?id", "اند ?and"], "Past"),
}


@pytest.mark.parametrize("stem", SIX)
def test_all_persons_carry_agreement(lex, stem):
    phones, endings, tense = SIX[stem]
    for (person, number), ending in zip([("1", "Sing"), ("2", "Sing"), ("3", "Sing"), ("1", "Plur"), ("2", "Plur"), ("3", "Plur")], endings):
        let, _, ph = ending.partition(" ")
        r = lex.readings(stem + let)[0]
        assert loose(r.phones) == loose(phones + ph.strip())
        assert (r.pos, r.feats["Person"], r.feats["Number"], r.feats["Tense"]) == ("VERB", person, number, tense)
        assert r.feats.get("Polarity", "Pos") == ("Neg" if stem.startswith("ن") else "Pos")


@pytest.mark.parametrize("word, phones", [
    ("خواهم", "xAham"), ("نخواهد", "naxAhad"), ("خواهند‌رفت", "xAhandraft"), ("باشد", "bASad"), ("نباشند", "nabASand"),
    ("هستم", "hastam"), ("نیست", "nist"), ("نبود", "nabud"), ("بودند", "budand"), ("دارم", "dAram"), ("ندارند", "nadArand"), ("داشته‌باشد", "dASte bASad"),
    ("آمده‌بود", "?Amade bud"), ("باید", "bAyad"), ("نباید", "nabAyad"), ("برو", "boro"), ("بیا", "biyA"), ("نگو", "nagu"), ("بگو", "begu"), ("بده", "bede"),
    ("مکن", "makon"), ("ببر", "bebar"), ("بنشین", "beneSin"), ("رونده", "ravande"), ("گوینده", "guyande"), ("خواندنی", "xAndani"), ("نگفته", "nagofte"),
    ("ببینمت", "bebinamat"), ("دیدمش", "didamaS"), ("می‌خواهمت", "mixAhamat"),
])
def test_other_forms(lex, word, phones):
    assert loose(phones.replace(" ", "")) in {loose(r.phones) for r in lex.readings(word)[:3]}


# what people type in a chat
SPOKEN = """
میرم miram | میره mire | میریم mirim | میرن miran | نمیرم nemiram | برم beram | بره bere | رفتن raftan | میگم migam | میگه mige | میگن migan | بگم begam
میشه miSe | نمیشه nemiSe | میشن miSan | بشه beSe | میدم midam | میده mide | بدم bedam | میخوام mixAm | نمیخوام nemixAm | میخواد mixAd | بخوان bexAn
میاد miyAd | میام miyAm | نمیاد nemiyAd | بیاد biyAd | میتونم mitunam | نمیتونه nemitune | بتونه betune | میدونم midunam | نمیدونم nemidunam | میدونه midune
میکنه mikone | نمیکنن nemikonan | بکنه bekone | میخونه mixune | میمونم mimunam | میذارم mizAram | بذار bezAr | نذار nazAr | میارم miyAram | بیارن biyAran
وایسا vAysA | میشینه miSine | بشین beSin | دارن dAran | نداره nadAre | اومدم ?umadam | نیومد nayumad | گفتن goftan | نیستن nistan | هستن hastan
"""
CHAT = [x.split() for line in SPOKEN.strip().splitlines() for x in line.split("|")]


@pytest.mark.parametrize("word, phones", CHAT, ids=[w for w, _ in CHAT])
def test_spoken_forms(lex, word, phones):
    readings = lex.readings(word)
    assert loose(phones) in {loose(r.phones) for r in readings[:4]}, [r.phones for r in readings]


def test_register_of_spoken_forms(lex):
    assert lex.readings("میره")[0].register == "colloquial"
    assert lex.readings("می‌رود")[0].register == ""


@pytest.mark.parametrize("word, sounds", [
    ("می‌کشد", {"mikeSad", "mikoSad"}), ("ببرم", {"bebaram", "beboram"}), ("می‌خورد", {"mixorad", "mixord"}), ("نخواند", {"naxAnad", "naxAnd"}),
    ("برد", {"bord", "barad"}), ("کند", {"kand", "konad", "kond"}), ("شد", {"Sod"}), ("می‌گذارند", {"migozArand"}), ("برند", {"barand", "berand"}),
    ("بردم", {"bordam"}), ("کنی", {"koni", "kani"}), ("مردم", {"mardom", "mordam"}), ("می‌برند", {"mibarand", "miborand"}),
])
def test_homographs_inside_the_paradigm(lex, word, sounds):
    got = {loose(r.phones) for r in lex.readings(word)}
    assert {loose(s) for s in sounds} <= got


def test_past_and_present_of_one_spelling_differ_in_tense(lex):
    found = {(loose(r.phones), r.feats.get("Tense")) for r in lex.readings("می‌خواند")}
    assert {("mixAnad", "Pres"), ("mixAnd", "Past")} <= found
