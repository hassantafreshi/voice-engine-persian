"""The symbol table: priors, merging, typed diacritics, unknown words, shards, annotation."""
from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pve.ir import Ezafe, Kind, Reading
from pve.lexicon import SHARDS, Lexicon
from pve.lexicon.lexicon import DATA
from pve.lexicon.marks import split_marks
from pve.lexicon.pool import loose
from pve.phonemes import is_valid
from pve.text import parse


@pytest.fixture(scope="module")
def lex() -> Lexicon:
    return Lexicon()


def live(lex: Lexicon, word: str) -> list[Reading]:
    return [r for r in lex.readings(word) if not r.pruned_by]


def sounds(lex: Lexicon, word: str) -> list[str]:
    return [loose(r.phones) for r in live(lex, word)]


# ------------------------------------------------------------------------------------------------ priors
@pytest.mark.parametrize("word, phones", [
    ("به", "be"), ("که", "ke"), ("را", "rA"), ("از", "?az"), ("در", "dar"), ("با", "bA"), ("تا", "tA"), ("بر", "bar"), ("هر", "har"), ("هم", "ham"),
    ("این", "?in"), ("آن", "?An"), ("و", "va"), ("یا", "yA"), ("اگر", "?agar"), ("من", "man"), ("تو", "to"), ("او", "?u"), ("ما", "mA"), ("است", "?ast"),
    ("شد", "Sod"), ("کرد", "kard"), ("بود", "bud"), ("گفت", "goft"), ("سر", "sar"), ("دل", "del"), ("آب", "?Ab"), ("پدر", "pedar"), ("مادر", "mAdar"),
    ("کتاب", "ketAb"), ("ایران", "?irAn"), ("تهران", "tehrAn"), ("علی", "?ali"), ("محمد", "mohammad"), ("خوب", "xub"), ("بزرگ", "bozorg"), ("چند", "Cand"),
    ("خواهر", "xAhar"), ("خواب", "xAb"), ("خود", "xod"), ("مسئول", "mas?ul"), ("دو", "do"), ("نو", "now"), ("جلو", "jelow"), ("خسرو", "xosrow"),
])
def test_most_frequent_reading_first(lex, word, phones):
    assert sounds(lex, word)[0] == loose(phones)


@pytest.mark.parametrize("word, wanted", [
    ("کشتی", "kaSti koSti"), ("مهر", "mehr mohr"), ("گل", "gol gel"), ("کرم", "kerem kerm karam"), ("شکر", "Sekar Sokr"), ("ملک", "melk molk malek malak"),
    ("سم", "samm som"), ("مرد", "mard mord"), ("گرد", "gard gerd"), ("سیر", "sir seyr"), ("نقل", "naql noql"), ("پست", "past post"), ("جنگ", "jang"),
    ("مشک", "maSk moSk"), ("قدر", "qadr"), ("خرد", "xerad xord"), ("تن", "tan"), ("دور", "dur dowr"), ("سنت", "sonnat sent"), ("کشته", "koSte keSte"),
    ("معین", "mo?ayyan mo?in"), ("مبلغ", "mablaq moballeq"), ("اعمال", "?a?mAl ?e?mAl"), ("بنا", "banA bannA"), ("سری", "seri serri sari"), ("حرف", "harf"),
])
def test_true_homographs_keep_every_reading(lex, word, wanted):
    got = {r.phones.lstrip("?") for r in live(lex, word)}
    assert {w.lstrip("?") for w in wanted.split()} <= got


def test_shares_are_a_distribution(lex):
    for word in ("کشتی", "می‌رود", "گل", "خانه‌ها", "معین", "قسطنطنیه"):
        shares = [math.exp(r.scores["lex"]) for r in lex.readings(word)]
        assert shares == sorted(shares, reverse=True) and sum(shares) == pytest.approx(1.0, abs=0.01)


def test_free_variants_collapse_to_todays_standard(lex):
    """شَکَر is the old and regional form: kept, marked, far below Sekar."""
    r = {x.phones: x for x in lex.readings("شکر")}
    assert r["Sekar"].scores["lex"] > -1.0
    assert "Sakar" not in r or (r["Sakar"].register == "literary" and r["Sakar"].scores["lex"] < -3.0)


def test_old_dictionaries_never_outrank_todays_use(lex):
    for word in ("کتاب", "شیر", "دست", "خانه", "روز", "کار", "سال", "مردم", "زمان", "جهان"):
        first, *rest = lex.readings(word)
        assert first.register != "literary"
        for r in rest:
            if set(r.sources) <= {"lex:moein", "lex:dehkhoda"}:
                assert r.register == "literary" and r.scores["lex"] < math.log(0.021)


def test_each_reading_names_its_sources_and_is_valid(lex):
    for word in ("کشتی", "می‌خوانم", "کتابخانه", "اراک", "زرلیو", "شکیبایی"):
        for r in lex.readings(word):
            assert r.sources and is_valid(r.phones), r


# ------------------------------------------------------------------------------------------------ typed diacritics
@pytest.mark.parametrize("typed, wanted", [
    ("کُشتی", {"koSti"}), ("کَشتی", {"kaSti"}), ("کِشتی", {"keSti"}), ("مُهر", {"mohr"}), ("مِهر", {"mehr"}), ("گِل", {"gel"}), ("گُل", {"gol"}),
    ("مَلِک", {"malek"}), ("مَلَک", {"malak"}), ("مُلک", {"molk"}), ("معیّن", {"moayyan"}), ("بنّا", {"bannA"}), ("کِرم", {"kerm", "kerem"}), ("سِرّی", {"serri"}),
])
def test_marks_decide(lex, typed, wanted):
    """What the marks leave open («مُلک» may also be the rare molok) stays below what they point to."""
    bare = {r.phones for r in lex.readings(split_marks(typed)[0])}
    first = live(lex, typed)[0].phones.replace("?", "")
    assert first in wanted and len({r.phones for r in live(lex, typed)}) < max(2, len(bare))


def test_partial_marks_leave_the_rest_open(lex):
    assert {"malek", "malak"} <= set(sounds(lex, "مَلک")) and "melk" not in sounds(lex, "مَلک") and "molk" not in sounds(lex, "مَلک")


def test_contradicted_readings_are_out(lex):
    for typed, gone in (("کُشتی", "kaSti"), ("مِهر", "mohr"), ("گِل", "gol"), ("مَلَک", "malek"), ("کِرم", "karam"), ("معیّن", "mo?in")):
        assert gone not in {r.phones for r in live(lex, typed)}, typed


def test_marks_prune_and_never_delete(lex):
    readings = lex.readings("کُشتی")
    assert any(r.phones == "kaSti" and r.pruned_by == "marks" for r in readings)
    assert all(r.hard for r in readings if r.phones == "koSti")


def test_marks_win_over_every_dictionary(lex):
    """Nothing known sounds like that: the typed vowels are obeyed all the same."""
    assert sounds(lex, "کِتُب")[0] == "ketob"
    u = lex.annotate(parse("کِتُب را دیدم."))
    assert "W-GUESS" in u.words[0].flags


# ------------------------------------------------------------------------------------------------ unknown words
def test_unknown_word_is_guessed_and_flagged(lex):
    u = lex.annotate(parse("بلغزاشیوندان را دیدم."))
    w = u.words[0]
    assert "W-GUESS" in w.flags and w.readings and all(r.sources == ("guess",) for r in w.readings)
    assert "W-GUESS" not in u.words[2].flags


def test_every_word_gets_a_reading(lex):
    for word in ("ژقژق", "آآآ", "ء", "ب", "ققنوسانه", "خخخخخ", "اااااا", "ئ", "ی‌ی", "ه‌ه"):
        assert lex.readings(word), word


def test_a_guesser_can_be_plugged_in():
    class Fixed:
        def guess(self, word, n):
            return [("zerliyo", 0.0)]
    assert Lexicon(shards=[], guesser=Fixed()).readings("ژقژقپ")[0].phones == "zerliyo"


# ------------------------------------------------------------------------------------------------ annotation
def test_annotate_fills_words_and_keeps_what_is_there(lex):
    u = parse("۵ کتاب خریدم، «سلام» گفت.")
    before = [list(w.readings) for w in u.words]
    lex.annotate(u)
    for w, old in zip(u.words, before):
        assert bool(w.readings) == (w.kind is Kind.WORD) or old, w
        if old:
            assert w.readings == old
        assert w.chosen == -1


def test_written_ezafe_becomes_hard(lex):
    u = lex.annotate(parse("برای علی، خانه‌ی ما"))
    by = {w.norm: w for w in u.words}
    assert by["برای"].ezafe_hard is Ezafe.YE and by["برای"].readings[0].phones == "barA"


def test_results_are_the_callers_own(lex):
    a = lex.readings("کشتی")
    a[0].scores["x"] = 1.0
    a[0].pruned_by = "x"
    b = lex.readings("کشتی")
    assert "x" not in b[0].scores and not b[0].pruned_by


# ------------------------------------------------------------------------------------------------ shards and licences
@pytest.mark.parametrize("off", [["moein", "dehkhoda"], ["wiktionary"], ["cc0"], ["geonames", "names"], list(SHARDS)])
def test_engine_works_without_any_shard(off):
    lex = Lexicon(shards=set(SHARDS) - set(off))
    for word in ("کشتی", "می‌رود", "به", "معین", "شکر", "ملک"):
        readings = lex.readings(word)
        assert readings and not any(s == f"lex:{o}" for r in readings for s in r.sources for o in off)
    assert {"kaSti", "koSti"} <= {r.phones for r in lex.readings("کشتی")}


def test_unknown_shard_name_is_an_error():
    with pytest.raises(ValueError):
        Lexicon(shards=["cc0", "nosuch"])


def test_licences_are_recorded_and_gpl_data_is_absent():
    sources = json.loads((DATA / "sources.json").read_text("utf-8"))
    for path in DATA.glob("*.tsv"):
        if path.stem in SHARDS or path.stem in ("curated", "verbs", "preverbs", "guess"):
            assert sources[path.name]["licence"], path.name
    assert "CC BY-SA" in sources["wiktionary.tsv"]["licence"] and "wiktionary.org" in sources["wiktionary.tsv"]["credit"]
    assert "CC BY" in sources["geonames.tsv"]["licence"] and "geonames.org" in sources["geonames.tsv"]["credit"]
    assert "gpl" not in json.dumps(sources).lower() and "kaamel" not in json.dumps(sources).lower()


def test_size_for_git():
    assert (DATA / "letters.onnx").stat().st_size < 5e6 and (DATA / "titles.tsv").stat().st_size < 6e6
    assert sum((DATA / f"{n}.tsv").stat().st_size for n in (*SHARDS, "curated", "verbs", "preverbs", "guess") if (DATA / f"{n}.tsv").exists()) < 18e6


# ------------------------------------------------------------------------------------------------ cost
def test_load_time_and_lookup_time():
    """Processor time, so that a busy machine does not fail the test."""
    code = ("import time, json; t = time.process_time(); from pve.lexicon import Lexicon; l = Lexicon(); a = time.process_time(); "
            "l.readings('می‌خواند'); print(json.dumps(a - t))")
    src = str(Path(__file__).resolve().parents[1] / "src")
    out = min(float(subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": src, "OMP_NUM_THREADS": "1"}, capture_output=True,
                                   text=True, check=True).stdout) for _ in range(3))
    assert out < 0.5
    lex = Lexicon()
    words = [line.split(b"\t", 1)[0].decode() for line in (DATA / "cc0.tsv").open("rb")][::300]
    t = time.process_time()
    for w in words:
        lex.readings(w)
    assert (time.process_time() - t) / len(words) < 0.02


def test_no_string_breaks_the_lookup(lex):
    """Random letters, marks and ZWNJs, and absurd lengths: always a sayable reading, never slow."""
    rng = random.Random(3)
    letters, marks = "آابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیءئ\u200c", "َُِّْٰٔ"
    strings = ["".join(rng.choice(letters + (marks if i % 3 == 0 else "")) for _ in range(rng.choice([1, 2, 3, 5, 8, 13, 20]))) for i in range(300)]
    strings += ["کتاب" * 100, "کتاب\u200c" * 60, "ا" * 1000, "\u200c", "ّ"]
    t = time.process_time()
    for s in strings:
        readings = lex.readings(s)
        assert readings or not s.strip("\u200c" + marks), s
        assert all(is_valid(r.phones) for r in readings) and (not readings or any(not r.pruned_by for r in readings)), s
    assert time.process_time() - t < 20
