"""Fixed pairs with «و»: raft-o-Amad is one noun, «علی آمد و رفت» two verbs. All sentences were written by hand for this
project; development set. With the structural model and without it, as in test_passes_with_model.py."""
import os
import sys
from pathlib import Path

import pytest

from pve.compiler import DATA, Compiler, Options
from pve.ir import Break
from pve.passes import pairs
from pve.passes.postlex import Style

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/passes"))
from public import public_shards

# sentence, what is said somewhere in it (words with a space between them; a pause would show as a comma)
ONE_NOUN = [
    ("وزیران با هم گفت و گو کردند.", "goft o gu kardand"),
    ("گفت و گوی شما تا شب ادامه داشت.", "goft o guye SomA"),
    ("این گفت و گوها نتیجه‌ای نداشت.", "goft o guhA"),
    ("رفت و آمد کامیون‌ها ممنوع است.", "raft o ?Amade kAmiyonhA"),
    ("راننده ما بین دو بندر رفت و آمد داشت.", "raft o ?Amad dASt"),
    ("پل برای رفت و آمد باز شد.", "raft o ?Amad"),
    ("پلیس در جست و جوی دزد است.", "jost o juye dozd"),
    ("کارگر فرش‌های کهنه را شست و شو داد.", "Sost o Su dAd"),
    ("در این درگیری زد و خورد شد.", "zad o xord Sod"),
    ("همه کم و بیش خبر داشتند.", "kam o biS"),
    ("خلق و خوی برادرم عوض شده است.", "xolq o xuye barAdaram"),
    ("آب و هوای شیراز را دوست دارم.", "?Ab o havAye SirAz"),
    ("سر و صدای همسایه‌ها نگذاشت بخوابم.", "sar o sedAye hamsAyehA"),
    ("شهرداری جلوی ساخت و ساز را گرفت.", "sAxt o sAz rA"),
    ("کشت و کار در این دشت رونق دارد.", "keSt o kAr"),
    ("گل و لای کف استخر را شستند.", "gel o lAy"),
    ("وزارت آموزش و پرورش بخشنامه داد.", "?AmuzeS o parvareS"),
]

# the same words, or words like them, in two clauses
TWO_CLAUSES = [
    ("خواهرم این را گفت و گو اینکه خودش باور نداشت.", "va gu"),
    ("علی آمد و رفت.", "?Amad va raft"),
    ("مهمان دیروز رفت و آمد.", "raft va ?Amad"),
    ("سارا رفت و آمد و نشست.", "raft va ?Amad va neSast"),
    ("دشمن را کشت و کار تمام شد.", "koSt, va kAr"),
    ("مادر غذا پخت و بچه‌ها خوردند.", "poxt, va baCCehA"),
    ("او در را بست و رفت.", "bast va raft"),
]


@pytest.fixture(scope="module", params=["without the model", "with the model"])
def c(request):
    if request.param == "without the model":
        return Compiler.load(structure="", shards=public_shards())
    where = Path(os.environ.get("PVE_STRUCTURE") or DATA / "structure")
    if not (where / "structure.onnx").exists():
        pytest.skip("no weights of the structural model")
    pytest.importorskip("onnxruntime")
    return Compiler.load(structure=where, shards=public_shards())


def said(c, text, **style):
    return c.phones(c.compile(text), Style(**style)).replace(" ,", ",")


@pytest.mark.parametrize(("text", "phones"), ONE_NOUN)
def test_one_noun(c, text, phones):
    assert phones in said(c, text)


@pytest.mark.parametrize(("text", "phones"), TWO_CLAUSES)
def test_two_clauses(c, text, phones):
    assert phones in said(c, text)


def test_the_careful_style_and_the_switch(c):
    text = "پل برای رفت و آمد باز شد."
    assert "raft va ?Amad" in said(c, text, link_o="never")
    u = c.compile(text, Options(off=frozenset(["pairs"])))
    assert "raft o ?Amad" not in c.phones(u)


def test_no_pause_inside_a_pair(c):
    u = c.compile("همه می‌دانند که در این خیابان باریک و قدیمی رفت و آمد کامیون‌های سنگین از صبح تا شب ممنوع است.")
    k = next(i for i, w in enumerate(u.words) if w.norm == "رفت")
    assert u.words[k].brk is Break.NONE and u.words[k + 1].brk is Break.NONE


def test_the_table():
    """Homographs carry the sound of the pair; a word made of two foreign halves is no pair."""
    table = pairs.load()
    assert table["خلق", "خو"] == ("xolq", "xu") and table["کند", "کاو"][0] == "kand"
    assert ("کیل", "متر") not in table and ("نی", "یورک") not in table
    assert pairs.find(table, "آب", "هوایی") == pairs.find(table, "آب", "هوا")
    assert pairs.find(table, "آب", "نان") is None
