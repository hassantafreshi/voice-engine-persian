"""Past or present of one spelling, verbs spelled like forms of others, and pauses in odd places. All sentences were
written by hand for this project; development set. With the structural model and without it."""
import os
import sys
from pathlib import Path

import pytest

from pve.compiler import DATA, Compiler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/passes"))
from public import public_shards

SAID = [
    # the past
    ("مادربزرگ شب‌ها قصه می‌خواند و ما می‌خندیدیم.", "mixAnd"),
    ("نجار داشت میز را به انبار می‌برد که افتاد.", "mibord"),
    ("آن سال‌ها عمویم در روستا می‌ماند.", "mimAnd"),
    ("هر وقت بیمار بودیم خاله برایمان سوپ می‌آورد.", "miyAvard"),
    ("قبلاً خیلی قند می‌خورد ولی الان پرهیز دارد.", "mixord"),
    ("او کلاهش را درآورد و نشست.", "darAvard"),
    ("خانه ما کوچک بود. عمویم تابستان‌ها پیش ما می‌ماند. با هم بازی می‌کردیم.", "mimAnd"),
    # the present
    ("مادربزرگ شب‌ها قصه می‌خواند و ما می‌خوابیم.", "mixAnad"),
    ("راننده دارد بار را به انبار می‌برد.", "mibarad"),
    ("این روزها عمویم در روستا می‌ماند.", "mimAnad"),
    ("سال آینده کارش را به پسرش می‌سپرد.", "miseporad"),
    ("گفت که خواهرش هر روز شیر می‌خورد.", "mixorad"),
    ("دخترک هر شب قبل از شام شعر می‌خواند.", "mixAnad"),
    ("در مسجد باید کفش را درآورد.", "darAvard"),
    ("دخترم کار می‌کند و دیروز حقوق گرفت.", "mikonad"),
    ("خانه ما کوچک است. عمویم تابستان‌ها پیش ما می‌ماند.", "mimAnad"),
    # verbs spelled like forms of others
    ("پارچه را با قیچی ببرید.", "beborid"),
    ("این جعبه را با ماشین ببرید.", "bebarid"),
    ("در این بیابان هیچ علفی نمی‌روید.", "nemiruyad"),
    ("چرا با ما به بازار نمی‌روید؟", "nemiravid"),
    ("از کنار درخت می‌روید تا به رود برسید.", "miravid"),
    ("بشقاب‌ها را بشوی.", "beSuy"),
    ("خواهرم فرش را می‌شوید.", "miSuyad"),
    ("باید زودتر خوب بشوی.", "beSavi"),
    ("کاش خطر را متوجه بشوی.", "beSavi"),
    # small words
    ("کی رسیدی؟", "key residi"),
    ("با کی رفتی؟", "bA ki"),
    ("کی زنگ زد؟", "ki zang"),
    ("کی هستی؟", "ki hasti"),
    ("سر خوشبختی این خانواده چیست؟", "serre xoSbaxti"),
    ("سر کوچه منتظرم.", "sare kuCe"),
    ("پروانه دور چراغ می‌چرخد.", "dowre CerAq"),
    ("خانه‌شان خیلی دور است.", "dur ?ast"),
    ("نوازنده‌ی کرد جایزه گرفت.", "navAzandeye kord"),
    ("آشپز غذا را گرم کرد.", "garm kard"),
]

# a pause does not fall between these two words
TOGETHER = [
    ("نگهبان هر شب قبل از شام دور ساختمان قدم می‌زند و سیگار می‌کشد.", "قبل"),
    ("لطفاً پیش از خروج از سالن همه چراغ‌های راهرو را خاموش کنید.", "خروج"),
    ("ارزش پول ما نسبت به ماه گذشته کمی بیشتر شده است.", "نسبت"),
    ("پزشک گفت باید بیشتر راه بروم و کمتر شیرینی بخورم.", "باید"),
    ("تیم والیبال دختران ما سه بر دو مقابل حریف قدیمی پیروز شد.", "سه"),
    ("بچه‌ها را ببرشان خانه و به آن‌ها غذا بده.", "ببرشان"),
    ("این گوشی با یک بار شارژ دو روز تمام کار می‌کند.", "بار"),
    ("شاگردان کلاس دوم برای بازدید از باغ وحش با اتوبوس به شهر رفتند.", "بازدید"),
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


@pytest.mark.parametrize(("text", "phones"), SAID)
def test_said(c, text, phones):
    assert phones in c.phones(c.compile(text)).replace(" ,", ",").replace("\n", " ")


@pytest.mark.parametrize(("text", "word"), TOGETHER)
def test_no_pause_after(c, text, word):
    from pve.ir import Break

    assert next(w for w in c.compile(text).words if w.norm == word).brk is Break.NONE


def test_a_pause_between_clauses(c):
    from pve.ir import Break

    u = c.compile("پزشک گفت باید بیشتر راه بروم و کمتر شیرینی بخورم.")
    assert next(w for w in u.words if w.norm == "بروم").brk is not Break.NONE
