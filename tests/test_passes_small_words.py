"""«تو» in or you, «می» prefix or wine, and the ezafe of «بدونِ اینکه», «بیشترِ وقتم», «تک تکِ اعضا»,
«حداکثر سه». All
sentences were written by hand for this project; development set. With the structural model and without it."""
import os
import sys
from pathlib import Path

import pytest

from pve.compiler import DATA, Compiler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/passes"))
from public import public_shards

SAID = [
    # تو: in
    ("نان تو کابینت است.", "nAn tu kAbinet"),
    ("دفترچه تو کیف سارا بود.", "daftarCe tu kife sArA"),
    ("گربه‌ها تو باغچه می‌دویدند.", "gorbehA tu bAqCe"),
    ("عمویم تو کارگاه نجاری می‌کند.", "?amuyam tu kArgAh"),
    ("تو این روستا همه را می‌شناسیم.", "tu ?in rustA"),
    ("او را تو صف نانوایی دیدم.", "rA tu saf"),
    # تو: you
    ("آن تقصیر تو نیست.", "taqsire to nist"),
    ("تو باید زودتر می‌آمدی.", "to bAyad"),
    ("چتر تو را گم کردم.", "Catre to rA"),
    ("تو این شعر را خوانده‌ای؟", "to ?in"),
    ("رفتار تو کلاس را به هم ریخت.", "raftAre to kelAs"),
    ("چمدان تو سنگین است.", "to sangin"),
    ("ما را به حرف تو نیازی نیست.", "harfe to"),
    ("من و تو خانه ساختیم.", "man o to"),
    # می
    ("کاش می شد بمانیم.", "mi Sod"),
    ("می و ساغر آوردند.", "mey o"),
    # «that»
    ("بدون اینکه در بزند وارد شد.", "bedune ?inke"),
    ("مثل اینکه مهمان داریم.", "mesle ?inke"),
    ("به دلیل اینکه برف آمده بود ماندیم.", "dalile ?inke"),
    ("علت اینکه دیر کردم ترافیک بود.", "?ellate ?inke"),
    ("به جای آنکه بخندد گریه کرد.", "jAye ?Anke"),
    ("به صرف اینکه پیر است کنارش نگذارید.", "serfe ?inke"),
    ("خلاصه اینکه همه راضی بودند.", "xolAse ?inke"),
    ("جالب اینکه کسی نفهمید.", "jAleb ?inke"),
    ("حال آنکه کسی خبر نداشت.", "hAl ?Anke"),
    # a larger part
    ("بیشتر عمرم اینجا گذشت.", "biStare ?omram"),
    ("بیشتر وقتشون هدر رفت.", "biStare vaqteSun"),
    ("بیشتر همسایه‌هایم کوچ کردند.", "biStare hamsAyehAyam"),
    ("مدیر بیشتر وقت خواست.", "biStar vaqt xAst"),
    ("بیشتر کمکش کن.", "biStar komakaS"),
    ("بیشتر دلم می‌خواهد بمانم.", "biStar delam"),
    # every single one
    ("تک تک شاگردها جواب دادند.", "tak take SAgerdhA"),
    ("یکایک ما مسئولیم.", "yekAyeke mA"),
    ("مهمان‌ها تک تک رسیدند.", "tak tak residand"),
    # units, states
    ("آن کهکشان چند سال نوری دورتر است.", "sAle nuri"),
    ("حیاط ما بیست متر مربع است.", "metre morabba?"),
    ("سفیر ایالات متحده آمریکا آمد.", "mottahedeye ?AmrikA"),
    ("ایالات متحده کانادا را تهدید کرد.", "mottahede kAnAdA"),
    # at most
    ("حداکثر پنج نفر جا می‌شوند.", "hadde?aksar panj"),
    ("حداقل هفت ساله است.", "hadde?aqal haft"),
    ("حداکثر سرعت مجاز را بنویس.", "hadde?aksare sor?at"),
    # noun, adjective and noun are one object
    ("حیاط قدیمی مادربزرگ را دوست داشتیم.", "qadimie mAdarbozorg"),
    ("ماه گذشته خانه را فروختیم.", "gozaSte xAne rA"),
    ("در اتاق کوچک کتاب را ورق زدم.", "kuCek ketAb rA"),
    # a cheque
    ("مستأجر یک چک برگشتی داشت.", "Ceke bargaSti"),
    ("پیرمرد چک بی‌محل را پاره کرد.", "Ceke bimahal"),
    ("بازیگر به صورتش چک زد.", "Cak zad"),
    # an explained reading stands before a bare guess
    ("گرونترین فرش مال ماست.", "geruntarin"),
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
    assert phones in c.phones(c.compile(text)).replace(" ,", ",")
