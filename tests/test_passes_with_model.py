"""Rules that must hold with the structural model and without it. All sentences were written by hand for this project;
development set. The model is that of $PVE_STRUCTURE or src/pve/data/structure; without one its half is skipped.
The lexicon is the published one: the local dictionaries list «پهناوری» without saying that its -i is the article."""
import os
import sys
from pathlib import Path

import pytest

from pve.compiler import DATA, Compiler
from pve.ir import Ezafe

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/passes"))
from public import public_shards

# sentence, word, its phones. "1:ده" is the second «ده»
READINGS = [
    ("رضا کشتی کار است.", "کشتی", "koSti"),
    ("برادرم کشتی کار است.", "کشتی", "koSti"),
    ("کشتی کارها به اردو رفتند.", "کشتی", "koSti"),
    ("کشتی گیر ایرانی مدال گرفت.", "کشتی", "koSti"),
    ("آن‌ها با هم کشتی گرفتند.", "کشتی", "koSti"),
    ("عمویم کشتی ساز است.", "کشتی", "keSti"),
    ("موتور کشتی کار می‌کند.", "کشتی", "keSti"),
    ("موتور کشتی کار نمی‌کرد.", "کشتی", "keSti"),
    ("او با کشتی سفر کرد.", "کشتی", "keSti"),
    ("چرا پشه را کشتی؟", "کشتی", "koSti"),
    ("تو او را کشتی.", "کشتی", "koSti"),
    ("چرا پشه را کشتی و پنجره را نبستی؟", "کشتی", "koSti"),
    ("مار را کشتی و به خانه برگشتی.", "کشتی", "koSti"),
    ("موش را کشتی که چه بشود؟", "کشتی", "koSti"),
    ("گرگ را کشتی، ولی گله رفته بود.", "کشتی", "koSti"),
    ("او را کشتی نجات داد.", "کشتی", "keSti"),
    ("بار را کشتی به بندر رساند.", "کشتی", "keSti"),
    ("مسافران را کشتی و هواپیما به جزیره بردند.", "کشتی", "keSti"),
    ("بار سنگین را کشتی می‌برد.", "کشتی", "keSti"),
    ("ده نفر در ده زندگی می‌کنند.", "1:ده", "deh"),
    ("پدربزرگم در ده زندگی می‌کند.", "ده", "deh"),
    ("آن‌ها در ده کار می‌کنند.", "ده", "deh"),
    ("این ده خیلی سرسبز است.", "ده", "deh"),
    ("در ده باران می‌بارد.", "ده", "deh"),
    ("در ده دقیقه رسیدیم.", "ده", "dah"),
    ("این ده کتاب را خواندم.", "ده", "dah"),
    ("پنج ضرب در ده می‌شود پنجاه.", "ده", "dah"),
    ("در ده سالگی مدرسه رفت.", "ده", "dah"),
    ("یک در ده برنده می‌شود.", "ده", "dah"),
    ("نمره‌اش از ده کمتر شد.", "ده", "dah"),
    ("در ده کشور کار کرده است.", "ده", "dah"),
    ("عدد را در ده ضرب کن.", "ده", "dah"),
    ("ساعت ده راه افتادیم.", "ده", "dah"),
    ("پسرخاله‌ام کشتی گیر است.", "کشتی", "koSti"),
    ("مربی کشتی گیرها عصبانی شد.", "کشتی", "koSti"),
    ("پدربزرگش کشتی ران بود.", "کشتی", "keSti"),
    pytest.param("آشپز کشتی کار خودش را بلد است.", "کشتی", "keSti", marks=pytest.mark.xfail(strict=True, reason="the scorers prefer the sport before «کار»")),
    ("ناخدای کشتی کار را تعطیل کرد.", "کشتی", "keSti"),
    ("خانم همسایه گل فروش است.", "گل", "gol"),
    ("چرا سوسک را کشتی؟", "کشتی", "koSti"),
    ("تو آن عقرب را کشتی و ما راحت شدیم.", "کشتی", "koSti"),
    ("مگس را کشتی و دستت را نشستی.", "کشتی", "koSti"),
    ("خرگوش را کشتی!", "کشتی", "koSti"),
    ("نفت را کشتی از خلیج آورد.", "کشتی", "keSti"),
    ("ماهیگیران را کشتی و قایق نجات دادند.", "کشتی", "keSti"),
    ("مردم در ده جشن گرفتند.", "ده", "deh"),
    ("سه خانواده در ده کار می‌کنند.", "ده", "deh"),
    pytest.param("آن ده برق ندارد.", "ده", "deh", marks=pytest.mark.xfail(strict=True, reason="«ten» or «village»: only the singular verb tells")),
    ("او در ده بزرگ شد.", "ده", "deh"),
    ("در ده روز کار تمام شد.", "ده", "dah"),
    ("دو در ده احتمال دارد.", "ده", "dah"),
    ("در ده مسابقه شرکت کرد.", "ده", "dah"),
    ("جمعیت را بر ده تقسیم کن.", "ده", "dah"),
    ("این ده نفر دوست هستند.", "ده", "dah"),
    ("شوهرخواهرم کشتی کار است.", "کشتی", "koSti"),
    ("تیم کشتی گیران ما قهرمان شد.", "کشتی", "koSti"),
    ("کارخانه کشتی سازی تعطیل شد.", "کشتی", "keSti"),
    ("کارگران در کشتی کار می‌کردند.", "کشتی", "keSti"),
    ("برای فردا گل کلم خریدم.", "گل", "gol"),
    ("چرا مورچه را کشتی و خندیدی؟", "کشتی", "koSti"),
    ("این پلنگ را کشتی یا فراری دادی؟", "کشتی", "koSti"),
    ("ملوانان را کشتی دیگری نجات داد.", "کشتی", "keSti"),
    ("مادرم در ده به دنیا آمد.", "ده", "deh"),
    ("عمه‌ام در ده زندگی می‌کرد.", "ده", "deh"),
    ("در ده خبری نبود.", "ده", "deh"),
    ("در ده شهر برف بارید.", "ده", "dah"),
    ("هشت در ده موافق بودند.", "ده", "dah"),
]

# sentence, word, is there an ezafe after it?
LINKS = [
    ("ایران کشور پهناوری است.", "کشور", True),
    ("این مرد نویسنده باهوشی است.", "نویسنده", True),
    ("دماوند کوه مرتفعی است.", "کوه", True),
    ("خواهرم معلم دقیقی بود.", "معلم", True),
    ("در آن سال اتفاق عجیبی افتاد.", "اتفاق", True),
    ("او صدای لرزانی داشت.", "صدای", True),
    ("کار مهمی دارم.", "کار", True),
    pytest.param("علت بیماری است.", "علت", False, marks=pytest.mark.xfail(strict=True, reason="one noun is the other, but the scorer hears «the cause of illness»")),
    pytest.param("مشکل تنهایی است.", "مشکل", False, marks=pytest.mark.xfail(strict=True, reason="one noun is the other")),
    ("ایران پهناور است.", "ایران", False),
    ("این مرد جوانی باهوش است.", "مرد", False),
    ("هوا سرد است.", "هوا", False),
    ("پاییز فصل دلگیری است.", "فصل", True),
    ("حافظ شاعر بزرگی است.", "شاعر", True),
    ("دیروز فیلم غم‌انگیزی دیدیم.", "فیلم", True),
    ("آن‌ها خانه کوچکی خریدند.", "خانه", True),
    ("این پرنده بال رنگارنگی دارد.", "بال", True),
    ("این غذا طعم تندی دارد.", "طعم", True),
    pytest.param("درد نادانی است.", "درد", False, marks=pytest.mark.xfail(strict=True, reason="one noun is the other, or «نادانی» an adjective: nothing in the sentence tells")),
    ("علی دیوانه است.", "علی", False),
    pytest.param("مشکل گرانی است.", "مشکل", False, marks=pytest.mark.xfail(strict=True, reason="one noun is the other, or «گرانی» an adjective: nothing in the sentence tells")),
    ("اصفهان شهر زیبنده‌ای است.", "شهر", True),
    ("برادرش راننده محتاطی بود.", "راننده", True),
    ("فردوسی شاعر پرآوازه‌ای است.", "شاعر", True),
    ("سگ حیوان وفاداری است.", "حیوان", True),
    ("این کار نیاز به فکر عمیقی دارد.", "فکر", True),
    ("این اتاق پنجره کوچکی دارد.", "پنجره", True),
    ("سارا خسته است.", "سارا", False),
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


def word(c, text, name):
    k, _, form = name.rpartition(":")
    return [w for w in c.compile(text).words if w.norm == form][int(k or 0)]


@pytest.mark.parametrize(("text", "name", "phones"), READINGS)
def test_reading(c, text, name, phones):
    """`name` may also be the first part of a word that the lexer has joined: «کشتی گیر» is koStigir."""
    joined = next((w for w in c.compile(text).words if w.norm.startswith(name + "\u200c") and " " in w.text), None)
    if joined is not None:
        assert joined.reading.phones.startswith(phones)
    else:
        assert word(c, text, name).reading.phones == phones


@pytest.mark.parametrize(("text", "name", "linked"), LINKS)
def test_ezafe(c, text, name, linked):
    assert (word(c, text, name).ezafe is not Ezafe.NONE) == linked


def test_the_sounds_of_a_compound(c):
    """data/compounds.tsv says which sound a homograph has inside a compound; the rule is silent where the parts are apart."""
    assert c.grammar.compound_sounds["کشتی", "گیر"][0] == "koSti"
    assert c.grammar.compound_sounds["کشتی", "بان"][0] == "keSti"
    rules = lambda text: c.explain(c.compile(text), "کشتی")
    assert "r.compound" in rules("رضا کشتی کار است.")
    assert "r.compound" not in rules("موتور کشتی کار می‌کند.")
