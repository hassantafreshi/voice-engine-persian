"""The small words of speech («تو» you / in, «رو», «بهت», «روش», «کی» …) and rare verbs under a frequent spelling, each with
sentences where the same spelling is the other word. Written by hand for this project; development set. With the structural
model and without it."""
import os
import random
import sys
from pathlib import Path

import pytest

from pve.compiler import DATA, Compiler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/passes"))
from public import public_shards

SAID = [
    # «تو»: in
    ("بچه‌ها تو حیاط بازی می‌کنن.", "tu hayAt"),
    ("پاشو برو تو اتاقت.", "tu ?otAq"),
    ("تو این شرایط ماشین می‌خوای چیکار؟", "tu ?in"),
    ("گربه از اون تو پرید بیرون.", "?un tu"),
    ("سابقه‌ی کار تو این رشته لازمه.", "tu ?in"),
    # «تو»: you
    ("تو کتابت رو جا گذاشتی.", "to ketAb"),
    ("تو هر روز دیر می‌رسی.", "to har"),
    ("تو این کتاب رو خوندی؟", "to ?in"),
    ("خواهر تو این لباس رو دوخت.", "xAhare to"),
    ("می‌خوام با تو برم سینما.", "bA to"),
    # with a pronoun, or a noun of its own
    ("فردا بهت زنگ می‌زنم.", "behet"),
    ("اومدم تا بهت بگم چی شده.", "behet"),
    ("همه از شنیدن خبر بهت‌زده شدند.", "boht"),
    ("لیوان رو بذار روش.", "ruS"),
    ("این بهترین روش آموزش است.", "raveS"),
    ("بیا اینجا کارت دارم.", "kAret dAram"),
    ("تو کارت بانکی داری؟", "kArte bAnki"),
    ("ولش کن بابا.", "veleS kon"),
    ("یکم آب بخور.", "yekam"),
    # «رو»: the object, or on
    ("یه گربه رو دیوار نشسته بود.", "ru divAr"),
    ("خودش رو پس کشید.", "ro pas"),
    ("بالاخره کلیدم رو پیدا کردم.", "ro peydA"),
    ("ظرف‌ها رو بشور.", "ro beSur"),
    ("این سنت رو به زوال است.", "ru be"),
    ("قیمت‌ها رو به کاهش است.", "ru be"),
    ("رو میز چی بود؟", "ru miz"),
    ("این آهنگ رو خیلی دوست دارم.", "ro xeyli"),
    ("کلید رو به همسایه دادم.", "ro be"),
    ("مهمون‌ها رسیدن، در رو باز کن.", "ro bAz"),
    ("تا سر کوه یک ساعت راه بود.", "sare kuh"),
    ("پیراهنش را پشت و رو پوشید.", "ru puSid"),
    ("از این رو تصمیم گرفتیم بمانیم.", "ru tasmim"),
    ("از همین رو از شما کمک خواستیم.", "ru ?az"),
    ("با او رو در رو حرف زدم.", "ru dar ru"),
    ("این مشکل (قدیمی) رو حل کنید.", "ro hal"),
    ("روش نوشته بود فوری.", "ruS neveSte"),
    ("روش آب ریخت.", "ruS ?Ab"),
    ("روش نوشتن مقاله را یاد گرفت.", "raveSe neveStan"),
    ("این روش نوشته شده در کتاب است.", "raveS"),
    ("عمری را به دنبال کشف کنه ماجرا گذراند.", "konh"),
    ("اگه بخواد دنبال کشف کنه موفق می‌شه.", "kaSf kone"),
    ("کلاهش رو زمین گذاشت.", "ru zamin"),
    ("دستش رو شونه‌ی من بود.", "ru Sune"),
    ("کتاب رو به مدرسه برد.", "ro be madrese"),
    ("اتاق رو به دریا بود.", "ru be daryA"),
    ("شهرها رو به وجود بیارن.", "ro be vojud"),
    ("جوان‌ها به معلمی رو می‌آورند.", "ru mi"),
    ("به مادرم کتاب رو آوردم.", "ro ?Avord"),
    ("اخبار ایران رو چک می‌کردم.", "ro Cek"),
    ("تو اشاره کردی که دیر می‌رسی.", "to ?eSAre"),
    ("اگه رو میزم کتاب باشه جا نمی‌شه.", "ru mizam"),
    ("ما و رو پرونده‌های قدیمی کار کردیم.", "ru parvande"),
    ("یه روند رو به رشدی دیده می‌شه.", "ru be roSdi"),
    ("بچه‌ها رو بردم مدرسه.", "ro bordam"),
    ("موتورت رو سر راه نذار.", "ro sar"),
    ("سهم ما تو تمام این سالها کم بوده.", "tu tamAm"),
    ("کار تو همه رو خوشحال کرد.", "to hame"),
    ("حرف تو همه‌ی ما رو ناراحت کرد.", "to hame"),
    ("آزمایش دی ان ای گرفتن.", "di ?en ?ey"),
    ("ای کاش بیای.", "?ey kAS"),
    ("قراره بیان ببینن خونه رو.", "biyAn bebinan"),
    ("بیان مسئله سخت است.", "bayAne mas"),
    ("وقتی مشتری‌ها روش کلیک بکنن صفحه باز می‌شه.", "ruS kelik"),
    ("کیف پولش رو گم کرد.", "kife pul"),
    ("خیلی کیف کردم.", "keyf"),
    ("همیشه شارژر تو کیفت داری.", "tu kif"),
    ("تو اتاقت رو تمیز کن.", "to ?otAq"),
    ("یکی از این رو بردار.", "ro bardAr"),
    ("این لامپ رو دیده بودی؟", "ro dide"), ("همه پولت رو خرج کار کردی؟", "ro xarj"), ("تو دلت میاد دعواش کنی؟", "to delet"),
    ("داره سالاد درست می‌کنه.", "dorost"), ("با هم کارت بازی می‌کردیم.", "kArt"), ("بچه‌ها کارت بازی می‌کنن.", "kArt bAzi"), ("بهترین حالت همینه که گفتی.", "hAlat"),
    ("سلام مامان، حالت چطوره؟", "hAlet"), ("حالت خوبه؟", "hAlet xube"), ("تو کشوت دفتر داری؟", "tu keSo"), ("تو قلبت چی می‌گذره؟", "tu qalbet"), ("مامانت اومد.", "mAmAnet"), ("کارت زیاده؟", "kAret ziyAde"), ("این کارت خوبه.", "kArt xube"), ("گوشت زنگ می‌زنه؟", "guSet"), ("گوشت گرون شده.", "guSt"), ("کارت شناسایی همراهته؟", "kArt"),
    ("حوله رو بندِ حیاط مونده.", "ru band"),
    ("سوییچ رو داشبورده.", "ru dASb"),
    ("داریم رو یه نرم‌افزار کار می‌کنیم.", "ru ye"),
    ("کل شب رو بیدار بودم.", "ro bidAr"),
    ("غذا رو مادرم پخته.", "ro mAdaram"),
    ("فایل رفته تو سطل زباله.", "tu satl"),
    ("مردم مات و مبهوت در بهت بودند.", "boht"),
    ("نامه رو خوند.", "ro xund"),
    ("پرنده رو درخت دیدم.", "ro deraxt"),
    ("کلید رو دیوار پیدا کرد.", "ro divAr"),
    ("بشقاب رو میز رو بردار.", "ru miz ro"),
    ("برف رو پشت‌بوم آب شد.", "ru poSt"),
    ("بچه‌ها رو چمن دراز کشیدن.", "ru Caman"),
    ("پنجره رو به حیاطه.", "ru be"),
    ("قاب عکس رو دیواره.", "ru divAr"),
    ("تو جیبت چی داری؟", "tu jib"),
    ("تو سرم یه فکریه.", "tu saram"),
    ("تو سرت درد می‌کنه؟", "to sar"),
    ("تو دلت برام تنگ شده؟", "to del"),
    ("تو راهم.", "tu rAh"),
    ("تو ترافیکیم.", "tu terAfik"),
    ("تو برادرمی.", "to barAdar"),
    ("تو راننده‌ای؟", "to rAnande"),
    ("تو حیاط منتظرتم.", "tu hayAt"),
    ("تو کلاس ده نفریم.", "tu kelAs"),
    ("تو دوچرخه داری؟", "to doCarxe"),
    ("تو خونه خریدی؟", "to xune"),
    ("تو انباری چی داری؟", "tu ?ambAri"),
    ("تو لباست رو عوض کن.", "to lebAs"),
    ("تو کارت عالیه.", "to kAr"),
    ("دست بردار نیست.", "bardAr"),
    ("دستم رو از پنجره بیرون آوردم.", "ro ?az"),
    ("برادرم کمکشون کرد خونه پیدا کنن.", "kard"),
    # دور، بعد
    ("این روزنامه‌ها رو دور نریز.", "dur na"),
    ("با ماشین شهر رو دور زدیم.", "dowr zadim"),
    ("این طرح در بعد اقتصادی موفق بود.", "bo?de"),
    ("در بعد از ظهر جمعه خوابیدم.", "ba?d ?az"),
    ("روز بعد برگشتیم.", "ruze ba?d"),
    # کی
    ("کی این سریال تموم می‌شه؟", "key ?in"),
    ("کی این گلدون رو شکست؟", "ki ?in"),
    # سر، سری، گل
    ("خاک تو سرت.", "tu sar"),
    ("عصر یه سری به خاله زدیم.", "sari"),
    ("یه سری کتاب خریدم.", "seri"),
    ("این سری به کسی چیزی نگو.", "seri"),
    ("همسایه دیروز به ما سری زد.", "sari"),
    ("کشتی در نزدیکی ساحل به گل نشست.", "gel"),
    ("یک شاخه گل برایش خریدم.", "gol"),
    # a rare verb by its object
    ("کارگرها چاه می‌کنند.", "mikanand"),
    ("کشاورز زمین را آماده می‌کند.", "mikonad"),
    ("نقاش دیوار را رنگ می‌کند.", "mikonad"),
    ("طناب را از وسط ببرید.", "beborid"),
    ("گوشت را به آشپزخانه ببرید.", "bebarid"),
    # a verb or another word
    ("آن پسر کرد لباس محلی پوشیده بود.", "kord"),
    ("علی بازی کرد و خندید.", "bAzi kard"),
    ("پدرش او را به مدرسه نبرد.", "nabord"),
    # the past
    ("تا پیش از ساختن پل، قایق مسافران را به آن سو می‌رساند.", "miresAnd"),
    ("معلم چنان شیرین قصه می‌گفت که همه را می‌خنداند.", "mixandAnd"),
    ("بچه که بودیم، عمو ما را به باغ می‌برد.", "mibord"),
    ("بخاری خیلی گاز می‌سوزاند، برای همین عوضش کردیم.", "misuzAnd"),
    ("این بخاری خیلی گاز می‌سوزاند.", "misuzAnad"),
    ("خواهرم هر روز ناهار را سر کار می‌خورد.", "mixorad"),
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


def test_labels_of_the_corpus_are_repaired():
    from repair import Repair

    r = Repair()

    def label(text, word, said):
        v, i = next((v, i) for v in r.views(text) for i, t in enumerate(v.tokens) if t.form == word)
        sounds = [s.key for s in v.tokens[i].sounds]
        k = r.label(v, i, sounds.index(said))
        return sounds[k] if k >= 0 else None

    assert label("فردا بهت زنگ می‌زنم.", "بهت", "boht") == "behet"
    assert label("دیروز نان را به خانه می‌برد.", "می‌برد", "mibarad") in ("mibarad", "mibord")
    assert label("دیروز برایم قصه می‌خواند.", "می‌خواند", "mixAnad") is None           # the words around do not tell the tense
    assert label("تو کتابت را خواندی.", "تو", "to") == "to"


def test_spoken_spelling():
    from repair import restyled

    text = "کتاب توی کیف است."
    assert restyled(text, ["ketAb", "tuye", "kif", "?ast"], ["کتاب", "توی", "کیف", "است"], random.Random(1)) == ("کتاب تو کیف است.", {1: "tu"})
    assert restyled(text, ["ketAb"], ["کتاب", "توی"], random.Random(1)) is None


NAMES = [                                   # a Persian first name before the family name takes the ezafe, after a consonant
    ("حسن روحانی رئیس‌جمهور بود.", "hasane rowhAni"), ("محمود دولت‌آبادی نویسنده است.", "mahmude dowlat"),
    ("محمد حسن گنجی آمد.", "mohammad hasane ganji"), ("شهرام ناظری خواند.", "SahrAme nAzeri"), ("آقای حسن روحانی گفت.", "hasane rowhAni"),
    ("سعید راضی بود.", "sa?id rAzi"), ("محمود عصبانی شد.", "mahmud ?asabAni"), ("مریم فارسی حرف می‌زنه.", "maryam fArsi"),
    ("احمد تهران رفت.", "?ahmad tehrAn"), ("حسن آقا آمد.", "hasan ?AqA"), ("حسن و حسین رفتند.", "hasan va"), ("مریم زهرا را دید.", "maryam zahrA"),
    ("علی دایی گل زد.", "?ali dAyi"), ("محمدرضا شجریان خواند.", "mohammadrezA Saj"),
    ("جان کندی کشته شد.", "jAn kenedi"), ("دیوید کامرون رفت.", "deyvid kAmeron"),
]


@pytest.mark.parametrize("text, part", NAMES)
def test_first_and_family_name(c, text, part):
    assert part in c.phones(c.compile(text))
