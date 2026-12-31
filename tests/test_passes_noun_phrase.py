"""Where a noun phrase ends before a pronoun or «این/آن». All sentences were written by hand for this project; development set."""
from itertools import pairwise

import pytest

from pve.compiler import Compiler
from pve.ir import Ezafe

SECOND = frozenset(["این", "آن", "من", "تو", "او", "ما", "شما", "آن‌ها"])

# the pronoun is the possessor, or the ordinal belongs to the noun after «این/آن»: صدای بلندِ او، فصل دومِ این کتاب
LINKED = [
    "صدای بلند او را شنیدم.",
    "کتاب جدید شما را دیروز خواندیم.",
    "خانه بزرگ ما فروخته شد.",
    "دوست قدیمی من از سفر برگشت.",
    "ماشین قرمز شما جلوی در پارک است.",
    "لباس نو او خیلی گران بود.",
    "پیشنهاد جالب شما را پذیرفتیم.",
    "از حرف‌های تند او ناراحت شدم.",
    "در اتاق کوچک من جا برای مهمان نیست.",
    "چشم‌های خسته او را فراموش نمی‌کنم.",
    "برادر کوچک تو هم آمده بود.",
    "نامه کوتاه آن‌ها را چند بار خواندم.",
    "به سوال ساده من جواب ندادند.",
    "همسایه مهربان ما برایمان آش آورد.",
    "دفترهای قدیمی او را در انباری پیدا کردم.",
    "فصل دوم این کتاب را نخوانده‌ام.",
    "روز پنجم این ماه جشن داریم.",
    "جلد سوم آن مجموعه گم شده است.",
    "در خرداد این سال باران زیادی بارید.",
    "طبقه چهارم این ساختمان خالی است.",
    "جمعه این هفته مهمان داریم.",
    "سال دوم آن دوره سخت‌تر بود.",
    "یکی از دوستان قدیمی او را در قطار دیدم.",
    pytest.param("کتابی درباره زندگی سخت او را خواندم.", marks=pytest.mark.xfail(strict=True, reason="the noun before the preposition could also be a noun of its own")),
    "بخشی از نامه طولانی شما را خواندیم.",
    "کیف سنگین او را تا خانه بردم.",
    "خبر خوب شما را شنیدیم.",
    "شعر زیبای تو را بارها خوانده‌ام.",
    "خواهر بزرگ شما کجا درس می‌خواند؟",
    "معلم مهربان ما بازنشسته شد.",
    "زحمت زیاد شما را فراموش نمی‌کنیم.",
    "از رفتار عجیب او تعجب کردم.",
    "گربه سفید من زیر تخت خوابیده است.",
    "همکار جدید شما تلفن کرد.",
    "برخی از طرح‌های قدیمی او را پیش خودم دارم.",
    "در باغ بزرگ آن‌ها درخت گردو کاشتم.",
    "عینک تازه او را روی میز گذاشتم.",
    "سه‌شنبه آن هفته باران آمد.",
    pytest.param("صفحه سوم این روزنامه را بخوان.", marks=pytest.mark.xfail(strict=True, reason="the imperative carries no person in the lexicon")),
    "قسمت پنجم آن سریال پخش شد.",
    "بار سنگین او را برداشتم.",
    "کتاب قدیمی من رو بیار.",
]

# the phrase of time or place is complete: هفته گذشته | او را دیدم، در قرن نهم | این شهر بزرگ شد
COMPLETE = [
    "در بازار شلوغ او را گم کردم.",
    "در کوچه تاریک من را ترساندند.",
    "هفته گذشته او را در مهمانی دیدم.",
    "سال آینده ما به خانه تازه می‌رویم.",
    "روز بعد شما را به همه معرفی کردم.",
    "با لباس گرم او را پوشاندم.",
    "امسال تابستان گرم ما به شمال رفتیم.",
    "در قرن نهم این شهر بزرگ شد.",
    "در قرن دوازدهم آن سرزمین چند پادشاه داشت.",
    "در سده پنجم این کتاب نوشته شد.",
    "در سال هزار و سیصد و ده این مدرسه ساخته شد.",
    "در سال هزار و سیصد و پنجاه آن پل خراب شد.",
    "در آبان این جاده بسته می‌شود.",
    "در شهریور آن دو نفر ازدواج کردند.",
    "روز جمعه این مغازه تعطیل است.",
    "شنبه آن قرارداد امضا شد.",
    "مادر در خیابان خلوت او را صدا زد.",
    pytest.param("دوست عزیز شما را به جشن دعوت می‌کنیم.", marks=pytest.mark.xfail(strict=True, reason="an address without its comma")),
    "صبح زود او را بیدار کردم.",
    "بار اول او را نشناختم.",
    pytest.param("دفعه قبل شما را ندیدم.", marks=pytest.mark.xfail(strict=True, reason="the scorer sees no ezafe between «دفعه» and «قبل»")),
    "جلسه گذشته این موضوع را گفتم.",
    "در مجلس شلوغ شما را ندیدم.",
    "شب گذشته من را به بیمارستان بردند.",
    "در هوای سرد او را تنها گذاشتند.",
    "ماه آینده شما را می‌بینم.",
    "با قطار سریع ما را به تهران بردند.",
    "در قرن هفتم آن شاعر به شیراز رفت.",
    "در بهمن این قانون تصویب شد.",
    "در سال هزار و سیصد و شصت این کارخانه تعطیل شد.",
    "دوشنبه این فروشگاه باز نیست.",
    "در اردیبهشت آن دره سبز می‌شود.",
    "در قرن سوم این راه بازرگانی مهم بود.",
    "بار اول این کتاب را خواندم.",
]


@pytest.fixture(scope="module")
def c():
    return Compiler.load()


def before_second(c, text):
    """The word before the pronoun or the demonstrative."""
    words = c.compile(text).words
    return next(a for a, b in pairwise(words) if b.norm in SECOND)


@pytest.mark.parametrize("text", LINKED)
def test_linked(c, text):
    assert before_second(c, text).ezafe is not Ezafe.NONE


@pytest.mark.parametrize("text", COMPLETE)
def test_complete(c, text):
    assert before_second(c, text).ezafe is Ezafe.NONE


def test_two_readings_stay_with_the_scorers(c):
    """«صدای بلند او را ترساند»: his loud voice scared (it), or the loud voice scared him. No rule may decide."""
    word = before_second(c, "صدای بلند او را ترساند.")
    assert word.norm == "بلند" and word.ezafe_logit["grammar"] == 0
