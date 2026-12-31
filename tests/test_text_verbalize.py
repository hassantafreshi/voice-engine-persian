"""Amounts, dates, times, signs and abbreviations as a Persian reader says them."""
from __future__ import annotations

import pytest
from test_text_support import flags, phones, read

from pve.phonemes import is_valid
from pve.text import vocabulary


def test_every_word_the_rules_add_has_valid_phones() -> None:
    for table in (vocabulary.VOCABULARY, vocabulary.MONTHS, vocabulary.LETTER_NAMES):
        for word, reading in table.items():
            assert is_valid(reading), word


@pytest.mark.parametrize(("text", "said"), [
    ("قیمت ۲۵۰۰۰۰۰ تومان", "قیمت دو میلیون و پانصد هزار تومان"),
    ("۱۲٬۵۰۰٬۰۰۰ تومان", "دوازده میلیون و پانصد هزار تومان"),
    ("1,250,000 ریال", "یک میلیون و دویست و پنجاه هزار ریال"),
    ("مبلغ ۲۵۰،۰۰۰ تومان", "مبلغ دویست و پنجاه هزار تومان"),
    ("۲.۵۰۰ تومان", "دو هزار و پانصد تومان"),
    ("اجرت ۸۵۰.۰۰۰ تومنه", "اجرت هشتصد و پنجاه هزار تومنه"),
    ("۵۰۰/۰۰۰ تومان", "پانصد هزار تومان"),
    ("۲۵۰ هزار ت", "دویست و پنجاه هزار تومان"),
    ("$25", "بیست و پنج دلار"),
    ("$1.5M", "یک ممیز پنج میلیون دلار"),
    ("€۳۰ و 40€", "سی یورو و چهل یورو"),
    ("۱۰۰ USD", "صد دلار"),
    ("-۵۰۰ تومان", "منفی پانصد تومان"),
    ("۵۰۰K", "پانصد هزار"),
])
def test_money(text: str, said: str) -> None:
    assert read(text) == said


@pytest.mark.parametrize(("text", "said"), [
    ("۳.۵ گرم", "سه ممیز پنج گرم"),
    ("۳٫۲۵ متر", "سه ممیز بیست و پنج متر"),
    ("۰٫۰۵ گرم", "صفر ممیز صفر پنج گرم"),
    ("۲/۵ میلیون تومان", "دو ممیز پنج میلیون تومان"),
    ("۱۲.۷۵۰ گرم", "دوازده ممیز هفتصد و پنجاه گرم"),
    (".5 درصد", "صفر ممیز پنج درصد"),
    ("½ لیوان", "نیم لیوان"),
    ("۲½ لیوان", "دو و نیم لیوان"),
    ("۱/۲ لیوان شکر", "نیم لیوان شکر"), ("۳/۴ کیلو", "سه چهارم کیلو"), ("۲/۵ کیلو", "دو ممیز پنج کیلو"),
    ("¾ فنجان", "سه چهارم فنجان"),
    ("۲۵٪", "بیست و پنج درصد"),
    ("%۱۰ تخفیف", "ده درصد تخفیف"),
    ("۲.۵٪", "دو ممیز پنج درصد"),
    ("دمای -۵ درجه", "دمای منفی پنج درجه"),
    ("دمای ۵- درجه", "دمای منفی پنج درجه"),
    ("نمره‌ام ۱۸/۷۵ شد", "نمره‌ام هجده ممیز هفتاد و پنج شد"),
    ("فشار خون ۱۲/۸", "فشار خون دوازده روی هشت"),
])
def test_decimals_fractions_percents(text: str, said: str) -> None:
    assert read(text) == said


@pytest.mark.parametrize(("text", "said"), [
    ("۵ kg برنج", "پنج کیلوگرم برنج"),
    ("5kg", "پنج کیلوگرم"),
    ("۱۲۰ km/h", "صد و بیست کیلومتر بر ساعت"),
    ("۸۰ m²", "هشتاد متر مربع"),
    ("20°C", "بیست درجه سانتی‌گراد"),
    ("16GB رم", "شانزده گیگابایت رم"),
    ("۲۲۰V", "دویست و بیست ولت"),
    ("اینترنت 4G", "اینترنت چهار جی"),
    ("طلای 18K", "طلای هجده عیار"),
    ("۵×۳", "پنج در سه"),
    ("۱۰²", "ده به توان دو"),
    ("~۵۰ نفر", "حدود پنجاه نفر"),
    ("حدود ~۵۰ نفر", "حدود پنجاه نفر"),
])
def test_units_and_signs(text: str, said: str) -> None:
    assert read(text) == said


def test_units_are_linked_to_what_they_govern() -> None:
    assert phones("۸۰ m²") == "haStAd metr-e morabba?"
    assert phones("20°C") == "bist daraje-ye sAntigerAd"


@pytest.mark.parametrize(("text", "said", "sound"), [
    ("۵ام", "پنجم", "panjom"), ("۵م", "پنجم", "panjom"), ("۱۲امین", "دوازدهمین", "davAzdahomin"),
    ("۳۰ام", "سی‌ام", "si?om"), ("۲۳م", "بیست و سوم", "bist o sevvom"), ("۲م", "دوم", "dovvom"),
    ("پنجم", "پنجم", "panjom"), ("سی ام", "سی‌ام", "si?om"), ("3rd", "سوم", "sevvom"),
])
def test_ordinals(text: str, said: str, sound: str) -> None:
    assert read(text) == said
    assert phones(text) == sound


@pytest.mark.parametrize(("text", "sound"), [
    ("۱۴۰۳/۰۵/۱۲", "davAzdah-e mordAd-e hezAr o CahArsad o se"),
    ("۱۴۰۳-۵-۱۲", "davAzdah-e mordAd-e hezAr o CahArsad o se"),
    ("12/05/1403", "davAzdah-e mordAd-e hezAr o CahArsad o se"),
    ("2024-05-01", "?avval-e me-ye do hezAr o bist o CahAr"),
    ("۱۲ مرداد ۱۴۰۳", "davAzdah-e mordAd-e hezAr o CahArsad o se"),
    ("۱۲ مرداد", "davAzdah-e mordAd"),
    ("۲۲ بهمن ۵۷", "bist o do-ye bahman-e panjAh o haft"),
    ("۵ می ۲۰۲۴", "panj-e mey-e do hezAr o bist o CahAr"),
    ("مهر ۱۴۰۳", "mehr-e hezAr o CahArsad o se"),
    ("بیستم مهر", "bistom mehr"),
])
def test_dates(text: str, sound: str) -> None:
    assert phones(text) == sound


@pytest.mark.parametrize(("text", "said"), [
    ("تاریخ ۱۰/۰۱ ثبت شد", "تاریخ اول دی ثبت شد"),
    ("سال ۱۴۰۳", "سال هزار و چهارصد و سه"),
    ("سال ۲۰۲۴ م.", "سال دو هزار و بیست و چهار میلادی"),
    ("سال ۱۳۵۷ ه.ش", "سال هزار و سیصد و پنجاه و هفت هجری شمسی"),
    ("۱۲ مهر ۳۰ نفر آمدند", "دوازده مهر سی نفر آمدند"),
    ("۵ نفر می‌آیند", "پنج نفر می‌آیند"),
])
def test_dates_in_words(text: str, said: str) -> None:
    assert read(text) == said


@pytest.mark.parametrize(("text", "said"), [
    ("ساعت ۱۴:۳۰", "ساعت چهارده و سی دقیقه"),
    ("ساعت ۰۸:۳۰", "ساعت هشت و نیم"),
    ("ساعت 08:05", "ساعت هشت و پنج دقیقه"),
    ("ساعت ۱۰:۰۰", "ساعت ده"),
    ("ساعت ۰۸:۳۰ تا ۰۹:۰۰", "ساعت هشت و نیم تا نه"),
    ("۸:۰۰-۱۲:۳۰", "هشت تا دوازده و نیم"),
    ("۱۰:۱۵ صبح", "ده و پانزده دقیقه صبح"),
    ("ساعت ۵ عصر", "ساعت پنج عصر"),
])
def test_times(text: str, said: str) -> None:
    assert read(text) == said


@pytest.mark.parametrize(("text", "said"), [
    ("۵-۱۰ گرم", "پنج تا ده گرم"),
    ("از ۱۰ - ۱۲ گرم", "از ده تا دوازده گرم"),
    ("صفحات ۱۲-۱۵", "صفحات دوازده تا پانزده"),
    ("۱۳۹۸–۱۴۰۲", "هزار و سیصد و نود و هشت تا هزار و چهارصد و دو"),
    ("۲.۵-۳.۵ درصد", "دو ممیز پنج تا سه ممیز پنج درصد"),
    ("استقلال ۳-۱ پرسپولیس", "استقلال سه بر یک پرسپولیس"),
    ("بازی ۲-۲ مساوی شد", "بازی دو بر دو مساوی شد"),
    ("نسخه 1.2.3", "نسخه یک نقطه دو نقطه سه"),
    ("پایتون 3.10", "پایتون سه نقطه ده"),
    ("v2.5", "نسخه دو نقطه پنج"),
    ("192.168.1.1", "صد و نود و دو نقطه صد و شصت و هشت نقطه یک نقطه یک"),
    ("۱. طلا\n۲. نقره", "یک، طلا دو، نقره"),
])
def test_ranges_scores_versions_lists(text: str, said: str) -> None:
    assert read(text) == said


@pytest.mark.parametrize(("text", "said"), [
    ("امام علی (ع) فرمود", "امام علی علیه‌السلام فرمود"),
    ("سلام & درود", "سلام و درود"),
    ("ص ۱۲", "صفحه دوازده"),
    ("#خبر", "هشتگ خبر"),
    ("گزینه ب", "گزینه ب"),
    ("خخخخخ", "خخخ"),
])
def test_abbreviations(text: str, said: str) -> None:
    assert read(text) == said


def test_a_single_letter_is_its_name() -> None:
    assert phones("گزینه ب") == "be"
    assert phones("بند ج") == "jim"


@pytest.mark.parametrize("text", ["12/05/98", "تاریخ ۰۱/۰۲/۰۳", "نسبت ۳/۴", "عدد 3.500", "۱۲-۵"])
def test_an_open_choice_is_flagged(text: str) -> None:
    assert "W-AMBIG" in flags(text)


@pytest.mark.parametrize("text", ["۱۴۰۳/۰۵/۱۲", "۲/۵ میلیون تومان", "۲۵٪", "ساعت ۱۰:۳۰", "۵ نفر", "۵-۱۰ گرم"])
def test_a_clear_one_is_not(text: str) -> None:
    assert "W-AMBIG" not in flags(text)


def test_the_spoken_register_is_a_switch() -> None:
    assert phones("۵۰۰ تومان", colloquial=False) == "pAnsad"
    assert read("۵۰۰ هزار تومان", colloquial=True) == "پونصد هزار تومن"
    assert read("$5", colloquial=False) == "پنج دلار"
    assert phones("۵۰۰ هزار تومان", colloquial=True) == "punsad hezAr toman"


@pytest.mark.parametrize(("text", "said"), [
    ("قیمت: ۳/۲۰۰/۰۰۰ تومان", "قیمت، سه میلیون و دویست هزار تومان"),
    ("۲۰۰هزارتومن", "دویست هزار تومن"),
    ("زلزله ۶.۲ ریشتری", "زلزله شش ممیز دو ریشتری"),
    ("سود ۱/۵ برابر شد", "سود یک ممیز پنج برابر شد"),
    ("کلاس ۱۰A", "کلاس ده A"),
    ("فیوز ۱۰A", "فیوز ده آمپر"),
    ("گیت ۱۴B", "گیت چهارده B"),
    ("بلیط ۸:۳۰ صبح", "بلیط هشت و نیم صبح"),
    ("ساعت ۸ونیم", "ساعت هشت و نیم"),
    ("دوشنبه ۵/۱۲", "دوشنبه دوازده مرداد"),
    ("مانده ۵۰۰ ریال 05/12-14:22", "مانده پانصد ریال دوازده مرداد، چهارده و بیست و دو دقیقه"),
    ("(۱۲۸۱-۱۳۳۰)", "هزار و دویست و هشتاد و یک تا هزار و سیصد و سی"),
    ("خ. انقلاب، پ. ۱۲", "خیابان انقلاب، پلاک دوازده"),
    ("۲ ق.غ روغن", "دو قاشق غذاخوری روغن"),
    ("به ۱۰۰۰۸۰۸۰ پیامک کنید", "به ده، صفر صفر، هشتاد، هشتاد پیامک کنید"),
    ("با ۱۲ نفر تماس گرفتم", "با دوازده نفر تماس گرفتم"),
    ("اینجا 24/7 باز است", "اینجا بیست و چهار، هفت باز است"),
    ("مساحت: ۱۲۰متر، ۲خوابه، طبقه۳", "مساحت، صد و بیست متر، دو خوابه، طبقه سه"),
    ("دمای بین -۲ تا +۵ درجه", "دمای بین منفی دو تا مثبت پنج درجه"),
    ("قرن ۱۹ام", "قرن نوزدهم"),
    ("هتل ۵ ستاره", "هتل پنج ستاره"),
])
def test_found_in_real_messages(text: str, said: str) -> None:
    """Each of these was read wrongly, or could have been, when unseen texts were tried."""
    assert read(text) == said


@pytest.mark.parametrize(("text", "said"), [
    ("خ ولیعصر، پ ۱۲", "خیابان ولیعصر، پلاک دوازده"),
    ("تهران خ انقلاب خ وصال ک لاله پ ۱۲ ط ۳ واحد ۴",
     "تهران خیابان انقلاب خیابان وصال کوچه لاله پلاک دوازده طبقه سه واحد چهار"),
    ("آدرس: میدان ونک، خ ملاصدرا، ک ۵، پ ۲۳، و ۴", "آدرس، میدان ونک، خیابان ملاصدرا، کوچه پنج، پلاک بیست و سه، واحد چهار"),
    ("خ ولی‌عصر نرسیده به م ونک", "خیابان ولی‌عصر نرسیده به میدان ونک"),
    ("تهران، م. ونک، خ. ولیعصر، پ۵", "تهران، میدان ونک، خیابان ولیعصر، پلاک پنج"),
    ("بین خ جمهوری و خ حافظ", "بین خیابان جمهوری و خیابان حافظ"),
    ("خیابان آزادی، ک شهید احمدی، ط سوم", "خیابان آزادی، کوچه شهید احمدی، طبقه سوم"),
    ("ص.پ. ۱۲۳", "صندوق پستی صد و بیست و سه"),
    ("ک.پ: ۱۲۳۴۵۶۷۸۹۰", read("کد پستی: ۱۲۳۴۵۶۷۸۹۰")),
    ("صص ۱۲-۱۵", "صفحات دوازده تا پانزده"),
    ("سال ۱۳۸۵ ه.خ", "سال هزار و سیصد و هشتاد و پنج هجری خورشیدی"),
])
def test_short_forms_of_addresses(text: str, said: str) -> None:
    assert read(text) == said


@pytest.mark.parametrize("text", [
    "پ ۱۲", "ط ۳", "گزینه پ ۳ نمره دارد", "بند پ ۲ خیابان", "کلاس ک ۳", "ویتامین ک ۲",  # letters by their names
    "خ احمدی استاد ماست", "خ. احمدی آمد", "دکتر م. امید آمد", "آقای خ احمدی از خیابان رد شد",  # initials
    "سلام، م احمدی هستم از میدان ونک", "میدان ونک ک رسیدی زنگ بزن", "خیابان آزادی ک تا اینجا میاد پلاک ۵",  # «که»
    "طبقه ۳ و ۴", "پلاک ۱۲ و ۱۳",
])
def test_letters_that_are_no_address(text: str) -> None:
    said = read(text)
    long = [w for w in ("خیابان", "کوچه", "پلاک", "طبقه", "میدان", "واحد") if w in said]
    assert all(w in text for w in long)
    assert sum(said.count(w) for w in long) == sum(text.count(w) for w in long)


def test_a_line_break_ends_the_address() -> None:
    assert read("پ ۱۲\nخیابان آزادی").startswith("پ دوازده")
