"""The whole front end: real-looking texts, and what must hold for every string."""
from __future__ import annotations

import random
import time
import unicodedata

import pytest
from test_text_support import SILENT, read

from pve.ir import Kind
from pve.phonemes import is_valid
from pve.text import TextOptions, parse

REAL = {
    "نرخ دلار در بازار آزاد امروز، ۱۲ مرداد ۱۴۰۳، به ۵۸٬۲۵۰ تومان رسید که ۲٫۳٪ بیشتر از دیروز است.":
        "نرخ دلار در بازار آزاد امروز، دوازده مرداد هزار و چهارصد و سه، به پنجاه و هشت هزار و دویست و پنجاه تومان رسید که "
        "دو ممیز سه درصد بیشتر از دیروز است",
    "پرسپولیس ۲-۱ استقلال را برد و با ۴۵ امتیاز صدرنشین شد.":
        "پرسپولیس دو بر یک استقلال را برد و با چهل و پنج امتیاز صدرنشین شد",
    "سلاااام خوبی؟؟ 😊 ساعت ۵ میام دم خونتون، شماره‌ام 09121234567 هست":
        "سلام خوبی ساعت پنج میام دم خونتون، شماره‌ام صفر نهصد و دوازده، صد و بیست و سه، چهل و پنج، شصت و هفت هست",
    "فاکتور شماره ۱۲۳۴۵ به مبلغ ۲,۵۰۰,۰۰۰ ریال در تاریخ ۱۴۰۳/۰۵/۱۲ صادر شد.":
        "فاکتور شماره صد و بیست و سه، چهل و پنج به مبلغ دو میلیون و پانصد هزار ریال در تاریخ دوازده مرداد هزار و چهارصد و سه صادر شد",
    "فایل PDF رو تو WhatsApp فرستادم، لینکش www.example.com هم هست":
        "فایل PDF رو تو WhatsApp فرستادم، لینکش example دات com هم هست",
    "جلسه از ساعت ۱۰:۳۰ تا ۱۲:۰۰ در طبقه ۳ برگزار می شود":
        "جلسه از ساعت ده و نیم تا دوازده در طبقه سه برگزار می‌شود",
    "۳ عدد نان، ۱/۲ کیلو پنیر و ۲ لیتر شیر بخر":
        "سه عدد نان، نیم کیلو پنیر و دو لیتر شیر بخر",
    "رمز ورود شما 482913 است. آن را به کسی ندهید.":
        "رمز ورود شما چهل و هشت، بیست و نه، سیزده است آن را به کسی ندهید",
    "امام علي (ع) در سال ۴۰ ه.ق. به شهادت رسيد.":
        "امام علی علیه‌السلام در سال چهل هجری قمری به شهادت رسید",
}


@pytest.mark.parametrize(("text", "said"), REAL.items())
def test_real_texts(text: str, said: str) -> None:
    assert read(text) == said


# ------------------------------------------------------------------- what holds for every string

LETTERS = "ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیءآأإؤئةيكىۀ"
OTHERS = ("\u200c" * 6 + "ًٌٍَُِّْٰـ\u0654\u0653" + "0123456789۰۱۲۳۴۵۶۷۸۹٠١٢٣" + " " * 20 + "\n.,،؛:!?؟/-–—+%٪$€()«»\"'@#&*=×÷~<>°²³½¾٫٬…_|\\"
          "abcxyzABCXYZkmgKMG😊👍\u200f\u200d\ufeff\u00ad¬αиñé你אअ①Ⅳ﷼ﷲﻼ\x00\ud800")
PIECES = ["۰۹۱۲۳۴۵۶۷۸۹", "۱۴۰۳/۰۵/۱۲", "کد ملی ", "تلفن ", "فاکتور ", "ساعت ", "۱۰:۳۰", "می ", "ها", "تومان", "میلیون", "کارت ",
          "6037-9971-1234-5678", "IR820540102680020817909002", "http://a.ir/x", "a@b.com", "v1.2.3", "5kg", " و ", "نه", "بیست", "هزار",
          " ی ", "مهر ", "ه.ش.", "(ع)", "۱۲ ب ۳۴۵ ایران ۶۷", "$", "K", "1,000", "۲۵۰،۰۰۰", "-۵", "۳/۴"]


def strings(seed: int, count: int) -> list[str]:
    rnd = random.Random(seed)
    alphabet = LETTERS + OTHERS
    return ["".join(rnd.choice(PIECES) if rnd.random() < 0.3 else rnd.choice(alphabet) for _ in range(rnd.randint(0, 30)))
            for _ in range(count)]


def any_characters(seed: int, count: int) -> list[str]:
    rnd = random.Random(seed)
    return ["".join(chr(rnd.randrange(0x110000)) for _ in range(rnd.randint(1, 12))) for _ in range(count)]


def check(text: str) -> None:
    result = parse(text)
    covered = bytearray(len(text))
    for s in result.sentences:
        assert s.words
        assert s.terminal in ("", ".", "?", "!")
        for w in s.words:
            assert 0 <= w.start < w.end <= len(text)
            assert w.text == text[w.start : w.end]
            assert w.norm
            assert all(is_valid(r.phones) for r in w.readings)
            covered[w.start : w.end] = b"\1" * (w.end - w.start)
    for i, c in enumerate(text):
        if c != "ـ" and unicodedata.category(c)[0] in "LN":
            assert covered[i], (text, i, c)
    assert parse(text) == result


@pytest.mark.parametrize("seed", range(6))
def test_fuzz(seed: int) -> None:
    for text in strings(seed, 500):
        check(text)


def test_fuzz_all_of_unicode() -> None:
    for text in any_characters(1, 1500):
        check(text)


@pytest.mark.parametrize("text", [
    "", "\x00", "\ud800", "\udfff\ud800", "ـ", "\u200c", "ِ", "ٔ", "٫", ".", "-", "@", "#", "$", "https://", "@@", "a@", "1:", "1/", "/1", "((((",
    "»»««", "0" * 5000, "9" * 5000, "1," * 1000, "1." * 1000, "a" * 5000, "ا" * 5000, "🏳️‍🌈", "\u0301" * 50,
])
def test_odd_strings(text: str) -> None:
    check(text)


@pytest.mark.parametrize("text", REAL)
def test_every_word_that_was_a_number_has_a_reading(text: str) -> None:
    for w in parse(text).words:
        if w.kind not in SILENT and any(c.isdigit() for c in w.text):
            assert w.readings
            assert w.kind in (Kind.WORD, Kind.LATIN)


@pytest.mark.parametrize("text", [*REAL, "ساعت ۹ و ۲۹ دقیقه", "۹۹ تومان", "بیست و نهم مهر", "می روم و کتاب ها را می خوانم"])
def test_prepared_text_stays_as_it_is(text: str) -> None:
    once = " ".join(w.norm for w in parse(text).words)
    twice = " ".join(w.norm for w in parse(once).words)
    assert twice == once


def test_the_input_is_kept() -> None:
    text = "كتابِ  خوب 😊"
    assert parse(text).text == text


def test_the_default_options_are_the_written_register() -> None:
    assert parse("۵۰۰ تومان") == parse("۵۰۰ تومان", options=TextOptions())


# -------------------------------------------------------------------------------------- speed

def best_ms(text: str, runs: int = 30) -> float:
    best = float("inf")
    for _ in range(runs):
        begin = time.perf_counter()
        parse(text)
        best = min(best, time.perf_counter() - begin)
    return best * 1000


def test_twelve_words_take_well_under_five_milliseconds() -> None:
    assert best_ms("قیمت ۲۵۰۰۰۰۰ تومان برای ۳ عدد کتاب خوب در سال ۱۴۰۳ مناسب بود.") < 5


@pytest.mark.parametrize("piece", ["سلام خوبی ", "۱۲۳۴۵ ", "9123456789 ", "۱۲/", "a.b@", "و ۵ ", "می ", "سند ۵، "])
def test_the_time_grows_with_the_length_and_not_with_its_square(piece: str) -> None:
    short, long = best_ms(piece * 100, 5), best_ms(piece * 3200, 1)
    assert long < 200 * short + 50  # 32 times the text; its square would be 1024
