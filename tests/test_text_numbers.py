"""Number words: the words themselves, their phones, and the ones a writer typed as words."""
from __future__ import annotations

import pytest
from test_text_support import phones, read, words

from pve.phonemes import is_valid
from pve.text import numbers
from pve.text.numbers import cardinal, fraction, ordinal


def norm(said: list[numbers.Said]) -> str:
    return " ".join(w.norm for w in said)


@pytest.mark.parametrize(("n", "said"), [
    (0, "صفر"), (1, "یک"), (10, "ده"), (11, "یازده"), (14, "چهارده"), (16, "شانزده"), (17, "هفده"), (18, "هجده"),
    (21, "بیست و یک"), (40, "چهل"), (99, "نود و نه"), (100, "صد"), (101, "صد و یک"), (200, "دویست"),
    (365, "سیصد و شصت و پنج"), (600, "ششصد"), (1000, "هزار"), (1001, "هزار و یک"), (1403, "هزار و چهارصد و سه"),
    (2024, "دو هزار و بیست و چهار"), (100_000, "صد هزار"), (250_500, "دویست و پنجاه هزار و پانصد"),
    (1_000_000, "یک میلیون"), (12_500_000, "دوازده میلیون و پانصد هزار"), (1_000_000_001, "یک میلیارد و یک"),
    (2_500_000_000_000, "دو هزار و پانصد میلیارد"),
])
def test_cardinal(n: int, said: str) -> None:
    assert norm(cardinal(n)) == said


@pytest.mark.parametrize(("typed", "said"), [
    ("۰", "sefr"), ("۱", "yek"), ("۲", "do"), ("۳", "se"), ("۴", "CahAr"), ("۵", "panj"), ("۶", "SeS"), ("۷", "haft"),
    ("۸", "haSt"), ("۹", "noh"), ("۱۰", "dah"), ("۱۱", "yAzdah"), ("۱۲", "davAzdah"), ("۱۳", "sizdah"),
    ("۱۴", "CahArdah"), ("۱۵", "pAnzdah"), ("۱۶", "SAnzdah"), ("۱۷", "hefdah"), ("۱۸", "hejdah"), ("۱۹", "nuzdah"),
    ("۲۰", "bist"), ("۳۰", "si"), ("۴۰", "Cehel"), ("۵۰", "panjAh"), ("۶۰", "Sast"), ("۷۰", "haftAd"),
    ("۸۰", "haStAd"), ("۹۰", "navad"), ("۱۰۰", "sad"), ("۲۰۰", "devist"), ("۳۰۰", "sisad"), ("۴۰۰", "CahArsad"),
    ("۵۰۰", "pAnsad"), ("۶۰۰", "SeSsad"), ("۷۰۰", "haftsad"), ("۸۰۰", "haStsad"), ("۹۰۰", "nohsad"),
    ("۱۰۰۰", "hezAr"), ("۲۵", "bist o panj"), ("۱۴۰۳", "hezAr o CahArsad o se"),
    ("۲۵۰۰۰۰۰", "do milyun o pAnsad hezAr"),
])
def test_phones_of_digits(typed: str, said: str) -> None:
    assert phones(typed) == said


def test_the_whole_table_is_in_the_alphabet() -> None:
    for table in (numbers.PHONES, numbers.SPOKEN):
        for word, reading in table.items():
            assert is_valid(reading), word


@pytest.mark.parametrize(("n", "said", "sound"), [
    (1, "یکم", "yekom"), (2, "دوم", "dovvom"), (3, "سوم", "sevvom"), (5, "پنجم", "panjom"), (9, "نهم", "nohom"),
    (30, "سی‌ام", "si?om"), (23, "بیست و سوم", "bist o sevvom"), (100, "صدم", "sadom"),
    (1000, "هزارم", "hezArom"),
])
def test_ordinal(n: int, said: str, sound: str) -> None:
    result = ordinal(str(n))
    assert norm(result) == said
    assert " ".join(w.phones for w in result) == sound


@pytest.mark.parametrize(("top", "bottom", "said"), [
    ("1", "2", "یک دوم"), ("3", "4", "سه چهارم"), ("2", "3", "دو سوم"), ("7", "10", "هفت دهم"),
])
def test_fraction(top: str, bottom: str, said: str) -> None:
    assert norm(fraction(top, bottom)) == said


@pytest.mark.parametrize(("text", "said"), [
    ("بیست و پنج", "bist o panj"),
    ("صد و بیست هزار تومان", "sad o bist hezAr"),
    ("بیست و نه هزار تومان", "bist o noh hezAr"),
    ("نود و نه", "navad o noh"),
    ("سیزده و نیم", "sizdah o nim"),
    ("پونصد تومن", "punsad"),
])
def test_number_words_typed_as_words(text: str, said: str) -> None:
    assert phones(text) == said


def nine(text: str) -> list[bool]:
    """For every «نه» in the text: was it read as 9?"""
    return [any(r.phones == "noh" for r in w.readings) for w in words(text) if w.norm == "نه"]


@pytest.mark.parametrize("text", [
    "نه گرم طلا", "ساعت نه و ربع", "نه و نیم گرم", "صفر نه", "کد صفر نه، درسته؟", "یک دو نه، سه چهار",
    "ساعت نه، مغازه باز می‌شه", "دو سال و نه ماه قسط مونده", "بیست و نه هزار تومان",
])
def test_nine(text: str) -> None:
    assert nine(text) == [True]


@pytest.mark.parametrize("text", [
    "نه، ثبت نکن", "بله یا نه", "بله یا نه و دو مورد دیگه", "گفتم نه و ده دقیقه صبر کردم", "هر دو نه، فقط اولی",
    "فقط دو گرم و نه بیشتر.", "شماره نه ولی اسمش رو دارم", "نه گرم نه سرد",
    "فاکتور شما نه تایید شده نه رد", "ردیف دو نه، ردیف سه رو می‌گم",
])
def test_no(text: str) -> None:
    assert not any(nine(text))


def test_two_amounts_side_by_side_are_not_one_number() -> None:
    assert read("۱۲۰ و ۵ گرم") == "صد و بیست، و پنج گرم"
    assert read("۲۵ هزار و ۵۰۰ تومان") == "بیست و پنج هزار و پانصد تومان"
