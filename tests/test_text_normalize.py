"""One form for every letter, and the way back to what was typed."""
from __future__ import annotations

import pytest

from pve.ir import Ezafe
from pve.text import normalize, parse


@pytest.mark.parametrize(("typed", "clean"), [
    ("كتاب علي", "کتاب علی"),                       # Arabic kaf and yeh
    ("موسى", "موسی"),
    ("ﻛﺘﺎﺏ", "کتاب"),                               # presentation forms
    ("ﻻﻟﻪ", "لاله"),
    ("کتـــاب", "کتاب"),                             # tatweel
    ("۱۲۳ ٤٥٦ 789", "123 456 789"),
    ("１２３", "123"),
    ("کتاب\u200f\u202b\ufeff خوب", "کتاب خوب"),        # marks of direction
    ("کتاب\u00a0\u2003 خوب", "کتاب خوب"),             # other spaces
    ("می\u200c\u200cروم", "می\u200cروم"),
    ("\u200cکتاب\u200c", "کتاب"),
    ("کتاب \u200cها", "کتاب ها"),
    ("سلاااام", "سلام"),
    ("۱۰–۲۰", "10-20"),
    ("حتماً", "حتما"),
    ("معلّم", "معلم"),
    ("آب", "آب"),
    ("ا\u0653ب", "آب"),
    ("مؤمن مسئول", "مؤمن مسئول"),
    ("", ""),
])
def test_clean_text(typed: str, clean: str) -> None:
    assert normalize(typed).text == clean


@pytest.mark.parametrize("typed", [
    "كتـــابِ  خوبِ\u200f علي؛ ۱۲۳", "ﻻﻟﻪ و ﷲ و ﷼", "\ufeffسلاااام\u200c\u200cها", "خانهٔ ما، خانه\u200cی شما", "e\u0301te ½ ①",
])
def test_offsets_cover_the_original_in_order(typed: str) -> None:
    n = normalize(typed)
    assert len(n.text) == len(n.starts) == len(n.ends)
    assert n.starts == sorted(n.starts)
    assert all(0 <= a < b <= len(typed) for a, b in zip(n.starts, n.ends, strict=True))


def test_a_span_is_what_was_typed() -> None:
    text = "این كتـــابِ خوب"
    word = parse(text).words[1]
    assert (word.text, word.norm) == ("كتـــابِ", "کتاب")
    assert text[word.start : word.end] == word.text


@pytest.mark.parametrize(("typed", "norm", "marks"), [
    ("کُشتی", "کشتی", "کُشتی"), ("حتماً", "حتما", "حتماً"), ("معلّم", "معلم", "معلّم"), ("گِل", "گل", "گِل"),
    ("مِلک", "ملک", "مِلک"), ("کتاب", "کتاب", ""), ("سَرْ", "سر", "سَرْ"),
])
def test_diacritics_are_kept_as_evidence(typed: str, norm: str, marks: str) -> None:
    word = parse(typed).words[0]
    assert (word.norm, word.marks) == (norm, marks)


@pytest.mark.parametrize(("typed", "norm", "ezafe"), [
    ("خانهٔ ما", "خانه", Ezafe.YE), ("خانۀ ما", "خانه", Ezafe.YE), ("خانه‌ی ما", "خانه", Ezafe.YE), ("خانه ی ما", "خانه", Ezafe.YE),
    ("کتابِ من", "کتاب", Ezafe.E), ("توجهِ شما", "توجه", Ezafe.E), ("صدایِ تو", "صدای", Ezafe.YE), ("علیِ ما", "علی", Ezafe.E),
])
def test_a_written_ezafe(typed: str, norm: str, ezafe: Ezafe) -> None:
    word = parse(typed).words[0]
    assert (word.norm, word.ezafe_hard, word.marks) == (norm, ezafe, "")


def test_an_ezafe_and_a_vowel_on_one_word() -> None:
    word = parse("گُلِ سرخ").words[0]
    assert (word.norm, word.ezafe_hard, word.marks) == ("گل", Ezafe.E, "گُل")


def test_a_kasra_with_nothing_after_it_is_a_vowel_not_an_ezafe() -> None:
    word = parse("بهِ").words[0]
    assert word.ezafe_hard is None
    assert word.marks == "بهِ"


def test_an_unmarked_word_leaves_the_ezafe_open() -> None:
    assert parse("کتاب من").words[0].ezafe_hard is None
