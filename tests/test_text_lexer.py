"""Where words and sentences begin and end."""
from __future__ import annotations

import pytest
from test_text_support import SILENT, read, words

from pve.ir import Break, Kind, Sentence
from pve.text import TextOptions, parse, split_sentence
from pve.text.verbs import is_verb_form


def norms(text: str) -> list[str]:
    return [w.norm for w in words(text)]


def parts(text: str) -> list[tuple[str, str]]:
    return [(text[s.start : s.end], s.terminal) for s in parse(text).sentences]


@pytest.mark.parametrize(("typed", "expected"), [
    ("می‌روم و نمی‌آیم", ["می‌روم", "و", "نمی‌آیم"]),
    ("کتاب‌ها را خواندم", ["کتاب‌ها", "را", "خواندم"]),
    ("می روم", ["می‌روم"]),
    ("نمی خواهم", ["نمی‌خواهم"]),
    ("کتاب ها و کتاب های من", ["کتاب‌ها", "و", "کتاب‌های", "من"]),
    ("بزرگ ترین شهر", ["بزرگ‌ترین", "شهر"]),
    ("رفته ام", ["رفته‌ام"]),
    ("۵ می به بعد", ["پنج", "می", "به", "بعد"]),
    ("خوبی؟", ["خوبی", "؟"]),
    ("«سلام»", ["«", "سلام", "»"]),
    ("علی،حسن", ["علی", "،", "حسن"]),
])
def test_words(typed: str, expected: list[str]) -> None:
    assert norms(typed) == expected


@pytest.mark.parametrize("typed", [
    "از می مست شد", "از می خوردن دست کشید", "به می دعوت کرد", "جام می ناب", "سی می تولد اوست", "۳۰ می تولد اوست",
    "اول می روز کارگر است", "اواخر می بارندگی است", "می سرخ نوشید",
])
def test_wine_and_the_month_of_may_stay_alone(typed: str) -> None:
    assert "می" in norms(typed)


@pytest.mark.parametrize("typed", [
    "سی می رسیم", "ساعت ده می روم", "از اینجا می روم", "در می رفت", "بر می گردد", "ده تا می خوام", "پنج می شود", "جام می نوشید",
    "می چسبونیمش", "به مدرسه می رود", "با هم می خندیدیم", "دو می خواهم", "از او می ترسم", "ده نمی شود",
])
def test_the_verb_keeps_its_prefix(typed: str) -> None:
    assert not {"می", "نمی"} & set(norms(typed))


@pytest.mark.parametrize("form", [
    "روم", "خواهمش", "شه", "خونه", "تونستم", "دونم", "گم", "ره", "دیدمشان", "رفته\u200cام", "گرداند", "ذاره", "آیند",
])
def test_verb_forms(form: str) -> None:
    assert is_verb_form(form)


@pytest.mark.parametrize("word", ["روز", "تولد", "مست", "مراسم", "تعطیل", "امسال", "جشن", "سفر", "هوا"])
def test_no_verb_forms(word: str) -> None:
    assert not is_verb_form(word)


def test_joining_can_be_turned_off() -> None:
    assert [w.norm for w in words("می روم", join_affixes=False)] == ["می", "روم"]


@pytest.mark.parametrize(("typed", "expected"), [
    ("سلام. خوبی؟ من هم خوبم!", [("سلام.", "."), ("خوبی؟", "?"), ("من هم خوبم!", "!")]),
    ("قیمت ۳.۵ دلار شد.", [("قیمت ۳.۵ دلار شد.", ".")]),
    ("دکتر م. امید آمد.", [("دکتر م. امید آمد.", ".")]),
    ("سال ۱۳۵۷ ه.ش. آغاز شد.", [("سال ۱۳۵۷ ه.ش. آغاز شد.", ".")]),
    ("به info@example.com بنویس.", [("به info@example.com بنویس.", ".")]),
    ("نسخه 1.2.3 آمد. بگیر", [("نسخه 1.2.3 آمد.", "."), ("بگیر", "")]),
    ("ثبت شد.باشه", [("ثبت شد.", "."), ("باشه", "")]),
    ("واقعاً؟؟!!", [("واقعاً؟؟!!", "?")]),
    ("یک\nدو", [("یک", ""), ("دو", "")]),
    ("خب... ببینیم", [("خب... ببینیم", "")]),
    ("سلام", [("سلام", "")]),
])
def test_sentences(typed: str, expected: list[tuple[str, str]]) -> None:
    assert parts(typed) == expected


@pytest.mark.parametrize("typed", ["", " ", "\n\n", "\u200c", "\u200f \ufeff"])
def test_nothing_to_say(typed: str) -> None:
    assert parse(typed).sentences == []


def test_the_last_spoken_word_ends_the_sentence() -> None:
    for s in parse("سلام، خوبی؟ آره.").sentences:
        spoken = [w for w in s.words if w.kind not in SILENT]
        assert spoken[-1].brk is Break.MAJOR
        assert all(w.brk is not Break.MAJOR for w in spoken[:-1])


@pytest.mark.parametrize("mark", ["،", "؛", ":", " - ", " ("])
def test_a_mark_is_a_short_break(mark: str) -> None:
    assert words(f"رفتم{mark} دیدم")[0].brk is Break.MINOR


def test_a_hyphen_inside_a_name_is_not() -> None:
    assert words("GPT-4")[0].brk is Break.NONE


def test_emoji_are_silent_words() -> None:
    kinds = [w.kind for w in words("سلام 😊👍🏽")]
    assert kinds[0] is Kind.WORD
    assert set(kinds[1:]) == {Kind.SYMBOL}
    assert read("سلام 😊👍🏽 خوبی") == "سلام خوبی"


# ------------------------------------------------------------------------------- long sentences

LONG = ("وزیر اقتصاد در نشست خبری امروز گفت که دولت برای مهار تورم برنامه تازه‌ای دارد، اما اجرای آن به همکاری مجلس و بانک مرکزی "
        "نیاز دارد؛ به گفته او نرخ رشد نقدینگی در نه ماه گذشته به ۲۵/۴ درصد رسیده و قرار است تا پایان سال ۱۴۰۳ به کمتر از "
        "بیست و پنج درصد برسد و بودجه ۱۲۵۰۰۰۰۰۰۰ تومانی آن هم تأمین شده است.")


def spoken_count(s: Sentence) -> int:
    return sum(w.kind not in SILENT for w in s.words)


@pytest.mark.parametrize("limit", [8, 12, 20, 40])
def test_a_long_sentence_is_divided_at_safe_places(limit: int) -> None:
    whole = parse(LONG, options=TextOptions(max_words=0)).sentences
    assert len(whole) == 1
    before = [(w.norm, w.start) for w in whole[0].words]
    pieces = split_sentence(whole[0], limit)
    assert [(w.norm, w.start) for s in pieces for w in s.words] == before
    assert all(spoken_count(s) <= limit for s in pieces)
    assert [s.terminal for s in pieces] == [""] * (len(pieces) - 1) + ["."]
    for left, right in zip(pieces, pieces[1:], strict=False):
        assert left.words[-1].end <= right.words[0].start  # never inside a number
        assert left.end <= right.start


def test_the_strongest_mark_wins() -> None:
    first, second = split_sentence(parse("او گفت می‌آید، ولی نیامد؛ ما هم رفتیم و شام خوردیم").sentences[0], 10)
    assert first.words[-1].norm == "؛"
    assert second.words[0].norm == "ما"


def test_a_short_sentence_is_left_alone() -> None:
    assert len(parse("سلام، خوبی، چه خبر؟").sentences) == 1


def test_a_written_ezafe_is_not_cut() -> None:
    text = " ".join(["کتابِ"] * 11 + ["من"])
    for s in split_sentence(parse(text).sentences[0], 12):
        assert spoken_count(s) == 12


@pytest.mark.parametrize(("typed", "expected"), [
    ("چی می ده به من", "چی می_ده به من"), ("نمی ده", "نمی_ده"), ("سی می ده نفر آمدند", "سی می ده نفر آمدند"), ("از می ده ساله", "از می ده ساله"),
    ("بازار رمز ارز", "بازار رمز_ارز"), ("رمز ارزها", "رمز_ارزها"), ("فناوری بلاک چین", "فناوری بلاک_چین"), ("کشور چین", "کشور چین"), ("نرخ ارز", "نرخ ارز"),
])
def test_one_word_typed_as_two(typed, expected):
    assert norms(typed) == expected.replace("_", "\u200c").split()
