"""The project's own sentences: which may be trained on, and in which fold they are."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/passes"))
import own_sentences as own

TEXTS = [f"جمله شماره {w} برای آزمایش {w}" for w in ("سیب", "گلابی", "انار", "هلو", "موز", "انگور", "خربزه", "توت")]


def test_new_sentences_move_no_old_one():
    before = own.deal(TEXTS, {})
    more = ["یک متن کاملا دیگر درباره باران پاییزی", *TEXTS, "کوه بلند پشت شهر پوشیده از برف است"]
    assert own.deal(more, dict(zip(TEXTS, before)))[1:-1] == before


def test_near_copies_share_a_fold():
    a, b = "پزشک گفت پایش باید در گچ بماند", "پزشک گفت پایش باید در گچ باشد"
    x = own.deal([a, b], {})
    assert x[0] == x[1]
    assert own.deal([a, b], {b: 3}) == [3, 3]
    assert own.deal([a, b, a + " هنوز"], {a: 1, b: 2}) == [1, 2, -1]              # near both: left out


def test_what_is_measured_on_is_not_trained_on():
    row = lambda text, phones="melk", **k: {"text": text, "word": "ملک", "phones": phones} | k
    rows = [row("این ملک را پارسال از عمویم خریدم"), row("ملک شمالی شهر فروخته شد"), row("ملک شمالی شهر فروخته شد", "malek"), row("ملک او بزرگ است"), row("ملک او بزرگ است")]
    out, stat = own.choose(rows, own.runs("دیروز این ملک را پارسال از عمویم خریدم گفت"), {})
    assert [r["text"] for r in out] == ["ملک او بزرگ است"] and out[0]["occurrence"] == 1
    assert stat["in a closed set"] == 1 and stat["contradiction"] == 1 and stat["twice"] == 2
