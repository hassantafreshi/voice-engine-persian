"""The correction loop names the layer at fault, repairs the sentence, and refuses what would break another."""
import json

import pytest

from pve.calibrate import Calibrator
from pve.compiler import Compiler


@pytest.fixture(scope="module")
def compiler():
    return Compiler.load()


@pytest.fixture
def loop(compiler, tmp_path):
    return Calibrator(compiler, tmp_path)


def test_right_already(loop):
    d = loop.report("مردم به خیابان آمدند.", "مردم", "mardom")
    assert d.layer == "none" and d.override is None


def test_missing_reading_is_repaired_by_an_override(loop):
    right = "Coroqus"                                                 # no guess of the engine for this made-up word
    d = loop.report("چرغوس باز شد.", "چرغوس", right)
    assert d.layer in ("missing reading", "scorer", "lexicon")
    assert loop.accept(d) == []
    assert loop.check() == [] and loop.holds(f"چرغوس باز شد.\t{right} bAz Sod")


def test_homograph_override_is_conditional(loop):
    d = loop.report("علی کشتی گرفت.", "کشتی", "kaSti")            # wrong on purpose: only the mechanism counts
    assert d.layer in ("scorer", "lexicon") and "when" in d.override


def test_override_that_breaks_an_accepted_line_is_refused(loop):
    first = loop.report("چرغوس باز شد.", "چرغوس", "Ceroqus")
    assert loop.accept(first) == []
    second = loop.report("چرغوس باز شد.", "چرغوس", "Coroqus")
    assert second.layer == "marks"
    second.override = {"word": "چرغوس", "reading": "Coroqus", "scope": "user"}
    assert loop.accept(second) == [first.golden]
    assert len((loop.dir / "overrides.jsonl").read_text("utf-8").splitlines()) == 1


def test_speech_never_overrides(loop):
    d = loop.report("علی کشتی گرفت.", "کشتی", "kaSti", source="speech", weight=0.4)
    assert d.override is None
    with pytest.raises(ValueError):
        loop.accept(d)
    ex = json.loads((loop.dir / "examples.jsonl").read_text("utf-8").splitlines()[-1])
    assert ex["weight"] == 0.4 and ex["source"] == "speech"


def test_ezafe_constraint_and_word_not_found(loop):
    assert loop.report("از خانه رفت.", "از", ezafe=True).layer == "ezafe constraint"
    assert loop.report("از خانه رفت.", "مدرسه", "madrese").layer == "normaliser"


def test_bad_input(loop):
    with pytest.raises(ValueError):
        loop.report("از خانه رفت.", "خانه", "خانه")
    with pytest.raises(ValueError):
        loop.report("از خانه رفت.", "خانه")
