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


def test_phones_are_compared_as_they_are_said(loop):
    assert loop.report("شنبه آمد.", "شنبه", "Sambe").layer == "none"      # its reading is Sanbe
    for text, word, reading, said in (("شنبه آمد.", "شنبه", "Sanbe", "Sambe"), ("او حق دارد.", "حق", "haqq", "haq"), ("زن و مرد آمدند.", "و", "va", "o")):
        d = loop.report(text, word, reading)
        assert d.layer == "sound rule" and d.override is None and f"{reading} is said {said} here" in d.reason
        assert loop.report(text, word, said).layer == "none"
    d = loop.report("آرش آمد.", "آرش", "AraS")
    assert d.layer == "none" and d.want == "?AraS"                    # the first glottal stop is only spelling
    d = loop.report("محمد آمد.", "محمد", "mohamad")
    assert d.layer == "missing reading" and "mohammad" in d.reason and loop.accept(d) == []
    assert loop.holds("محمد آمد.\tmohamad _") and not loop.holds("محمد آمد.\tmohammad _")
    for bad in ("mohamad'", "m'oham'ad"):
        with pytest.raises(ValueError):
            loop.report("محمد آمد.", "محمد", bad)


def test_a_mark_in_the_text_is_stronger(loop):
    d = loop.report("بنّا آمد.", "بنّا", "banA")
    assert d.layer == "marks" and loop.accept(d) == [d.golden] and not loop.overrides()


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


WORD, TEXT = "چرغوس", "چرغوس باز شد."


def test_a_correction_for_one_project(compiler, tmp_path):
    """It counts, is diagnosed and is tested in that project, and nowhere else."""
    here, everywhere = Calibrator(compiler, tmp_path, "project:one"), Calibrator(compiler, tmp_path)
    d = here.report(TEXT, WORD, "Coroqus")
    assert d.override["scope"] == "project:one" and here.accept(d) == []
    assert here.report(TEXT, WORD, "Coroqus").layer == "none"
    assert Calibrator(compiler, tmp_path, scopes=["project:one"]).report(TEXT, WORD, "Coroqus").layer == "none"
    assert everywhere.report(TEXT, WORD, "Coroqus").layer != "none"
    assert (tmp_path / "golden.tsv").read_text("utf-8").rstrip().endswith('\t["project:one"]')
    assert everywhere.check() == [] == here.check()                       # its line is tested with its scope, whoever asks
    assert not json.loads((tmp_path / "cases.jsonl").read_text("utf-8").splitlines()[-1])["scopes"]


def test_scopes_may_disagree_but_not_with_themselves(compiler, tmp_path):
    everywhere, doc = Calibrator(compiler, tmp_path), Calibrator(compiler, tmp_path, "doc:42")
    assert everywhere.accept(everywhere.report(TEXT, WORD, "Ceroqus")) == []
    d = doc.report(TEXT, WORD, "Coroqus")
    assert d.layer == "marks" and doc.accept(d) == [] == everywhere.check()
    again = doc.report(TEXT, WORD, "Caroqus")
    assert doc.accept(again) == [d.golden] and len((tmp_path / "overrides.jsonl").read_text("utf-8").splitlines()) == 2


def test_a_general_correction_that_breaks_a_project_is_refused(compiler, tmp_path):
    here, everywhere = Calibrator(compiler, tmp_path, "project:one"), Calibrator(compiler, tmp_path)
    first = here.report(TEXT, WORD, "Coroqus")
    assert here.accept(first) == []
    assert everywhere.accept(everywhere.report(TEXT, WORD, "Ceroqus")) == [first.golden]       # "user" is above "project"


def test_an_inactive_scope_does_not_decide_the_check(compiler, tmp_path):
    (tmp_path / "overrides.jsonl").write_text(json.dumps({"word": WORD, "reading": "Caroqus", "scope": "doc:7"}) + "\n", "utf-8")
    k = Calibrator(compiler, tmp_path)
    assert k.accept(k.report(TEXT, WORD, "Coroqus")) == [] == k.check()


def test_a_reading_of_one_project_teaches_nobody_else(compiler, tmp_path):
    Calibrator(compiler, tmp_path, "project:one").report(TEXT, WORD, "Coroqus")
    assert not (tmp_path / "examples.jsonl").exists() and (tmp_path / "cases.jsonl").exists()
    Calibrator(compiler, tmp_path).report(TEXT, WORD, "Coroqus")
    assert (tmp_path / "examples.jsonl").exists()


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
