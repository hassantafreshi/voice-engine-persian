"""Corrections: scopes, conditions, phrases, inflected forms, bad lines."""
from __future__ import annotations

import pytest

from pve.ir import Ezafe
from pve.lexicon import Lexicon, OverrideError, Overrides
from pve.text import parse


@pytest.fixture(scope="module")
def lex() -> Lexicon:
    return Lexicon(shards=["cc0"])


def read(lex: Lexicon, text: str, *entries: dict) -> dict:
    u = lex.annotate(parse(text), Overrides.of(entries))
    return {w.norm: w for w in u.words}


def only(word) -> str:
    phones = {r.phones for r in word.live}
    assert len(phones) == 1 and all(r.hard for r in word.live), word.live
    return phones.pop()


def test_a_word_is_forced_and_the_others_stay_visible(lex):
    w = read(lex, "مهر او", {"word": "مهر", "reading": "mohr", "scope": "request"})["مهر"]
    assert only(w) == "mohr" and "I-USER" in w.flags
    assert w.live[0].sources[0] == "request"
    assert any(r.phones == "mehr" and r.pruned_by == "override" for r in w.readings)


def test_a_reading_nobody_knows(lex):
    w = read(lex, "زرلیو آمد", {"word": "زرلیو", "reading": "zarliyo", "pos": "PROPN", "scope": "user"})["زرلیو"]
    assert only(w) == "zarliyo" and w.live[0].pos == "PROPN" and "W-GUESS" not in w.flags


def test_inflected_forms_follow(lex):
    e = {"word": "زرلیو", "reading": "zarliyo", "pos": "PROPN", "scope": "user"}
    got = read(lex, "زرلیوها و زرلیوی من", e)
    assert got["زرلیوها"].readings[0].phones == "zarliyohA"
    assert got["زرلیوی"].readings[0].phones.startswith("zarliyo")


@pytest.mark.parametrize("text, phones", [("علی سوار کشتی شد", "kaSti"), ("سوار آن کشتی شد", "kaSti")])
def test_condition_within_a_window(lex, text, phones):
    e = {"word": "کشتی", "reading": "kaSti", "when": {"left": ["سوار"], "window": 3}, "scope": "global"}
    assert only(read(lex, text, e)["کشتی"]) == phones
    assert len({r.phones for r in read(lex, "او کشتی گرفت", e)["کشتی"].live}) > 1


def test_negative_and_pos_conditions(lex):
    e = {"word": "معین", "reading": "mo?in", "when": {"left_pos": "PROPN"}, "scope": "global"}
    assert only(read(lex, "محمد معین", e)["معین"]) == "mo?in"
    n = {"word": "گل", "reading": "gol", "when": {"not_right": ["و"]}, "scope": "global"}
    assert only(read(lex, "گل زیبا", n)["گل"]) == "gol"
    assert len({r.phones for r in read(lex, "گل و لای", n)["گل"].live}) > 1


def test_higher_scope_wins_whatever_the_order(lex):
    a = {"word": "مهر", "reading": "mohr", "scope": "doc:42"}
    b = {"word": "مهر", "reading": "mehr", "scope": "global"}
    for entries in ((a, b), (b, a)):
        assert only(read(lex, "مهر", *entries)["مهر"]) == "mohr"


def test_phrase_and_hyphens(lex):
    got = read(lex, "ملک الموت آمد", {"phrase": "ملک الموت", "reading": "malak-ol-mowt", "scope": "global"})
    assert only(got["ملک"]) + only(got["الموت"]) == "malakolmowt"


def test_ezafe_of_an_override(lex):
    assert read(lex, "مهر من", {"word": "مهر", "reading": "mohr", "ezafe": "e", "scope": "doc:42"})["مهر"].ezafe_hard is Ezafe.E


def test_typed_marks_are_more_specific_than_an_override(lex):
    w = read(lex, "مِهر او", {"word": "مهر", "reading": "mohr", "scope": "user"})["مهر"]
    assert {r.phones for r in w.live} == {"mehr"}


def test_file_scopes_and_comments(lex, tmp_path):
    f = tmp_path / "fix.jsonl"
    f.write_text('# ours\n\n{"word":"مهر","reading":"mohr","scope":"project:a"}\n{"regex":"^09","class":"phone"}\n{"word":"گل","reading":"gel"}\n', "utf-8")
    assert [o.words[0] for o in Overrides.load(f).entries] == ["گل"]
    assert [o.words[0] for o in Overrides.load(f, scopes={"project:a"}).entries] == ["مهر", "گل"]


@pytest.mark.parametrize("line, message", [
    ("{", "not JSON"), ('{"word":"گل"}', "reading"), ('{"word":"گل","reading":"gül"}', "phoneme"), ('{"word":"گل","reading":"gol","scope":"x"}', "scope"),
    ('{"word":"گل","reading":"gol","when":{"near":["و"]}}', "condition"), ('{"phrase":"گل سرخ","reading":"gol"}', "one reading"),
])
def test_bad_lines_name_file_and_line(tmp_path, line, message):
    f = tmp_path / "fix.jsonl"
    f.write_text("# x\n" + line + "\n", "utf-8")
    with pytest.raises(OverrideError, match=message) as e:
        Overrides.load(f)
    assert "fix.jsonl:2" in str(e.value)


def test_a_request_does_not_leak_into_the_next(lex):
    read(lex, "مهر", {"word": "مهر", "reading": "mohr", "scope": "request"})
    assert len({r.phones for r in lex.annotate(parse("مهر")).words[0].live}) > 1
