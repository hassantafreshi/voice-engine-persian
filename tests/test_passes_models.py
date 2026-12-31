"""The statistical passes: deterministic hashing, evidence without the prior, and robustness to strange input."""
import math

import numpy as np
import pytest

from pve.compiler import DATA
from pve.lexicon import Lexicon
from pve.passes import document, linear, tables
from pve.passes.collocation import Collocation
from pve.passes.view import View, group_sounds, loose, strict
from pve.text import parse

LEX = Lexicon()


@pytest.fixture(scope="module")
def scorers():
    return linear.Linear(DATA / "scorers.npz")


def view(text):
    return View(LEX.annotate(parse(text)).sentences[0])


def test_hash_is_the_same_on_every_machine():
    assert linear.hashes(["a"]).tolist() == [3904355907]
    ids = np.array([linear.class_hash("کشتی|kaSti")], np.uint64)
    a = linear.cells(linear.hashes(["w=x", "bow=y"]), ids, 20)
    assert a.shape == (1, 2) and (a == linear.cells(linear.hashes(["w=x", "bow=y"]), ids, 20)).all() and a.max() < 1 << 20


def test_scores_are_log_probabilities_over_the_sounds(scorers):
    v = view("علی سوار کشتی شد.")
    scorers.score_words(v)
    t = next(t for t in v.tokens if t.form == "کشتی")
    p = [math.exp(t.word.readings[s.readings[0]].scores["word"]) for s in t.sounds]
    assert sum(p) == pytest.approx(1.0, abs=1e-6)
    q = [math.exp(t.word.readings[k].scores["shape"]) for s in t.sounds for k in s.readings]
    assert sum(q) == pytest.approx(1.0, abs=1e-6)


def test_context_changes_the_evidence(scorers):
    def lead(text):
        v = view(text)
        scorers.score_words(v)
        t = next(t for t in v.tokens if t.form == "کشتی")
        s = {x.key: t.word.readings[x.readings[0]].scores["word"] for x in t.sounds}
        return s["keSti"] - s["koSti"]
    assert lead("ناخدا کشتی را به بندر برد.") > lead("تیم ملی کشتی مدال طلا گرفت.") + 2


def test_ezafe_tagger(scorers):
    v = view("کتاب پدر من روی میز است.")
    scorers.score_ezafe(v)
    z = [t.word.ezafe_logit["linear"] for t in v.tokens]
    assert z[0] > 0 and z[1] > 0 and z[-1] < 0


def test_collocation_is_bounded_and_only_for_homographs():
    v = view("ناخدا کشتی را به بندر برد.")
    Collocation(DATA / "senses.npz").annotate(v)
    t = next(t for t in v.tokens if t.form == "کشتی")
    s = {x.key: t.word.readings[x.readings[0]].scores["collocation"] for x in t.sounds if "collocation" in t.word.readings[x.readings[0]].scores}
    assert s["keSti"] > s["koSti"]
    assert all("collocation" not in r.scores for t in v.tokens if not t.ambiguous for r in t.word.readings)


def test_document_carries_a_sense_to_a_weak_mention():
    a, b = view("ناخدا کشتی را برد."), view("کشتی بزرگ بود.")
    i, j = (next(k for k, t in enumerate(v.tokens) if t.form == "کشتی") for v in (a, b))
    post = [[{s.key: 1.0 if n == 0 else 0.0 for n, s in enumerate(t.sounds)} for t in v.tokens] for v in (a, b)]
    post[0][i] = {"keSti": 0.98, "koSti": 0.02}
    post[1][j] = {"keSti": 0.45, "koSti": 0.55}
    assert document.annotate([a, b], post)
    s = {x.key: b.tokens[j].word.readings[x.readings[0]].scores.get("document", 0.0) for x in b.tokens[j].sounds}
    assert s["keSti"] > s["koSti"]


def test_a_table_of_another_version_is_refused_by_name(tmp_path):
    from pve.passes.tables import StaleTable
    for name, load in (("scorers.npz", linear.Linear), ("senses.npz", Collocation)):
        with np.load(DATA / name) as z:
            d = {k: z[k] for k in z.files}
        d["features"] = 1
        np.savez(tmp_path / name, **d)
        with pytest.raises(StaleTable, match="feature set 1.*tools/passes"):
            load(tmp_path / name)
    d["features"] = tables.FEATURES
    np.savez(tmp_path / "short.npz", **(d | {"sense_vectors": d["sense_vectors"][:, :10]}))
    with pytest.raises(StaleTable, match="do not belong together"):
        Collocation(tmp_path / "short.npz")
    np.savez(tmp_path / "lacks.npz", features=tables.FEATURES)
    with pytest.raises(StaleTable, match="lacks words"):
        Collocation(tmp_path / "lacks.npz")


def test_sounds():
    assert loose("?olum") == "olum" and strict("bannA") != strict("banA")
    w = LEX.annotate(parse("کشتی")).words[0]
    keys = [s.key for s in group_sounds(w)]
    assert len(keys) == len(set(keys)) and {"keSti", "koSti"} <= set(keys)


@pytest.mark.parametrize("word, apart", [("بنا", {"banA", "bannA"}), ("سری", {"seri", "serri"}), ("سری‌ها", {"serihA", "serrihA"}), ("ماده", {"mAde", "mAdde"})])
def test_a_doubled_consonant_that_tells_words_apart(word, apart):
    keys = {s.key for s in group_sounds(LEX.annotate(parse(word)).words[0])}
    assert apart <= keys


def test_a_final_double_is_no_sound_of_its_own():
    w = LEX.annotate(parse("فن")).words[0]
    keys = [s.key for s in group_sounds(w)]
    assert keys.count("fan") == 1 and "fann" not in keys
