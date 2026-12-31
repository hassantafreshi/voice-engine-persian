"""The whole text side: text in, decided phones out, with everything a caller may ask."""
import json
import shutil

import pytest

from pve.compiler import DATA, SWITCHES, Compiler, Options
from pve.ir import Ezafe
from pve.lexicon import Overrides


@pytest.fixture(scope="module")
def c():
    return Compiler.load(structure="")


STRANGE = ["", " ", ".", "؟!", "،،،", "«»", "😀", "a", "42", "۱۲/۳", "\u200c", "و", "را", "ا" * 60, "سلام\n\nخداحافظ", "hello دنیا 3", "(", "کتابِ", "ـــ", "؛ ؛ .", "ععع غغغ", "\x00"]


@pytest.mark.parametrize("text", STRANGE)
def test_nothing_crashes(c, text):
    u = c.compile(text)
    json.dumps(c.json(u, nbest=3), ensure_ascii=False)
    c.explain(u), c.phones(u), c.ipa(u)


def test_every_spoken_word_is_decided(c):
    u = c.compile("در سال ۱۴۰۲ حدود ۳۵٪ از مردم تهران، یعنی ۳ میلیون نفر، Google را نمی‌شناختند!")
    for w in u.words:
        if w.readings:
            assert w.reading is not None and 0.0 <= w.margin <= w.p <= 1.0 and 0.0 <= w.ezafe_p <= 1.0


def test_same_input_same_output(c):
    text = "علی کشتی گرفت و کشتی به بندر رسید."
    a, b = c.json(c.compile(text), nbest=5), c.json(c.compile(text), nbest=5)
    a.pop("trace_ms"), b.pop("trace_ms")
    assert a == b


def test_senses_of_a_homograph(c):
    assert "keSti" in c.phones(c.compile("ناخدا کشتی را به بندر برد."))
    assert "koSti" in c.phones(c.compile("تیم ملی کشتی ایران مدال طلا گرفت."))


def test_diacritics_are_hard(c):
    u = c.compile("ناخدا کُشتی را به بندر برد.")
    assert "koSti" in c.phones(u)
    assert c.compile("کتابِ علی").words[0].ezafe is not Ezafe.NONE


def test_request_override_is_hard(c):
    o = Options(overrides=Overrides.of([{"word": "کشتی", "reading": "koSti", "scope": "request"}]))
    assert "koSti" in c.phones(c.compile("ناخدا کشتی را به بندر برد.", o))
    assert "keSti" in c.phones(c.compile("ناخدا کشتی را به بندر برد."))


def test_every_pass_can_be_switched_off(c):
    text = "دکتر احمدی کتاب پدر خود را در کشتی خواند. کشتی به بندر رسید."
    for name in SWITCHES:
        assert c.phones(c.compile(text, Options(off=frozenset({name}))))
    u = c.compile(text, Options(off=frozenset(SWITCHES)))
    assert all(set(r.scores) <= {"lex", "posterior"} for w in u.words for r in w.readings)
    with pytest.raises(ValueError):
        Options(off=frozenset({"nonsense"}))


def test_json_lists_candidates_nbest_and_the_source(c):
    text = "علی کشتی گرفت."
    d = c.json(c.compile(text), nbest=4)
    words = d["sentences"][0]["words"]
    assert text[words[1]["start"] : words[1]["end"]] == "کشتی"
    assert {"keSti", "koSti"} <= {x["phones"] for x in words[1]["candidates"]}
    assert sum(x["p"] for x in words[1]["candidates"]) <= 1.001
    best = d["sentences"][0]["nbest"]
    assert len(best) == 4 and best[0]["logp"] >= best[1]["logp"]
    assert [x["phones"] for x in best[0]["words"]] == [w["reading"] for w in words if "reading" in w]


def test_explain_names_word_runner_up_and_evidence(c):
    text = c.explain(c.compile("ناخدا کشتی را به بندر برد."), "کشتی")
    assert "keSti" in text and "    before k" in text and "for:" in text


def test_trace_names_the_passes(c):
    names = [k for k, _ in c.compile("علی آمد.").trace]
    assert names[0] == "text" and "lexicon" in names and "search" in names


def test_document_sense(c):
    """The bare second mention follows the first."""
    u = c.compile("ناخدا کشتی را از بندر بیرون برد. کشتی بزرگ بود.")
    assert u.sentences[1].words[0].reading.phones == "keSti"


class Stub:
    """Stands in for the learned encoder: it is sure of what the light passes would never choose."""

    def annotate(self, sentence, view):
        assert view.sentence is sentence
        assert any("word" in r.scores and "shape" in r.scores for w in sentence.words for r in w.readings), "the linear scorers come first"
        for w in sentence.words:
            for r in w.readings:
                r.scores["structure"] = 0.0 if r.phones == "koSti" else -30.0
            w.ezafe_logit["structure"] = -30.0


def test_the_structural_model_is_one_more_witness(c):
    from pve.passes.search import Weights
    w = c.weights["base"]
    w = Weights(w.reading | {"structure": 1.0}, w.ezafe | {"structure": 1.0}, w.ezafe_bias, 1.0, w.rules)
    d = Compiler(c.lexicon, c.grammar, c.linear, c.collocation, Stub(), {"base": c.weights["base"], "structure": w})
    text = "ناخدا کشتی بزرگ خود را به بندر برد."
    u = d.compile(text)
    assert "koSti" in d.phones(u) and not any(x.ezafe is Ezafe.E for x in u.words)
    assert "structure" in [k for k, _ in u.trace]
    assert d.phones(d.compile(text, Options(off=frozenset({"structure"})))) == c.phones(c.compile(text))
    assert "structural model" in d.explain(u, "کشتی")
    off = Weights(w.reading | {"structure": 0.0}, w.ezafe | {"structure": 0.0}, w.ezafe_bias, 1.0, w.rules)
    silent = Compiler(c.lexicon, c.grammar, c.linear, c.collocation, Stub(), {"base": c.weights["base"], "structure": off})
    assert silent.nbest(silent.compile(text)) == c.nbest(c.compile(text)), "weight 0 is the engine without the model"
    hard = d.compile("ناخدا کَشتی را برد.")
    assert "kaSti" in d.phones(hard)


def test_the_lexicon_comes_from_the_same_data_directory(tmp_path):
    shutil.copytree(DATA, tmp_path / "data")
    shard = tmp_path / "data" / "cc0.tsv"
    shard.write_text("\n".join(line for line in shard.read_text("utf-8").splitlines() if not line.startswith("کامپیوتر\t")), "utf-8")
    assert Compiler.load(tmp_path / "data", shards=["cc0"]).compile("کامپیوتر").words[0].readings != Compiler.load(shards=["cc0"]).compile("کامپیوتر").words[0].readings


def _dump(c, text):
    """Everything the engine decides, with the probabilities at full precision."""
    return [(w.text, w.reading.phones if w.reading else "", repr(w.p), w.ezafe, repr(w.ezafe_p)) for w in c.compile(text).words]


def test_the_weights_of_the_model_come_from_its_meta(c):
    base = c.weights["base"]
    assert base.with_model({}) == base                                       # nothing in meta.json, nothing changes
    k = {"w_engine": 0.9, "w_model": 0.5, "w_link": 1.5, "bias": -0.2}
    w = base.with_model({"ezafe_combiner": k, "reading_weight": 1.0})
    evidence = {"linear": 1.3, "grammar": -0.4}
    assert w.reading["structure"] == 1.0
    assert w.link(evidence | {"structure": 2.0, "tree": 1.0}) == pytest.approx(0.9 * base.link(evidence) + 0.5 * 2.0 + 1.5 - 0.2)


def test_a_model_without_weights_changes_nothing(c):
    """While nothing gives the model a weight, its evidence leaves every decision bit for bit as it was."""
    base = c.weights["base"]
    assert not base.reading.get("structure") and not base.ezafe.get("structure") and not base.ezafe.get("tree")
    silent = Compiler(c.lexicon, c.grammar, c.linear, c.collocation, Stub(), {"base": base, "structure": base})
    for text in ("علی سوار کشتی شد.", "مدیر فروش شرکت آمد و رفت.", "او کتاب فروش است؛ مردم از خستگی مردند."):
        assert _dump(silent, text) == _dump(c, text)


def test_an_empty_structure_means_no_model(tmp_path, monkeypatch):
    """The tools that fit the engine without the model must get it so, whatever is installed."""
    (tmp_path / "structure.onnx").write_bytes(b"not a model")
    monkeypatch.setenv("PVE_STRUCTURE", str(tmp_path))
    assert Compiler.load(structure="").structure is None
