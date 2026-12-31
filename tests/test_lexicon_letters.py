"""The learned guesser, the table of Wikipedia titles beside it, and what the lexicon makes of them."""
import math
import random
import time

import pytest

from pve.lexicon import LetterGuesser, Lexicon, RuleGuesser
from pve.lexicon.lexicon import DATA
from pve.lexicon.pool import loose
from pve.lexicon.store import SHARDS, Shard
from pve.phonemes import is_valid

PUBLIC = ("own", "wiktionary", "cc0", "geonames")


@pytest.fixture(scope="module")
def rules() -> RuleGuesser:
    return RuleGuesser(DATA / "guess.tsv")


@pytest.fixture(scope="module")
def alone(rules) -> LetterGuesser:
    return LetterGuesser(DATA / "letters.onnx", rules)


@pytest.fixture(scope="module")
def lex() -> Lexicon:
    return Lexicon(shards=[*PUBLIC, "titles"])


def test_probabilities(alone):
    for word in ("مارتینزبرگ", "کتاب", "سلکت", "چامپیون", "نیم\u200cفاصله", "آ", "ب", "ژژژژ"):
        found = alone.guess(word, 40)
        assert found and all(is_valid(p) for p, _ in found) and found == sorted(found, key=lambda x: -x[1]), word
        assert 0 < sum(math.exp(s) for _, s in found) <= 1 + 1e-6


def test_score_agrees_with_guess(alone):
    """`guess` shares out what is left after the readings that no Persian syllables can make; `score` does not."""
    for word in ("مارتینزبرگ", "سلکت", "چامپیون"):
        found = alone.guess(word, 4)
        lost = [alone.score(word, p) - s for p, s in found]
        assert all(-2 < x <= 1e-3 and abs(x - lost[0]) < 0.05 for x in lost), (word, lost)
    assert alone.score("سلکت", "kabutar") is None


def test_words_it_cannot_read_go_to_the_rules(alone, rules):
    for word in ("abc", "سلامX", "ب" * 60):
        assert alone.guess(word, 3) == rules.guess(word, 3)
    assert LetterGuesser.load(DATA / "no_such_file.onnx", rules) is rules
    assert LetterGuesser.load(DATA / "own.tsv", rules) is rules


def test_the_title_has_most_of_the_say(tmp_path, rules, alone):
    path = tmp_path / "titles.tsv"
    path.write_bytes("سلکت\tselekt||0.9\n".encode())
    told = LetterGuesser(DATA / "letters.onnx", rules, Shard(path, SHARDS["titles"]))
    (first, chance), *_ = told.guess("سلکت")
    assert first == "selekt" and 0.7 < math.exp(chance) < 1
    assert told.score("سلکت", "selekt") > alone.score("سلکت", "selekt")
    assert told.guess("چامپیون") == alone.guess("چامپیون")


def test_titles_are_evidence_and_no_dictionary(lex):
    assert lex.titles is not None and all(s.info.kind != "guess" for s in lex.shards)
    line = (DATA / "titles.tsv").read_bytes().split(b"\n")
    known = [s for s in lex.shards if s.info.name != "geonames"]
    for raw in line[:-1:997]:
        word = raw.split(b"\t")[0].decode()
        assert word not in lex.curated and not any(s.get(word) for s in known), word
        assert not any(source.startswith("lex:titles") for r in lex.readings(word) for source in r.sources)


def test_the_titles_file_is_sorted_and_sound():
    before = b""
    for raw in (DATA / "titles.tsv").read_bytes().splitlines():
        word, *readings = raw.split(b"\t")
        assert before < word + b"\t" and readings
        before = word + b"\t"
        shares = [float(x.split(b"|")[2]) for x in readings]
        assert shares == sorted(shares, reverse=True) and 0 < sum(shares) < 1.02, word
        assert all(is_valid(x.split(b"|")[0].decode()) for x in readings), word


def test_without_the_titles_it_still_guesses():
    lex = Lexicon(shards=[])
    assert lex.titles is None and lex.readings("مارتینزبرگ")


@pytest.mark.parametrize("word, phones", [
    ("برسونم", "beresunam"), ("میمونیم", "mimunim"), ("بینمتون", "binametun"), ("رسوندیم", "resundim"), ("چرخوند", "Carxund"),
    ("منظورتون", "manzuretun"), ("دخترتون", "doxtaretun"), ("جلومون", "jelomun"), ("خستست", "xastast"), ("پسرمه", "pesarame"),
    ("اوهم", "?uham"), ("یک\u200cصدم", "yeksadom"), ("دوهزارم", "dohezArom"), ("سه\u200cهزارمین", "sehezAromin"),
    ("علی\u200cالخصوص", "?alalxosus"), ("فی\u200cالواقع", "filvAqe?"), ("حتی\u200cالمقدور", "hattalmaqdur"), ("دونم", "dunam"), ("نیوا", "nivA"),
    ("بیمهای", "bime?i"), ("بودجهای", "budje?i"), ("حادثهای", "hAdese?i"), ("کتابهای", "ketAbhA"), ("سالهای", "sAlhA"), ("بندهای", "bandhA"),
    ("خاطرهای", "xAtere?i"), ("مهیاست", "mohayyAst"),
])
def test_forms_are_derived_and_not_guessed(lex, word, phones):
    assert loose(lex.readings(word)[0].phones) == loose(phones)


@pytest.mark.parametrize("word, infinitive", [("کنه", "کردن"), ("بده", "دادن"), ("برم", "رفتن"), ("شه", "شدن"), ("بدم", "دادن"), ("بگم", "گفتن")])
def test_spoken_verb_forms_know_their_verb(lex, word, infinitive):
    assert next(r for r in lex.readings(word) if r.pos == "VERB").lemma == infinitive


def test_an_ordinary_word_leads_without_context(lex):
    for word, phones in (("هوو", "havu"), ("توتی", "toti"), ("شو", "So"), ("بهت", "behet"), ("ولش", "veleS")):
        first = lex.readings(word)[0]
        assert loose(first.phones) == loose(phones) and math.exp(first.scores["lex"]) > 0.6, word


def test_cost(alone):
    """Processor time: about a millisecond for a word, a few hundredths of a second to load."""
    rng = random.Random(5)
    words = ["".join(rng.choices("ابتجدرسلمنویکشفز", k=rng.randint(4, 10))) for _ in range(200)]
    alone.guess("سلکت")
    t = time.process_time()
    for w in words:
        alone.guess(w)
    assert (time.process_time() - t) / len(words) < 0.01
    t = time.process_time()
    LetterGuesser(DATA / "letters.onnx", alone.inner)
    assert time.process_time() - t < 0.3
