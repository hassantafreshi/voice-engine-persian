"""The sound side without any model file: signal steps, notation, stress, ids, styles, chunks, cache."""
import io
import threading
import wave
from pathlib import Path

import numpy as np
import pytest

from pve.codegen import phones_piper, phones_pokka, phones_tiny
from pve.codegen.phones_speech import (
    Line,
    Spoken,
    lines,
    read_notation,
    special,
    stress,
    write_notation,
)
from pve.compiler import Compiler
from pve.ir import Break, Reading
from pve.synth import audio as dsp
from pve.synth.base import Phrase, Raw
from pve.synth.check import Checked, doubts
from pve.synth.listen import fold, rivals
from pve.synth.speaker import Cache, Speaker, phrases, with_emphasis
from pve.synth.style import PRESETS, Limits, Prosody, Style


@pytest.fixture(scope="module")
def compiler():
    return Compiler.load()


def tone(seconds=1.0, hz=220.0, rate=24000, level=0.3):
    return (level * np.sin(2 * np.pi * hz * np.arange(int(seconds * rate)) / rate)).astype(np.float32)


NONE: dict = {}


def test_the_measuring_sentences_are_kept_apart(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools" / "synth"))
    import common
    assert len({*common.FRAMES, *common.ACCEPT, *common.HELD_OUT}) == len(common.FRAMES + common.ACCEPT + common.HELD_OUT)
    source = (Path(__file__).parents[1] / "tools" / "synth" / "calibrate.py").read_text("utf-8")
    deciding = source[source.index("def endings") : source.index("def report")]
    assert "HELD_OUT" not in deciding and {common.part(w) for w in ("dustaS", "pAyaS", "ketAbat", "mAdaram", "dastet")} <= {0, 1, 2}


# ------------------------------------------------------------------------------------------------ signal
@pytest.mark.parametrize("rate,to", [(22050, 24000), (24000, 16000), (24000, 8000), (24000, 44100), (24000, 48000)])
def test_resample_keeps_a_tone(rate, to):
    y = dsp.resample(tone(rate=rate, hz=1000), rate, to)
    want = tone(rate=to, hz=1000)[: len(y)]
    assert abs(len(y) - to) <= 1
    middle = slice(to // 10, -to // 10)
    assert np.abs(y[middle] - want[middle]).max() < 2e-3


def test_resample_stretch_moves_the_pitch():
    y = dsp.resample(tone(hz=1000), 24000, 24000, 2 ** (2 / 12))
    spectrum = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    assert spectrum.argmax() * 24000 / len(y) == pytest.approx(1000 / 2 ** (2 / 12), abs=2)
    assert len(y) == pytest.approx(24000 * 2 ** (2 / 12), abs=30)


def test_loudness_of_the_reference_tone():
    assert dsp.loudness(tone(4, 997, 48000, 1.0), 48000) == pytest.approx(-3.01, abs=0.05)
    assert dsp.loudness(np.zeros(48000, np.float32), 48000) == -70


def test_limiter_never_passes_the_ceiling_and_leaves_quiet_sound_alone():
    x = tone(level=0.2)
    assert dsp.limit(x) is x
    x[5000:5100] *= 9
    y = dsp.limit(x)
    assert np.abs(y).max() <= dsp.CEILING + 1e-6
    np.testing.assert_allclose(y[:4000], x[:4000], atol=1e-6)


def test_bounds_cut_silence():
    x = np.concatenate([np.zeros(12000, np.float32), tone(0.5), np.zeros(24000, np.float32)])
    a, b = dsp.bounds(x)
    assert 11000 <= a <= 12000 and 24000 <= b <= 24800
    assert dsp.bounds(np.zeros(100, np.float32)) == (0, 100)


@pytest.mark.parametrize("width,scale", [(1, 127), (2, 32767), (3, 8388607), (4, 2147483647)])
def test_read_wav_of_all_widths(width, scale):
    x = tone(0.1)
    ints = np.round(x.astype(np.float64) * scale).astype(np.int64)
    raw = (ints + 128).astype(np.uint8).tobytes() if width == 1 else b"".join(int(i).to_bytes(width, "little", signed=True) for i in ints)
    f = io.BytesIO()
    with wave.open(f, "wb") as w:
        w.setparams((1, width, 24000, 0, "NONE", ""))
        w.writeframes(raw)
    y, rate = dsp.read_wav(f.getvalue())
    assert rate == 24000
    np.testing.assert_allclose(y, x, atol=2 / scale)


@pytest.mark.parametrize("data", [b"", b"RIFF", b"RIFF\x00\x00\x00\x00WAVE", b"RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00" + b"\x00" * 16 + b"data\x04\x00\x00\x00abcd"])
def test_read_wav_refuses_rubbish(data):
    with pytest.raises(ValueError):
        dsp.read_wav(data)


def test_encode_pcm_is_the_same_in_pieces():
    x = tone()
    assert b"".join(dsp.encode_stream([x[:7000], x[7000:]], "pcm")) == dsp.pcm16(x) == dsp.encode(x, "wav")[44:]
    with pytest.raises(ValueError):
        dsp.encode(x, "flac")


# ------------------------------------------------------------------------------------------------ notation and stress
@pytest.mark.parametrize("text", ["?al'i sav'Ar-e kaSt'i S'od .", "?'AyA m'iravi ?", "k'ojA m'iravi ?w", "?'in , *ket'Ab , b'ud !", "xAn'e-ye m'A …"])
def test_notation_round_trip(text):
    assert write_notation(read_notation(text)) == text


@pytest.mark.parametrize("bad", ["kaS7i", "k'a't", "'kat", "سلام"])
def test_notation_refuses_what_is_not_phones(bad):
    with pytest.raises(ValueError):
        read_notation(bad)


@pytest.mark.parametrize("phones,feats,pos,want", [
    ("miravam", {"VerbForm": "Fin", "Mood": "Ind", "Aspect": "Imp", "Person": "1", "Number": "Sing"}, "VERB", 1),
    ("naraftam", {"VerbForm": "Fin", "Mood": "Ind", "Polarity": "Neg", "Tense": "Past", "Person": "1", "Number": "Sing"}, "VERB", 1),
    ("raftam", {"VerbForm": "Fin", "Mood": "Ind", "Tense": "Past", "Person": "1", "Number": "Sing"}, "VERB", 1),
    ("xarid", {"VerbForm": "Fin", "Mood": "Ind", "Tense": "Past", "Person": "3", "Number": "Sing"}, "VERB", 3),
    ("ketAbam", {"Clitic": "1Sing", "CliticRole": "Poss"}, "NOUN", 3),
    ("ketAbhA", {"Number": "Plur"}, "NOUN", 6),
])
def test_stress(phones, feats, pos, want):
    assert stress(phones, Reading(phones, pos, feats=feats)) == want


def test_lines_from_the_compiler(compiler):
    text = "علی سوار کشتی شد. آیا خانه‌ی ما را دیدی؟"
    a, b = lines(compiler.compile(text), grammar=compiler.grammar)
    assert [w.said for w in a.words] == ["?ali", "savAre", "keSti", "Sod"]
    assert (a.words[1].phones, a.words[1].ezafe) == ("savAr", "e")
    assert (a.contour, b.contour) == ("statement", "yes-no question")
    assert text[b.words[1].start : b.words[1].end] == "خانه‌ی" and b.words[1].ezafe == "ye"
    assert next(w for w in b.words if w.phones == "rA").stress == -1
    assert a.words[-1].brk is Break.MAJOR


# ------------------------------------------------------------------------------------------------ what a voice is given
def test_tiny_tokens():
    t = phones_tiny.tokens(read_notation("?al'i sav'Ar-e kaSt'i , S'od .")[0].words)
    assert t.symbols == ["<bos>", "a", "l", "i", "<sp>", "s", "a", "v", "ɑ", "r", "e", "<sp>", "k", "a", "ʃ", "t", "i", ",", "ʃ", "o", "d", ".", "<eos>"]
    assert t.stress == [0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0]


def test_tiny_variant_of_a_word_and_of_an_ending():
    table = {"kaSti": phones_tiny.Variant(((1, 2),), (2,)), "~aS": phones_tiny.Variant(None, (-2,))}
    t = phones_tiny.tokens(read_notation("kaSt'i ket'AbaS .")[0].words, ".", table)
    assert t.symbols == ["<bos>", "k", "a", "<sp>", "ʃ", "t", "i", "<sp>", "k", "e", "t", "ɑ", "b", "<sp>", "a", "ʃ", ".", "<eos>"]
    assert t.silent == [3, 13] and t.stress[2] == 2 and t.stress[6] == 0
    assert special(table, "yaS") is None                              # the ending needs a word before it
    v = phones_tiny.Variant(((1, 2),), (2,), ",", 1.5)
    assert phones_tiny.Variant.of(v.json()) == v


def test_piper_symbols():
    s = phones_piper.symbols(read_notation("xAn'e-ye boz'org , q'owm …")[0].words)
    assert "".join(s.symbols) == "xɑnˈeje bozˈorɡ, q1ˈoːm."
    assert not s.silent
    s = phones_piper.symbols(read_notation("ket'Ab x'ub ?ast .")[0].words)
    assert "".join(s.symbols) == "ketˈɑb, xˈub ʔˈast.".replace("ˈub", "ˈuːb")          # a comma that takes no time: no ezafe is wanted
    assert [s.symbols[i] for i in s.silent] == [","]
    f = phones_piper.Form(1, cut=(2,), seed=3)
    assert phones_piper.Form.of(f.json()) == f


def test_piper_ids_have_blanks():
    s = phones_piper.symbols(read_notation("b'A .")[0].words)
    table = {c: [i] for i, c in enumerate("_^$bɑˈ.")}
    ids, origin = phones_piper.ids(s, table)
    assert ids == [1, 0, 3, 0, 5, 0, 4, 0, 6, 0, 2]
    assert len(ids) == len(origin) and origin[0] == origin[1] == origin[-1] == -1


@pytest.mark.parametrize("text,want", [
    ("مرد پیر مرد.", "مردِ پیر مُرْد."),
    ("خانهٔ بزرگ ما", "خانه‌ی بزرگِ ما"),
    ("دانشجوی خوب", "دانشجوی خوب"),
])
def test_pokka_spelling(compiler, text, want):
    ls = lines(compiler.compile(text), grammar=compiler.grammar)
    got = phones_pokka.text(ls[0].words, "." if want.endswith(".") else ",")
    assert got.text.rstrip("،.") == want.rstrip(".")
    assert got.text[slice(*got.spans[0])] == want.split()[0]


def test_pokka_spells_phones_written_by_hand():
    assert phones_pokka.text(read_notation("xAn'e-ye boz'org ?ast .")[0].words).text == "خانه‌ی بُزُرگ اَست."


# ------------------------------------------------------------------------------------------------ style
def test_style_values():
    s = Style.of({"preset": "calm", "speed": 1.1, "pitch": 1})
    p = s.prosody()
    assert p.speed == pytest.approx(PRESETS["calm"].speed * 1.1) and p.pitch == pytest.approx(PRESETS["calm"].pitch + 1)
    assert Style.of("sad") == Style("sad") and Style.of(None) == Style() and Style.of({"style": "news"}) == Style("news")
    p = Style(speed=9, pitch=-50, energy=99).prosody(Limits(speed=(0.8, 1.2)))
    assert (p.speed, p.pitch, p.energy) == (1.2, -4.0, 6.0)


@pytest.mark.parametrize("bad", ["angry", {"speed": "fast"}, {"speed": 0}, {"speed": float("nan")}, {"tempo": 1}, {"speed": True}])
def test_style_refuses(bad):
    with pytest.raises(ValueError):
        Style.of(bad)


# ------------------------------------------------------------------------------------------------ chunks
class FakeVoice:
    """One beep per word, 0.1 s, with silence around the phrase."""
    kind, first, longest, limits = "fake", 4, 8, Limits()

    def __init__(self):
        self.said, self.threads = [], set()

    def key(self, phrase, forms=NONE):
        return " ".join(w.said for w in phrase.words) + phrase.mark + str(dict(forms))

    def forms(self, word):
        return [1, 2, 3]

    def render(self, phrase, p, forms=NONE):
        self.said.append([w.said for w in phrase.words])
        self.threads.add(threading.get_ident())
        n = len(phrase.words)
        x = np.concatenate([np.zeros(2205, np.float32), tone(0.1 * n, rate=22050), np.zeros(4410, np.float32)])
        return Raw(x, 22050, [(0.1 + 0.1 * i, 0.2 + 0.1 * i) for i in range(n)])


def _line(n, breaks=()):
    return Line(tuple(Spoken("bAb", stress=1, brk=Break.MINOR if i in breaks else Break.NONE, text=f"w{i}") for i in range(n)))


def test_cuts_only_at_breaks():
    sizes = lambda ls, first=4, longest=8: [len(p.words) for p in phrases(ls, first, longest)]
    assert sizes([_line(20)]) == [20]                                 # no break allowed: one piece, however long
    assert sizes([_line(20, (2, 9, 15))]) == [3, 7, 6, 4]
    assert sizes([_line(20, (6,))]) == [7, 13]                        # the first break after the wish
    assert sizes([_line(3), _line(8)]) == [3, 8]
    ps = phrases([_line(6, (2,))], 4, 8)
    assert [p.last for p in ps] == [False, True] and ps[0].mark == ","


def test_stream_and_say_give_the_same_sound_and_times():
    ls = [_line(20, (2, 9, 15)), _line(3)]
    streamed = list(Speaker("a", FakeVoice()).stream(ls))
    said = Speaker("a", FakeVoice()).say(ls)
    np.testing.assert_array_equal(np.concatenate([c.audio for c in streamed]), said.audio)
    assert [c.last for c in streamed] == [False, False, False, False, True]
    assert [w.text for w in said.words[:3]] == ["w0", "w1", "w2"]
    assert len(said.words) == 23 and all(a.end <= b.start + 1e-6 for a, b in zip(said.words, said.words[1:]))
    w = said.words[10]                                                 # the beep is where the time says
    assert np.abs(said.audio[int(w.start * 24000) + 200 : int(w.end * 24000) - 200]).max() > 0.2


def test_pauses_follow_the_style():
    ls = [_line(4), _line(4)]
    s = Speaker("a", FakeVoice())
    assert s.say(ls, Style(pause=2)).seconds - s.say(ls).seconds == pytest.approx(0.35, abs=0.01)


def test_the_first_chunk_does_not_wait_and_a_stopped_stream_stops():
    v = FakeVoice()
    it = Speaker("a", v).stream([_line(3) for _ in range(30)], ahead=2)
    next(it)
    it.close()
    assert len(v.said) <= 4


def test_cache_answers_and_forgets():
    v, cache = FakeVoice(), Cache(0.2)
    s = Speaker("a", v, cache=cache)
    s.say([_line(3)])
    s.say([_line(3)])
    assert len(v.said) == 1 and cache.hits == 1
    s.say([_line(3)], Style(energy=-3))
    assert len(v.said) == 2                                           # another style is another sound
    for n in range(4, 9):
        s.say([_line(n)])
    assert cache.size <= cache.limit
    s.say([_line(3)])
    assert len(v.said) == 8
    with pytest.raises(ValueError):
        cache._d[next(iter(cache._d))][0][0] = 1                      # a cached sound cannot be changed by a caller


def test_emphasis_by_place_and_by_text():
    ls = with_emphasis([_line(3), _line(3)], [4, "w0"])
    assert [[w.emphasis for w in x.words] for x in ls] == [[True, False, False], [True, True, False]]
    assert with_emphasis(ls, ()) == ls


# ------------------------------------------------------------------------------------------------ self-check
def test_rivals_and_fold():
    assert rivals("kaSti") == ["keSti", "koSti"]
    assert fold("?allow") == "alo"


class FakeEar:
    """Hears the rival until form 2 is used."""

    def hear(self, audio, rate):
        return len(audio)

    def scores(self, heard, candidates):
        return np.array([5.0 if heard % 2 else -5.0] + [0.0] * (len(candidates) - 1))


class Stubborn(FakeVoice):
    def render(self, phrase, p, forms=NONE):
        raw = super().render(phrase, p)
        self.said[-1] = dict(forms)
        n = len(raw.audio) // 2 * 2
        return Raw(raw.audio[: n - 1 if 2 in forms.values() else n], raw.rate, raw.spans)


def test_checked_voice_tries_other_forms_and_remembers():
    v = Stubborn()
    c = Checked(v, FakeEar())
    phrase = Phrase(read_notation("kaSt'i .")[0].words)
    assert [d.at for d in doubts(phrase)] == [0]
    c.render(phrase, Prosody())
    assert v.said == [{}, {0: 1}, {0: 2}] and c.last.verdict.tries == 3 and c.last.verdict.worst == 5
    c.render(phrase, Prosody())
    assert v.said[3:] == [{0: 2}]


def test_a_silent_comma_never_parts_an_ezafe():
    seam = {"~aS": phones_piper.Form(seam=",")}
    written = lambda text: "".join(phones_piper.symbols(read_notation(text)[0].words, ".", seam).symbols)
    assert "," in written("dustaS rA d'idam .") and "," not in written("?At'aS-e j'ang .")
