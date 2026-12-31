"""The real voices. Runs only where their files are: PVE_MODELS=... pytest tests/test_synth_models.py
With PVE_VERIFIER (a phoneme recogniser, see pve.synth.listen) it also listens to what was said."""
import os

import numpy as np
import pytest

from pve.codegen.phones_speech import read_notation
from pve.compiler import Compiler
from pve.engine import Engine
from pve.models import Registry
from pve.synth import audio as dsp
from pve.synth.base import Phrase
from pve.synth.style import PRESETS, Prosody

VOICES = [v for v in ("mana", "parisa", "reza_ibrahim") if os.environ.get("PVE_MODELS") and Registry().ready(v)]
pytestmark = [pytest.mark.models, pytest.mark.skipif(not VOICES, reason="PVE_MODELS names no directory with voices")]
ear = pytest.mark.skipif(not os.environ.get("PVE_VERIFIER"), reason="PVE_VERIFIER names no recogniser")
TEXT = "علی سوار کشتی شد. خانه‌ی بزرگ ما نزدیک دریاست و هر روز صبح، پدرم زودتر از همه بیدار می‌شود. آیا شما هم می‌آیید؟"


@pytest.fixture(scope="module")
def engine():
    return Engine(Compiler.load(), Registry(), VOICES[0])


@pytest.mark.parametrize("voice", VOICES)
def test_say_stream_and_repeat_give_the_same_bytes(engine, voice):
    a = engine.say(TEXT, voice=voice)
    engine.cache.clear()
    chunks = list(engine.stream(TEXT, voice=voice))
    np.testing.assert_array_equal(np.concatenate([c.audio for c in chunks]), a.audio)
    assert len(chunks) >= 3 and chunks[0].last is False and chunks[-1].last
    assert np.abs(a.audio).max() <= dsp.CEILING + 1e-6
    assert dsp.loudness(a.audio) == pytest.approx(-18, abs=2)
    assert [w.text for w in a.words][:4] == ["علی", "سوار", "کشتی", "شد"]
    assert all(x.start < x.end <= y.start + 0.02 for x, y in zip(a.words, a.words[1:]))


@pytest.mark.parametrize("voice", VOICES)
@pytest.mark.parametrize("preset", PRESETS)
def test_styles(engine, voice, preset):
    text = "امروز هوای تهران آفتابی است."
    neutral, styled = engine.say(text, voice=voice), engine.say(text, voice=voice, style=preset)
    speed = PRESETS[preset].speed
    if abs(speed - 1) > 0.05:                                                   # by the last word: how much of its fading end is kept varies
        assert (styled.words[-1].start < neutral.words[-1].start) == (speed > 1)
    assert dsp.loudness(styled.audio) - dsp.loudness(neutral.audio) == pytest.approx(PRESETS[preset].energy, abs=1.5)


@pytest.mark.parametrize("voice", [v for v in VOICES if v != "reza_ibrahim"])
def test_questions_rise_and_pitch_obeys(engine, voice):
    from pve.synth.clone import pitch

    def end(s):                                                                 # the last part of the last vowel
        at = int((s.words[-1].end - 0.08) * 24000)
        return pitch(np.tile(s.audio[at - 2880 : at], 3))

    said, asked = (engine.say(f"?'u be xAn'e m'iravad {m}", voice=voice, notation=True) for m in ".?")
    assert end(asked) > 1.12 * end(said)
    low, high = (engine.say("sal'Am , h'Ale Som'A x'ub ?ast ?w", voice=voice, notation=True, style={"pitch": p}) for p in (-3, 1))
    assert 12 * np.log2(pitch(high.audio) / pitch(low.audio)) == pytest.approx(4, abs=1)


@pytest.mark.parametrize("voice", VOICES)
def test_a_long_text_starts_with_a_short_chunk(engine, voice):
    first = next(engine.stream((TEXT + " ") * 8, voice=voice))
    assert len(first.audio) / 24000 < 4


@pytest.mark.parametrize("voice", VOICES)
def test_nothing_is_too_long_or_too_short(engine, voice):
    assert engine.say("نه", voice=voice).seconds > 0.2
    words = " ".join(["ket'Ab-e x'ub"] * 40) + " ."                             # 80 words without a place to breathe
    assert engine.say(words, voice=voice, notation=True).seconds > 15


@pytest.mark.skipif(not {"mana", "reza_ibrahim"} <= set(VOICES) or bool(Registry().missing("s3gen-turbo-q4")), reason="the converter is not here")
def test_a_synthetic_voice_can_be_cloned(engine, tmp_path):
    """The clip is made by the engine itself: no person's voice is needed to test cloning."""
    clip = dsp.wav(engine.say(TEXT, voice="reza_ibrahim").audio)
    e = Engine(engine.compiler, Registry(clones=tmp_path), "mana")
    voice, _ = e.clone(clip, "synthetic", {"granted": True, "speaker": "none: the synthetic voice reza_ibrahim (CC0)", "statement": "made by the engine for this test"}, base="mana")
    said = e.say("علی سوار کشتی شد.", voice=voice.id)
    assert said.seconds > 1 and dsp.loudness(said.audio) == pytest.approx(-18, abs=3)
    e.delete_voice(voice.id)
    assert voice.id not in {v.id for v in e.voices()}


@ear
@pytest.mark.parametrize("voice", VOICES)
def test_the_listener_hears_what_was_asked(engine, voice):
    from pve.synth.listen import Listener
    e = Listener(os.environ["PVE_VERIFIER"].split(os.pathsep)[0])
    for phones, others in (("kaSti", ["koSti", "keSti"]), ("koSti", ["kaSti"]), ("mord", ["mard"]), ("gel", ["gol"]), ("gol", ["gel"]), ("malek", ["molk", "melk"])):
        line = read_notation(f"?'in kalam'e , {phones} , ?'ast .")[0]
        raw = engine.registry.backend(voice).render(Phrase(line.words), Prosody())
        words = [w.said for w in line.words]
        assert e.choose(e.hear(raw.audio, raw.rate), words, 2, [phones, *others])[0] == 0, phones
