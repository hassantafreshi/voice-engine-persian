"""Manifest, downloads and the clone store, without the network and without models."""
import hashlib
import json
import logging

import numpy as np
import pytest

from pve.models import (
    DEFAULT_VOICE,
    DownloadError,
    ModelMissing,
    Registry,
    UnknownVoice,
)
from pve.synth import audio as dsp
from pve.synth.clone import (
    ClipError,
    CloneStore,
    ConsentError,
    Target,
    check_clip,
    check_consent,
    pitch,
)
from pve.synth.speaker import Speaker


def test_manifest_is_complete():
    r = Registry("/nowhere")
    assert r.voices[DEFAULT_VOICE].licence_status == "clean"
    assert set(r.voices) == {"mana", "parisa", "reza_ibrahim", "pokka"}
    for v in r.voices.values():
        assert v.attribution and v.licence and v.gender in ("female", "male") and v.licence_status in ("clean", "needs-confirmation")
        assert v.model in r.models
    for m in r.models.values():
        for f in m.files:
            assert f.url.startswith("https://huggingface.co/") and "/resolve/main/" not in f.url and len(f.sha256) == 64 and f.size > 0
            assert not f.path.startswith("/") and ".." not in f.path


def test_missing_files_name_the_command():
    with pytest.raises(ModelMissing, match="pve models fetch"):
        Registry("/nowhere").backend("mana")
    with pytest.raises(UnknownVoice, match="mana"):
        Registry("/nowhere").voice("amir")


@pytest.fixture
def shop(tmp_path):
    """A manifest with one small model that is served from a directory."""
    source = tmp_path / "far" / "m.onnx"
    source.parent.mkdir()
    source.write_bytes(b"weights" * 1000)
    d = {"models": {"m": {"files": [{"path": "a/m.onnx", "url": source.as_uri(), "size": 7000, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}], "licence": "MIT", "source": ""}},
         "voices": [{"id": "v", "name": "v", "gender": "male", "backend": "tiny-ava", "model": "m", "speaker": "v", "gain_db": 0, "licence": "MIT", "licence_status": "clean", "attribution": "x"}]}
    manifest = tmp_path / "voices.json"
    manifest.write_text(json.dumps(d))
    return Registry(tmp_path / "here", manifest), source


def test_fetch_verifies(shop, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    r, source = shop
    assert not r.ready("v")
    source.write_bytes(b"Weights" * 1000)                                     # same size, other content
    with pytest.raises(DownloadError):
        r.fetch()
    assert not r.ready("v") and not list((r.directory / "a").iterdir())       # nothing half-made stays
    source.write_bytes(b"weights" * 1000)
    r.fetch(["v"])
    assert r.ready("v") and r.check("m") == []
    (r.directory / "a" / "m.onnx").write_bytes(b"weightz" * 1000)
    assert r.ready("v") and r.check("m") == ["a/m.onnx"]


def test_the_licence_warning_comes_once(monkeypatch, caplog):
    r = Registry("/nowhere")
    monkeypatch.setattr(Registry, "_load", lambda self, v: object())
    with caplog.at_level(logging.WARNING):
        r.backend("mana")
        assert not caplog.records
        r.backend("parisa")
        r.forget("parisa")
        r.backend("parisa")
    assert len(caplog.records) == 1 and "confirmation" in caplog.text


# ------------------------------------------------------------------------------------------------ cloning
AGREED = {"granted": True, "speaker": "a test tone", "statement": "I agree"}


class FakeConverter:
    """The voice print of a tone is its pitch."""

    def analyse(self, x):
        n = max(1, len(x) * 25 // 24000)
        p = pitch(x)
        return Target(np.zeros((1, n), np.int64), np.array([[np.cos(p / 40), np.sin(p / 40)]], np.float32), np.zeros((1, n, 80), np.float32))

    def tokens(self, x):
        return self.analyse(x).tokens

    def speak(self, tokens, target):
        return voice_like(tokens.shape[1] / 25, 150)


def voice_like(seconds, hz):
    t = np.arange(int(seconds * 24000)) / 24000
    x = sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 12)) * 0.15 * (0.55 + 0.45 * np.sin(2 * np.pi * 1.7 * t))
    x[(t % 1.2) < 0.15] = 0
    return x.astype(np.float32)


def test_pitch():
    for hz in (90, 130, 210, 300):
        assert pitch(voice_like(2, hz)) == pytest.approx(hz, rel=0.03)
    assert pitch(np.zeros(48000, np.float32)) == 0 and pitch(np.random.default_rng(1).normal(0, 0.1, 48000).astype(np.float32)) == 0


@pytest.mark.parametrize("make,reason", [
    (lambda: dsp.wav(voice_like(2, 120)), "at least"),
    (lambda: dsp.wav(np.clip(voice_like(6, 120) * 9, -1, 1)), "clipped"),
    (lambda: dsp.wav(np.zeros(96000, np.float32)), "silent"),
    (lambda: dsp.wav(voice_like(6, 120) + np.random.default_rng(1).normal(0, 0.12, 144000).astype(np.float32)), "noise"),
    (lambda: dsp.wav(np.concatenate([voice_like(3, 110), voice_like(3, 230)])), "more than one"),
    (lambda: b"RIFFxxxxWAVE", "no audio"),
])
def test_bad_clips_are_refused_with_a_reason(make, reason):
    with pytest.raises(ClipError, match=reason):
        check_clip(make(), FakeConverter())


def test_good_clips():
    c = check_clip(dsp.wav(voice_like(7, 120)), FakeConverter())
    assert c.f0 == pytest.approx(120, rel=0.03) and not c.warnings and dsp.loudness(c.audio) == pytest.approx(-20, abs=0.3)
    assert check_clip(dsp.wav(voice_like(4.2, 120)), FakeConverter()).warnings
    assert "only one person" in check_clip(dsp.wav(voice_like(3.5, 120)), FakeConverter()).warnings[-1]
    assert len(check_clip(dsp.wav(voice_like(30, 120)), FakeConverter()).audio) <= 10 * 24000


@pytest.mark.parametrize("consent", [None, {}, {"granted": False, "basis": "CC0 recording"}, {"granted": "yes", "speaker": "a", "statement": "b"}, {"granted": True}, {"granted": True, "speaker": "a", "statement": " "}])
def test_no_consent_no_voice(consent):
    """Also a public-domain recording is no agreement of its speaker."""
    with pytest.raises(ConsentError):
        check_consent(consent)


@pytest.fixture
def store(tmp_path, monkeypatch):
    from test_synth_units import FakeVoice
    r = Registry(tmp_path)
    r._s3gen = FakeConverter()
    r._loaded |= {"mana": FakeVoice(), "reza_ibrahim": FakeVoice()}
    monkeypatch.setattr(Registry, "ready", lambda self, v: True)
    return CloneStore(r)


def test_a_voice_is_made_used_and_deleted(store):
    from pve.codegen.phones_speech import read_notation
    voice, advice = store.create(dsp.wav(voice_like(6, 120)), "آزمایش", AGREED)
    assert voice.base == "reza_ibrahim" and voice.gender == "male" and not advice     # the nearest in pitch
    assert store.create(dsp.wav(voice_like(6, 230)), "b", AGREED)[0].base == "mana"
    assert store.create(dsp.wav(voice_like(6, 120)), "c", AGREED, gender="female")[0].base == "mana"
    record = json.loads((store.folder / voice.id / "voice.json").read_text("utf-8"))
    assert record["consent"] == AGREED and record["created"] and len(record["clip_sha256"]) == 64
    assert (store.folder / voice.id).stat().st_mode & 0o077 == 0
    fresh = Registry(store.registry.directory)                                        # another process finds it
    assert fresh.voice(voice.id).name == "آزمایش"
    s = Speaker(voice.id, store.registry.backend(voice.id), voice.gain_db)
    assert s.say(read_notation("sal'Am .")).seconds > 0.1
    store.delete(voice.id)
    assert not (store.folder / voice.id).exists()
    with pytest.raises(UnknownVoice):
        store.registry.backend(voice.id)
    log = [json.loads(x) for x in (store.folder / "audit.jsonl").read_text("utf-8").splitlines()]
    assert [x["event"] for x in log] == ["create", "create", "create", "delete"] and {"at", "voice"} <= log[0].keys()


@pytest.mark.parametrize("name", ["mana", "../clones", "clone_", "clone_000000000000", ""])
def test_only_cloned_voices_can_be_deleted(store, name):
    with pytest.raises(UnknownVoice):
        store.delete(name)


def test_a_clone_whose_consent_is_gone_is_silent(store):
    voice, _ = store.create(dsp.wav(voice_like(6, 120)), "a", AGREED)
    path = store.folder / voice.id / "voice.json"
    path.write_text(json.dumps(json.loads(path.read_text("utf-8")) | {"consent": {"granted": False, "basis": "withdrawn"}}), "utf-8")
    assert voice.id not in store.registry.cloned()
    with pytest.raises(UnknownVoice):
        store.registry.backend(voice.id)
    store.delete(voice.id)


def test_a_native_voice_can_take_the_place_of_a_clone(store, monkeypatch):
    """The upgrade path: the same id, another backend in voice.json."""
    voice, _ = store.create(dsp.wav(voice_like(6, 120)), "a", AGREED)
    path = store.folder / voice.id / "voice.json"
    path.write_text(json.dumps(json.loads(path.read_text("utf-8")) | {"backend": "piper", "model": "piper-reza_ibrahim", "base": ""}), "utf-8")
    assert store.registry.needs(voice.id) == ["piper-reza_ibrahim"]
    with pytest.raises(ModelMissing):
        store.registry.backend(voice.id)                                              # it asks for that model now, not for the converter


