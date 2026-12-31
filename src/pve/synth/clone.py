"""Cloned voices: the sound of a person taken from a clip, laid over one of the engine's own voices.

A base voice says the phones; the converter (S3Gen of Chatterbox-Turbo, MIT) keeps what is said and exchanges who says
it. So the pronunciation is decided by the engine here too. It is a quality mode: about as long to compute as to listen
to on two threads, and the converted speech is less clear than the base voice.

    store = CloneStore(registry)
    voice = store.create(clip_bytes, name="...", consent={"speaker": "...", "statement": "...", "granted": True})
    store.delete(voice.id)

No voice is made without a consent record, which is kept beside the voice. The clip itself is not kept, only what the
converter derived from it. audit.jsonl gets a line when a voice is made, used or deleted; never the text that was said.

A voice directory holds voice.json and, for the converter, target.npz. voice.json names the backend: a native voice
that is trained for the same person later replaces "s3gen" there with its own backend and model, under the same id.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..codegen.phones_speech import Spoken, read_notation
from . import audio as dsp
from .base import Backend, Phrase, Raw, fixed_noise, session
from .graph import pin_noise
from .style import Prosody

if TYPE_CHECKING:
    from ..models import Registry, Voice

SHORTEST, ADVISED, LONGEST = 3.0, 5.0, 10.0      # seconds of speech; more than LONGEST is cut off: it only costs time
PROMPT = 4.0                                     # seconds of the clip that the converter hears again with every phrase
CLIPPED = 0.002                                  # share of samples at full scale
QUIETEST = -45.0                                 # LUFS
LEAST_SNR = 15.0                                 # dB between speech and the pauses in the clip
ONE_SPEAKER = 0.55                               # least cosine between the voice print of a part and the rest. On Common Voice clips long enough to
                                                 # tell, it refuses 2 of 21 with one speaker and finds 26 of 30 with two: a help, not a proof
SILENCE_TOKEN, TOKEN_RATE = 4299, 25
_ID = re.compile(r"clone_[0-9a-f]{12}")


class ClipError(ValueError):
    """The clip cannot be used; the message says what to record instead."""


class ConsentError(ValueError):
    """No voice is cloned without the recorded consent of its owner."""


@dataclass(frozen=True, slots=True)
class Target:
    """What the converter needs to know about a person."""
    tokens: np.ndarray                           # [1, n] speech tokens of the clip
    print: np.ndarray                            # voice print
    features: np.ndarray                         # mel spectrogram of the clip

    def save(self, path: Path) -> None:
        np.savez(path, tokens=self.tokens, print=self.print, features=self.features)

    @classmethod
    def load(cls, path: Path) -> Target:
        with np.load(path, allow_pickle=False) as z:
            return cls(z["tokens"], z["print"], z["features"])


class Converter:
    """S3Gen: 24 kHz speech -> tokens (25 per second), and tokens + a target -> 24 kHz speech in one step."""

    def __init__(self, folder: Path):
        self.folder, self._decoder, self._lock = Path(folder), None, threading.Lock()
        self.encoder = session(self.folder / "speech_encoder_q4.onnx")

    @property
    def decoder(self):
        with self._lock:
            if self._decoder is None:
                self._decoder = session(pin_noise((self.folder / "conditional_decoder_q4.onnx").read_bytes()), folder=self.folder)
            return self._decoder

    def analyse(self, x: np.ndarray) -> Target:
        _, tokens, voice, features = self.encoder.run(None, {"audio_values": x[None].astype(np.float32)})
        return Target(tokens.astype(np.int64), voice, features)

    def tokens(self, x: np.ndarray) -> np.ndarray:
        return self.analyse(x).tokens

    def speak(self, tokens: np.ndarray, target: Target) -> np.ndarray:
        """24 kHz speech of the target, 40 ms for every token."""
        d = self.decoder
        seq = np.concatenate([target.tokens, tokens, np.full((1, 3), SILENCE_TOKEN, np.int64)], 1)
        feed = {"speech_tokens": seq, "speaker_embeddings": target.print, "speaker_features": target.features}
        size = 9000 * seq.shape[1]                             # the vocoder draws nine numbers per sample
        for i in d.get_inputs():
            if i.name in ("noise", "uniform"):
                feed[i.name] = fixed_noise(1 << int(np.ceil(np.log2(size))), "normal" if i.name == "noise" else "uniform")
        x = d.run(None, feed)[0].reshape(-1).astype(np.float32)
        return x[: tokens.shape[1] * dsp.RATE // TOKEN_RATE + dsp.RATE // 10]


class Converted:
    """A backend like any other: the base voice speaks, the converter changes who it is."""
    kind = "s3gen"
    first, longest = 6, 18

    def __init__(self, base: Backend, converter: Converter, target: Target):
        self.base, self.converter, self.target, self.limits = base, converter, target, base.limits
        self.mark = hashlib.sha256(target.tokens.tobytes() + target.print.tobytes()).hexdigest()[:16]

    def key(self, phrase: Phrase, forms: Mapping[int, Any] = {}) -> str:
        return f"{self.mark}|{self.base.key(phrase, forms)}"

    def forms(self, word: Spoken):
        return self.base.forms(word)

    def render(self, phrase: Phrase, p: Prosody, forms: Mapping[int, Any] = {}) -> Raw:
        raw = self.base.render(phrase, p, forms)
        x = dsp.resample(raw.audio, raw.rate, dsp.RATE)
        return Raw(self.converter.speak(self.converter.tokens(x), self.target), dsp.RATE, raw.spans)


# ------------------------------------------------------------------------------------------------ the clip
@dataclass(frozen=True, slots=True)
class Clip:
    audio: np.ndarray                            # 24 kHz, trimmed
    f0: float                                    # median pitch in Hz
    warnings: tuple[str, ...] = ()


def pitch(x: np.ndarray, rate: int = dsp.RATE) -> float:
    """Median F0 of the voiced frames, by autocorrelation; 0 when nothing is voiced."""
    x = dsp.resample(x, rate, 8000)
    size, hop = 512, 160
    if len(x) < 2 * size:
        return 0.0
    f = np.lib.stride_tricks.sliding_window_view(x, size)[::hop].astype(np.float64)
    f = (f - f.mean(1, keepdims=True)) * np.hanning(size)
    level = (f**2).mean(1)
    window = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(size), 2 * size)) ** 2)[:size]
    r = np.fft.irfft(np.abs(np.fft.rfft(f, 2 * size, 1)) ** 2, axis=1)[:, :size] / np.maximum(window, 1e-3 * window[0])
    r /= np.maximum(r[:, :1], 1e-12)
    low, high = 8000 // 500, 8000 // 65
    part = r[:, low:high]
    best = part.max(1)
    first = (part >= 0.9 * best[:, None]).argmax(1)          # the shortest good period: not an octave below
    voiced = (best > 0.6) & (level > 0.05 * np.percentile(level, 95))
    return float(np.median(8000 / (low + first[voiced]))) if voiced.sum() >= 5 else 0.0


def _levels(x: np.ndarray, rate: int = dsp.RATE) -> np.ndarray:
    h = rate // 50
    n = len(x) // h
    return 10 * np.log10((x[: n * h].reshape(n, h).astype(np.float64) ** 2).mean(1) + 1e-12)


def check_clip(data: bytes, converter: Converter) -> Clip:
    """The usable part of a recording, or ClipError with what to do about it."""
    try:
        x, rate = dsp.decode(data)
    except ValueError as e:
        raise ClipError(str(e)) from None
    if len(x) and (np.abs(x) >= 0.999).mean() > CLIPPED:
        raise ClipError("the recording is overloaded (clipped): record again, further from the microphone")
    x = dsp.resample(x, rate, dsp.RATE)
    if len(x) < dsp.RATE // 2 or dsp.loudness(x) < QUIETEST:
        raise ClipError("the recording is silent or far too quiet")
    level = _levels(x)
    loud = float(np.percentile(level, 95))
    a, b = dsp.bounds(x, threshold_db=loud - 35, keep=0.1)
    x = x[a:b]
    level = _levels(x)
    speech = float((level > loud - 30).sum() / 50)
    if speech < SHORTEST:
        raise ClipError(f"only {speech:.1f} s of speech; at least {SHORTEST:.0f} s are needed, {ADVISED:.0f} to {LONGEST:.0f} s are better")
    if loud - float(np.percentile(level, 5)) < LEAST_SNR:
        raise ClipError("there is noise or music behind the voice: record in a quiet room")
    x = _cut(x, level, LONGEST)
    if (same := _one_speaker(x, converter)) is not None and same < ONE_SPEAKER:
        raise ClipError(f"there seems to be more than one speaker in the recording (likeness of its parts {same:.2f})")
    warnings: tuple[str, ...] = () if speech >= ADVISED else (f"{speech:.1f} s of speech work, {ADVISED:.0f} to {LONGEST:.0f} s give a closer likeness",)
    if same is None:
        warnings += ("too short to check that only one person speaks",)
    return Clip(x * np.float32(10 ** ((-20 - dsp.loudness(x)) / 20)), pitch(x), warnings)


def _cut(x: np.ndarray, level: np.ndarray, seconds: float) -> np.ndarray:
    """The first `seconds`, ending in the quietest place of the last second."""
    n = int(seconds * 50)
    if len(level) <= n:
        return x
    return dsp.fade(x[: (n - 50 + int(level[n - 50 : n].argmin())) * dsp.RATE // 50])


def _one_speaker(x: np.ndarray, converter: Converter, window: float = 1.6) -> float | None:
    """Least cosine between the voice print of a part and that of the rest; None: too little speech to tell (shorter parts mislead)."""
    size = int(window * dsp.RATE)
    speech = _levels(x)
    speech = x[: len(speech) * dsp.RATE // 50].reshape(len(speech), -1)[speech > np.percentile(speech, 95) - 25].reshape(-1)      # a pause has no voice print
    parts = [speech[i : i + size] for i in range(0, len(speech) - size + 1, size)]
    prints = []
    for p in parts:
        v = converter.analyse(p).print.reshape(-1).astype(np.float64)
        prints.append(v / np.linalg.norm(v))
    if len(prints) < 2:
        return None
    all_ = np.stack(prints)
    return float(min((all_[i] @ (r := np.delete(all_, i, 0).mean(0))) / np.linalg.norm(r) for i in range(len(prints))))


# ------------------------------------------------------------------------------------------------ the store
def check_consent(consent: Mapping | None) -> dict[str, Any]:
    if not isinstance(consent, Mapping) or consent.get("granted") is not True:
        raise ConsentError("consent.granted must be true: a voice is cloned only when its owner has agreed")
    for name in ("speaker", "statement"):
        if not isinstance(consent.get(name), str) or not consent[name].strip():
            raise ConsentError(f"consent.{name} is missing: who the speaker is, and the words of the agreement (or where it is kept)")
    keep = {k: str(v)[:2000] for k, v in consent.items() if isinstance(k, str) and k != "granted" and isinstance(v, (str, int, float))}
    return {"granted": True, **keep}


@dataclass(slots=True)
class CloneStore:
    registry: Registry
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def folder(self) -> Path:
        return self.registry.clones

    def create(self, clip: bytes, name: str, consent: Mapping | None, gender: str = "", base: str = "") -> tuple[Voice, tuple[str, ...]]:
        """(the new voice, advice about the clip). `base`: the voice underneath; default: the nearest in pitch of the
        same gender that is installed and has a clean licence."""
        agreed = check_consent(consent)
        name = name.strip()[:100]
        if not name:
            raise ClipError("the voice needs a name")
        if gender not in ("", "female", "male"):
            raise ClipError('gender must be "female" or "male", or left out')
        converter = self.registry.converter()
        found = check_clip(clip, converter)
        under = self.registry.voice(base) if base else self._base(found.f0, gender)
        if under.base:
            raise ClipError("a cloned voice cannot be the base of another one")
        backend = self.registry.backend(under.id)
        whole, short = converter.analyse(found.audio), converter.analyse(_cut(found.audio, _levels(found.audio), PROMPT))
        target = Target(short.tokens, whole.print, short.features)       # the print is of all the speech, the rest costs time
        gain = self._gain(Converted(backend, converter, target))
        voice_id = "clone_" + secrets.token_hex(6)
        record = {"id": voice_id, "name": name, "gender": gender or under.gender, "backend": "s3gen", "model": "s3gen-turbo-q4", "speaker": None, "base": under.id,
                  "gain_db": round(gain, 2), "f0": round(found.f0, 1), "licence": f"cloned with consent; base voice {under.licence}", "licence_status": under.licence_status,
                  "attribution": under.attribution, "note": "", "created": _now(), "clip_sha256": hashlib.sha256(clip).hexdigest(), "consent": agreed}
        with self._lock:
            self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            part = self.folder / f".{voice_id}.part"
            part.mkdir(mode=0o700)
            try:
                target.save(part / "target.npz")
                (part / "voice.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), "utf-8")
                part.rename(self.folder / voice_id)
            except BaseException:
                shutil.rmtree(part, ignore_errors=True)
                raise
        self.audit("create", voice_id, seconds=round(len(found.audio) / dsp.RATE, 1), base=under.id)
        return self.registry.voice(voice_id), found.warnings

    def delete(self, voice_id: str) -> None:
        """The voice and its consent record are gone; the audit line stays."""
        if not _ID.fullmatch(voice_id) or not (self.folder / voice_id).is_dir():
            from ..models import UnknownVoice
            raise UnknownVoice(f"there is no cloned voice {voice_id!r}")
        with self._lock:
            shutil.rmtree(self.folder / voice_id)
        self.registry.forget(voice_id)
        self.audit("delete", voice_id)

    def audit(self, event: str, voice_id: str, **facts: Any) -> None:
        line = json.dumps({"at": _now(), "event": event, "voice": voice_id, **facts}, ensure_ascii=False)
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self.folder / "audit.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, (line + "\n").encode())
        finally:
            os.close(fd)

    def _base(self, f0: float, gender: str) -> Voice:
        ready = [v for v in self.registry.voices.values() if v.f0 and v.backend != "pokka" and v.licence_status == "clean" and self.registry.ready(v.id)]
        same = [v for v in ready if v.gender == gender] or ready
        if not same:
            from ..models import ModelMissing
            raise ModelMissing("cloning needs a base voice: run `pve models fetch mana reza_ibrahim` first")
        return min(same, key=lambda v: abs(np.log(v.f0 / f0)) if f0 else 0.0)

    @staticmethod
    def _gain(voice: Converted) -> float:
        """Gain to -18 LUFS, from one sentence. It also proves that the voice can speak before it gets an id."""
        line = read_notation("sal'Am , ?'in yek jomle-ye kutAh barA-ye ?AzmAyeS-e sed'A ?ast .")[0]
        level = dsp.loudness(voice.render(Phrase(line.words), Prosody()).audio)
        if level < -45:
            raise ClipError("the converter made no usable voice of this recording; try another one")
        return min(12.0, -18.0 - level)


def read_clones(folder: Path) -> dict[str, Voice]:
    """The cloned voices that may speak. One whose record holds no consent (withdrawn, or never given) is not among them;
    it can still be deleted."""
    from ..models import Voice

    out: dict[str, Voice] = {}
    if folder.is_dir():
        for p in sorted(folder.glob("clone_*/voice.json")):
            try:
                d = json.loads(p.read_text("utf-8"))
                if d["consent"]["granted"] is not True:
                    continue
                out[d["id"]] = Voice(**{k: d[k] for k in Voice.__slots__ if k in d})
            except (OSError, ValueError, KeyError, TypeError):
                continue                             # deleted meanwhile, or not ours
    return out


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


__all__ = ["Clip", "ClipError", "CloneStore", "ConsentError", "Converted", "Converter", "Target", "check_clip", "check_consent", "pitch", "read_clones"]
