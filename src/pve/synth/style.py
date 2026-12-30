"""How a sentence is said: named presets, free parameters on top of them, and the limits of each voice.

The presets move speed, pitch, melody, pauses and brightness in the direction that was measured for them; they are
prosody, not acting: whether a listener hears "cheerful" was not tested. All values are clamped to the window in which
the voice kept its quality and its accuracy (`Limits`, measured with tools/synth/measure.py), so no request can ask
for noise.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace

SEMITONE = 0.057762265046662105          # ln(2) / 12


@dataclass(frozen=True, slots=True)
class Prosody:
    speed: float = 1.0                   # 1 = as the voice was recorded, larger = faster
    pitch: float = 0.0                   # semitones
    range: float = 1.0                   # size of the melody around its mean
    energy: float = 0.0                  # dB
    pause: float = 1.0                   # factor on every pause
    vowel: float = 1.0                   # length of stressed vowels
    final: float = 1.0                   # length of the last syllable
    tail: float = 0.0                    # semitones reached at the end of a sentence
    tilt: float = 0.0                    # dB above 2 kHz: brighter or softer
    rise: float = 7.0                    # semitones at the end of a yes-no question
    accent: float = 2.5                  # semitones on a word with emphasis


PRESETS: dict[str, Prosody] = {
    "neutral": Prosody(),
    "calm": Prosody(0.90, -0.7, 0.80, -2, 1.35, 1.05, 1.10, -0.5, -1.5),
    "cheerful": Prosody(1.08, 1.5, 1.35, 1, 0.85, 1.05, 1.00, 0.5, 1.0),
    "news": Prosody(1.05, -0.5, 1.10, 0, 1.00, 1.00, 0.95, -1.0, 1.0),
    "formal": Prosody(0.96, -0.3, 0.95, 0, 1.15, 1.00, 1.05, -0.5, 0.0),
    "sad": Prosody(0.84, -1.5, 0.60, -3, 1.40, 1.10, 1.15, -1.0, -3.0),
    "excited": Prosody(1.10, 1.8, 1.40, 2, 0.75, 1.08, 1.00, 1.0, 2.0),          # softer than first tried: that cost 0.6 MOS
}


@dataclass(frozen=True, slots=True)
class Limits:
    """The safe window of a voice. A pair of equal numbers: the voice has no such control."""
    speed: tuple[float, float] = (0.8, 1.25)
    pitch: tuple[float, float] = (-4.0, 2.0)
    range: tuple[float, float] = (0.4, 1.6)
    energy: tuple[float, float] = (-12.0, 6.0)
    pause: tuple[float, float] = (0.3, 3.0)

    def clamp(self, p: Prosody) -> Prosody:
        return replace(p, **{f.name: min(max(getattr(p, f.name), low), high) for f in fields(self) for low, high in (getattr(self, f.name),)})


@dataclass(frozen=True, slots=True)
class Style:
    """What a request asks for. `speed`, `range` and `pause` multiply the preset, `pitch` and `energy` are added to it."""
    preset: str = "neutral"
    speed: float = 1.0
    pitch: float = 0.0
    range: float = 1.0
    energy: float = 0.0
    pause: float = 1.0

    def __post_init__(self) -> None:
        if self.preset not in PRESETS:
            raise ValueError(f"unknown style {self.preset!r}; the styles are {', '.join(PRESETS)}")
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name != "preset" and (isinstance(v, bool) or not isinstance(v, (int, float)) or not abs(v) < 1e3):
                raise ValueError(f"{f.name} must be a number")
            if f.name in ("speed", "range", "pause") and v <= 0:
                raise ValueError(f"{f.name} must be larger than 0")

    @classmethod
    def of(cls, value: Style | str | Mapping | None) -> Style:
        """A style, the name of a preset, or a mapping with any of the fields ("style" is read as "preset")."""
        if value is None:
            return cls()
        if isinstance(value, Style):
            return value
        if isinstance(value, str):
            return cls(preset=value)
        known = {f.name for f in fields(cls)}
        given = {("preset" if k == "style" else k): v for k, v in value.items()}
        if unknown := given.keys() - known:
            raise ValueError(f"unknown style parameter {sorted(unknown)[0]!r}; known: {', '.join(sorted(known))}")
        return cls(**given)

    def prosody(self, limits: Limits = Limits()) -> Prosody:
        p = PRESETS[self.preset]
        return limits.clamp(replace(p, speed=p.speed * self.speed, pitch=p.pitch + self.pitch, range=p.range * self.range, energy=p.energy + self.energy, pause=p.pause * self.pause))

    def json(self) -> dict:
        return asdict(self)


__all__ = ["PRESETS", "SEMITONE", "Limits", "Prosody", "Style"]
