"""What every voice has in common: it is given a Phrase and a Prosody and returns sound with the place of each word.

A backend knows nothing about text, chunks, pauses, loudness or caching (that is `synth.speaker`), and gets phones,
never letters; the one voice that was trained on letters (Pokka) writes its own spelling from the phones.
"""
from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..codegen.phones_speech import Spoken
from .style import Limits, Prosody

VARIANTS = Path(__file__).resolve().parents[1] / "data" / "variants.json"


@dataclass(frozen=True, slots=True)
class Phrase:
    """A stretch of speech made in one go. Never cut where the IR says that no pause may be."""
    words: tuple[Spoken, ...]
    contour: str = "statement"       # of the sentence it belongs to
    last: bool = True                # the sentence ends here
    paragraph: bool = False          # and the paragraph too

    @property
    def mark(self) -> str:
        """The punctuation mark that tells a voice how the phrase ends."""
        if not self.last:
            return ","
        return {"yes-no question": "?", "wh-question": "?", "exclamation": "!"}.get(self.contour, ".")

    @property
    def rises(self) -> bool:
        """A yes-no question rises on its last vowel; one with a question word falls like a statement."""
        return self.last and self.contour == "yes-no question"


@dataclass(slots=True)
class Raw:
    audio: np.ndarray                # float32, mono, as the model made it
    rate: int
    spans: list[tuple[float, float]] # seconds, one pair per word of the phrase


class Backend(Protocol):
    limits: Limits
    kind: str
    first: int                       # words of the first chunk that still start fast enough
    longest: int                     # words of any chunk

    def key(self, phrase: Phrase, forms: Mapping[int, Any] = {}) -> str:
        """Everything about the phrase that changes the sound, but the prosody."""

    def forms(self, word: Spoken) -> Sequence[Any]:
        """Other ways to ask this voice for the same phones, for a word that it does not say as asked."""

    def render(self, phrase: Phrase, p: Prosody, forms: Mapping[int, Any] = {}) -> Raw:
        """`forms`: place of a word in the phrase -> one of its `forms`."""


class SynthesisError(RuntimeError):
    """The voice could not say the phrase completely. Never answered with half a sentence."""


def threads() -> int:
    """Threads per synthesis: $PVE_THREADS, else 2. More helps one request and hurts several at once."""
    try:
        return max(1, int(os.environ.get("PVE_THREADS", "2")))
    except ValueError:
        return 2


def session(model: bytes | Path, *, folder: Path | None = None, intra: int = 0):
    """`folder`: where the external weights of a graph given as bytes are."""
    import onnxruntime as ort  # type: ignore[import-untyped]

    o = ort.SessionOptions()
    o.intra_op_num_threads = intra or threads()
    o.inter_op_num_threads = 1
    o.log_severity_level = 3
    o.add_session_config_entry("session.intra_op.allow_spinning", "0")      # several requests share the cores
    if folder is not None:
        o.add_session_config_entry("session.model_external_initializers_file_folder_path", str(folder))
    return ort.InferenceSession(model if isinstance(model, bytes) else str(model), o, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=4)
def fixed_noise(size: int, kind: str = "normal") -> np.ndarray:
    """The same numbers in every process: the same request gives the same bytes."""
    rng = np.random.Generator(np.random.PCG64(470))
    x = rng.standard_normal(size, np.float32) if kind == "normal" else rng.random(size, np.float32)
    x.setflags(write=False)
    return x


def read_variants(voice: str, form: Any, path: Path = VARIANTS) -> dict[str, Any]:
    """The words and endings that this voice says as asked only in another form. Made by tools/synth/calibrate.py."""
    if not path.exists():
        return {}
    return {k: form.of(v) for k, v in json.loads(path.read_text("utf-8")).get(voice, {}).items()}


__all__ = ["VARIANTS", "Backend", "Phrase", "Raw", "SynthesisError", "fixed_noise", "read_variants", "session", "threads"]
