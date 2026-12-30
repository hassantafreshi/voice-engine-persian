"""The engine's voices as the harness needs them: an utterance in, sound out.

The words go to the voice exactly as the compiler decided them; nothing is chosen or repaired by a recogniser here.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable

import numpy as np

from pve.codegen.phones_speech import lines, write_notation
from pve.ir import Utterance

Say = Callable[[Utterance], tuple[np.ndarray, int]]


def notation(u: Utterance) -> str:
    return write_notation(lines(u))


def key(u: Utterance) -> str:
    """Two utterances with the same phones, stresses and pauses sound the same."""
    return hashlib.sha256(notation(u).encode()).hexdigest()[:24]


def voice(name: str) -> Say:
    from pve.models import Registry
    from pve.synth.speaker import Speaker
    r = Registry()
    speaker = Speaker(name, r.backend(name), r.voice(name).gain_db)

    def say(u: Utterance) -> tuple[np.ndarray, int]:
        s = speaker.say(lines(u))
        return s.audio, s.rate
    return say
