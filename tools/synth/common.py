"""What the measuring tools share: the voices, the carrier sentences and the list of readings that a voice must tell apart.

    PVE_MODELS     directory of the voice models (see `pve models fetch`)
    PVE_VERIFIER   directory of a recogniser for pve.synth.listen; several, joined by ":", vote together
"""
from __future__ import annotations

import os
import random
import sys
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from pve.codegen.phones_speech import Line, Spoken, read_notation, stress
from pve.ir import Ezafe
from pve.synth.base import Phrase, Raw
from pve.synth.listen import Listener
from pve.synth.style import Prosody

# Three sets of sentences with nothing in common. calibrate.py decides with the first two; HELD_OUT decides nothing, ever.
# Each has the word before a full word or a pause and before «را», where the voices are at their weakest.
FRAMES = ("?al'i g'oft {} x'ub ?ast .", "?'in kalam'e , {} , ?'ast .", "k'asi {} rA nad'id .")      # for choosing a form
ACCEPT = ("m'an {} rA ?az ?ab'i d'idam .", "?'u g'oft , {} , va r'aft .")               # for keeping the choice or not
HELD_OUT = ("diS'ab {} rA be mehm'An neS'An d'Ad .", "be n'azar-e ?'u {} moh'em b'ud .")       # for reporting only
NEUTRAL = Prosody()


@dataclass(frozen=True)
class Item:
    spelling: str
    word: Spoken
    rivals: tuple[str, ...]             # the other readings of the spelling that differ in short vowels only
    weight: float                       # how often the reading is met, for the order


def phrase(frame: str, word: Spoken) -> tuple[Phrase, int]:
    line: Line = read_notation(frame.format("bAbA"))[0]
    at = next(i for i, w in enumerate(line.words) if w.phones == "bAbA")
    words = list(line.words)
    words[at] = replace(word, brk=words[at].brk)
    return Phrase(tuple(words), line.contour), at


WRITTEN = ("علی گفت {} خوب است.", "این کلمه، {}، است.")


def written(compiler, frame: str, item: Item) -> tuple[Phrase, int] | None:
    """The same from a text, for a voice that reads letters: the spelling, with the wanted reading chosen by force."""
    from pve.codegen.phones_speech import lines

    u = compiler.compile(frame.format(item.spelling))
    w = next((w for w in u.words if w.text == item.spelling), None)
    n = next((i for i, r in enumerate(w.readings) if r.phones == item.word.phones), None) if w else None
    if w is None or n is None:
        return None
    w.chosen, w.ezafe = n, Ezafe.NONE
    line = lines(u)[0]
    return Phrase(line.words, line.contour), next(i for i, x in enumerate(line.words) if x.source is w)


def _skeleton(p: str) -> str:
    return "".join("V" if c in "aeo" else c for c in p)


def homographs(limit: int = 0, least: float = 0.02) -> list[Item]:
    """Spellings with two readings that differ in one short vowel, from the engine's own lexicon, the frequent ones first."""
    from pve.lexicon import Lexicon

    lexicon = Lexicon()
    counts: dict[str, float] = {}
    data = Path(__file__).resolve().parents[2] / "src" / "pve" / "data"
    for name in ("cc0.tsv", "curated.tsv"):
        for row in (data / name).read_text("utf-8").splitlines():
            if row and row[0] != "#":
                key, *entries = row.split("\t")
                n = sum(float(x) for e in entries for x in e.split("|")[2:3] if x.replace(".", "", 1).isdigit())
                counts[key] = max(counts.get(key, 0.0), n if name == "cc0.tsv" else 1.0)
    out: list[Item] = []
    for spelling, n in counts.items():
        if len(spelling) < 2 or n < 2:
            continue
        rs = [r for r in lexicon.readings(spelling) if r.phones and np.exp(r.scores.get("lex", -9.0)) >= least]
        for r in rs:
            others = tuple(dict.fromkeys(o.phones for o in rs if o.phones != r.phones and _skeleton(o.phones) == _skeleton(r.phones)))
            if others:
                out.append(Item(spelling, Spoken(r.phones, stress=stress(r.phones, r, spelling), text=spelling), others, n * float(np.exp(r.scores.get("lex", -9.0)))))
    unique: dict[str, Item] = {}
    for x in sorted(out, key=lambda x: -x.weight):
        unique.setdefault(x.word.phones, x)
    items = list(unique.values())
    return items[:limit] if limit else items


def listeners() -> list[Listener]:
    paths = [p for p in os.environ.get("PVE_VERIFIER", "").split(":") if p]
    if not paths:
        raise SystemExit("PVE_VERIFIER names no recogniser (see pve/synth/listen.py)")
    return [Listener(p) for p in paths]


def judge(ears: Sequence[Listener], raw: Raw, ph: Phrase, at: int, readings: Sequence[str]) -> float:
    """Margin of readings[0] over the best of the others, mean of the recognisers; positive = said as asked."""
    words = [w.said for w in ph.words]
    total = np.zeros(len(readings))
    for e in ears:
        total += e.scores(e.hear(raw.audio, raw.rate), [[*words[:at], r, *words[at + 1 :]] for r in readings])
    total /= len(ears)
    return float(total[0] - total[1:].max())


def voice(name: str):
    from pve.models import Registry

    return Registry().backend(name)


def part(phones: str) -> int:
    """0 for choosing, 1 for keeping, 2 for reporting. It hangs on the word alone, so it survives a change of the lexicon."""
    return zlib.crc32(phones.encode()) % 3


def sample(items: Sequence[Item], n: int, seed: int = 7) -> list[Item]:
    return random.Random(seed).sample(list(items), min(n, len(items)))
