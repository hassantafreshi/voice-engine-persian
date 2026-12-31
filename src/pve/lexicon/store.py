"""Compiled dictionary shards: one sorted text file per licence, searched in place.

A line is  word TAB reading TAB reading ...   and a reading is  phones|pos|weight|register|sense|features ,
with empty fields at the end left out. "phones+ye" is a word that carries its written ezafe («برای»). Lines
are sorted by the bytes of the word, so a lookup is a binary search in the memory-mapped file: nothing
is parsed at start-up, the files diff well in git, and a shard is added or removed by its file alone.

`SHARDS` is in the order of trust in the notation and states origin and licence of each. Weights are
written per source and pooled at run time; no shard is computed with the help of another, so the engine
stays valid without any of them.
"""
from __future__ import annotations

import mmap
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True, slots=True)
class ShardInfo:
    name: str
    licence: str
    origin: str
    trust: float            # multiplies the weights written in the file
    kind: str               # "corpus" counts | "modern" | "classical" | "names" | "guess": no dictionary, evidence for the guesser
    default: bool = True
    credit: str = ""        # the attribution the licence asks for


SHARDS = {s.name: s for s in (
    ShardInfo("own", "project licence", "written by an AI model, reviewed by a second model, not by a native speaker", 1.0, "modern"),
    ShardInfo("wiktionary", "CC BY-SA 4.0", "English and Persian Wiktionary, IPA in English Wikipedia", 1.0, "modern",
              credit="Pronunciations from Wiktionary (en.wiktionary.org, fa.wiktionary.org) and Wikipedia (en.wikipedia.org), by their "
                     "contributors, CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Changed: converted to the engine's "
                     "phoneme alphabet and to today's Tehran standard, merged, filtered. This file is offered under the same licence."),
    ShardInfo("cc0", "CC0-1.0", "HomoRich-G2P-Persian (aligned and cleaned), Wikidata names", 1.0, "corpus"),
    ShardInfo("moein", "public domain by the owner's decision; the digital copy is labelled CC0 by its uploader",
              "Farhang-e Moein, vowel marks only", 1.0, "classical", False),
    ShardInfo("dehkhoda", "public domain by the owner's decision; the digital copy's licence label is unverified",
              "Loghatname-ye Dehkhoda, vowel marks only", 1.0, "classical", False),
    ShardInfo("geonames", "CC BY 4.0", "GeoNames, places in Iran", 1.0, "names",
              credit="Place names from GeoNames (https://www.geonames.org), CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). "
                     "Changed: readings derived from the romanised names."),
    ShardInfo("names", "project data", "name list of the project, machine-made romanisations", 1.0, "names", False),
    ShardInfo("titles", "CC BY-SA 4.0", "words in the titles of Persian Wikipedia, read by a model that saw the Latin spelling beside them; "
              "nobody has checked these readings", 1.0, "guess",
              credit="Made from the page titles and language links of Persian Wikipedia (fa.wikipedia.org), by its contributors, CC BY-SA 4.0 "
                     "(https://creativecommons.org/licenses/by-sa/4.0/). Changed: single words with a pronunciation worked out by a model. "
                     "This file is offered under the same licence."),
    ShardInfo("sokhan", "permission asserted by the owner", "Farhang-e Sokhan (no data yet)", 1.0, "modern", False),
    ShardInfo("aryanpour", "permission asserted by the owner", "Aryanpour (no data yet)", 1.0, "modern", False),
)}


@dataclass(slots=True)
class Entry:
    phones: str
    pos: str
    weight: float
    register: str
    sense: str
    ezafe: bool = False
    feats: dict[str, str] = field(default_factory=dict)


class Shard:
    """One sorted file. `get` costs about ten microseconds."""

    def __init__(self, path: Path, info: ShardInfo):
        self.info = info
        self.path = path
        with path.open("rb") as f:
            self._data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        ends = np.flatnonzero(np.frombuffer(self._data, dtype=np.uint8) == 10)
        self._ends = ends.astype(np.uint32)

    def __len__(self) -> int:
        return len(self._ends)

    def _find(self, key: bytes) -> bytes | None:
        data, ends = self._data, self._ends
        lo, hi = 0, len(ends)
        n = len(key)
        while lo < hi:
            mid = (lo + hi) >> 1
            start = int(ends[mid - 1]) + 1 if mid else 0
            head = data[start : start + n]
            if head < key:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(ends):
            return None
        start = int(ends[lo - 1]) + 1 if lo else 0
        if data[start : start + n] != key:
            return None
        return data[start + n : int(ends[lo])]

    def __contains__(self, word: str) -> bool:
        return self._find(word.encode() + b"\t") is not None

    def get(self, word: str) -> list[Entry]:
        line = self._find(word.encode() + b"\t")
        if line is None:
            return []
        return [parse_entry(x, self.info.trust) for x in line.decode().split("\t")]


def parse_entry(text: str, trust: float = 1.0) -> Entry:
    f = text.split("|")
    phones = f[0]
    ezafe = phones.endswith("+ye")
    if ezafe:
        phones = phones[:-3]
    reg = {"l": "literary", "c": "colloquial"}.get(f[3], "") if len(f) > 3 else ""
    return Entry(phones, f[1] if len(f) > 1 else "", float(f[2]) * trust if len(f) > 2 and f[2] else trust, reg,
                 f[4] if len(f) > 4 else "", ezafe, dict(x.split("=") for x in f[5].split(",")) if len(f) > 5 else {})


def open_shards(data: Path, enabled: set[str] | None) -> list[Shard]:
    """The shards that exist in `data`. `enabled` None means every one that is on by default."""
    if enabled and (unknown := enabled - SHARDS.keys()):
        raise ValueError(f"unknown shard {sorted(unknown)}; there are {', '.join(SHARDS)}")
    out = []
    for name, info in SHARDS.items():
        on = info.default if enabled is None else name in enabled
        path = data / f"{name}.tsv"
        if on and path.exists() and path.stat().st_size:
            out.append(Shard(path, info))
    return out
