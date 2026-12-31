"""Persons with names of other languages: which words are first names, which are family names, who is known by both.

The lexicon reads word by word: «جف» can be jaff or jef, «بیل» is a spade or Bill. Beside the other half of a name it is clear, so a
pass that sees the sentence asks here (`pve.passes.names`). The table is data/people.tsv, its head says how it is written.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
NAME, WORD, KNOWN = "", "s", "p"         # a name only / an ordinary word as well / a name only in the names of known persons


@dataclass(slots=True, frozen=True)
class First:
    kind: str
    phones: str = ""                     # "" where the lexicon says it by itself
    known: dict[str, str] = field(default_factory=dict)      # family names of known persons -> phones or ""


@dataclass(slots=True, frozen=True)
class People:
    firsts: dict[str, First]
    families: dict[str, str]             # family names of many persons -> phones or ""

    def first(self, word: str) -> First | None:
        """The word as a first name of another language."""
        return self.firsts.get(word)

    def person(self, first: str, second: str) -> tuple[str, str] | None:
        """The phones of both names of a known person, "" for what the lexicon says anyway; None: nobody known."""
        a = self.firsts.get(first)
        if a is None or second not in a.known:
            return None
        other, _, own = a.known[second].rpartition("+")          # «کیت:keyt», but «کیت ریچاردز» has "kit+"
        return other or a.phones, own or self.families.get(second, "")


def _names(cell: str) -> dict[str, str]:
    return {w: p for w, _, p in (x.partition(":") for x in cell.split())}


@lru_cache(maxsize=4)
def load(data: Path = DATA) -> People:
    firsts: dict[str, First] = {}
    families: dict[str, str] = {}
    path = data / "people.tsv"
    for line in path.read_text("utf-8").splitlines() if path.exists() else ():
        if not line or line[0] == "#":
            continue
        word, *cells = line.split("\t")
        if word == "*":
            families = _names(cells[0])
        else:
            kind, phones, known = [*cells, "", "", ""][:3]
            firsts[word] = First(kind, phones, _names(known))
    return People(firsts, families)
