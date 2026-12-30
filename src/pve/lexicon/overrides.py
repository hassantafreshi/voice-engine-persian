"""Corrections of users and projects: the top layers of the symbol table.

One JSON object per line (empty lines and lines starting with # are skipped):

    {"word": "کشتی", "reading": "kaSti", "when": {"right": ["سوار"], "window": 3}, "scope": "global"}
    {"word": "زرلیو", "reading": "zarlio", "pos": "PROPN", "scope": "project:zarlio"}
    {"phrase": "ملک الموت", "reading": "malak olmowt", "scope": "user"}
    {"word": "مهر", "reading": "mohr", "ezafe": "e", "scope": "doc:42"}

scope   core < global = calibrated < project[:id] < user < doc[:id] < request; the higher scope wins, inside
        one scope an entry with a condition beats one without, then the later line wins.
when    left, right: words of which one must stand within `window` words (default 1) on that side;
        not_left, not_right: words that must not; left_pos, right_pos: a possible POS of the next word.
reading written in `phonemes.PHONES`, without ezafe. In a phrase, one reading per word, separated by spaces.
"""
from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from ..ir import Ezafe, Word
from ..phonemes import is_valid
from .spelling import ZWNJ, consistent, fold

RANK = {"core": 0, "global": 1, "calibrated": 1, "project": 2, "user": 3, "doc": 4, "request": 5}
_WHEN = {"left", "right", "not_left", "not_right", "left_pos", "right_pos", "window"}


class OverrideError(ValueError):
    """A line of an override file that cannot be used; the message names file and line."""


@dataclass(slots=True)
class Override:
    words: tuple[str, ...]                 # folded; more than one for a phrase
    readings: tuple[str, ...]
    scope: str = "user"
    when: dict = field(default_factory=dict)
    pos: str = ""
    ezafe: Ezafe | None = None             # of the last word
    source: str = ""
    order: int = 0

    @property
    def rank(self) -> tuple[int, int, int, int]:
        return RANK[self.scope.split(":")[0]], bool(self.when), len(self.words), self.order

    def matches(self, words: list[Word], i: int) -> bool:
        n = len(self.words)
        if i + n > len(words) or any(fold(words[i + k].norm) != self.words[k] for k in range(n)):
            return False
        window = int(self.when.get("window", 1))
        left = words[max(0, i - window) : i]
        right = words[i + n : i + n + window]
        for key, side in (("left", left), ("right", right)):
            if key in self.when and not _has(side, self.when[key]):
                return False
            if f"not_{key}" in self.when and _has(side, self.when[f"not_{key}"]):
                return False
        for key, near in (("left_pos", left[-1:]), ("right_pos", right[:1])):
            if key in self.when:
                want = _list(self.when[key])
                if not near or not any(p in want for r in near[0].live for p in (r.pos, *r.feats.get("AltPOS", "").split("|"))):
                    return False
        return True


def _list(x: str | list[str]) -> list[str]:
    return [x] if isinstance(x, str) else list(x)


def _has(side: list[Word], wanted: str | list[str]) -> bool:
    keys = [fold(w) for w in _list(wanted)]
    return any(f == k or f.startswith(k + ZWNJ) for w in side for f in (fold(w.norm),) for k in keys)


def parse(entry: dict, where: str = "override", order: int = 0) -> Override:
    def bad(why: str) -> OverrideError:
        return OverrideError(f"{where}: {why}")

    text = entry.get("phrase") or entry.get("word")
    reading = entry.get("reading")
    if not text or not reading:
        raise bad('needs "word" or "phrase", and "reading"')
    words = tuple(fold(w) for w in text.split())
    parts = reading.split()
    if len(parts) != len(words):
        parts = _regroup(words, [p for x in parts for p in x.split("-")])
        if not parts:
            raise bad(f'"{reading}" does not give one reading for each of the {len(words)} words of "{text}"')
    for p in parts:
        if not is_valid(p):
            raise bad(f'"{p}" is not written in the phoneme alphabet (pve.phonemes)')
    scope = entry.get("scope", "user")
    if scope.split(":")[0] not in RANK:
        raise bad(f'unknown scope "{scope}"')
    when = entry.get("when") or {}
    if unknown := set(when) - _WHEN:
        raise bad(f"unknown condition {sorted(unknown)}")
    ez = entry.get("ezafe", entry.get("ezafe_next"))
    if ez not in (None, "", "e", "ye"):
        raise bad('"ezafe" must be "", "e" or "ye"')
    return Override(words, tuple(parts), scope, when, entry.get("pos", ""), None if ez is None else Ezafe(ez),
                    entry.get("source", ""), order)


def _regroup(words: tuple[str, ...], parts: list[str]) -> list[str]:
    """"malak-ol-mowt" for two words: join the pieces so that each word gets a reading its letters allow."""
    if not words:
        return [] if parts else [""]
    for k in range(1, len(parts) - len(words) + 2):
        head = "".join(parts[:k])
        if consistent(words[0], head):
            if len(words) == 1:
                if k == len(parts):
                    return [head]
                continue
            rest = _regroup(words[1:], parts[k:])
            if rest:
                return [head, *rest]
    return []


class Overrides:
    """The entries that are active for a request, best first for each first word."""

    def __init__(self, entries: Iterable[Override] = ()):
        self.entries = list(entries)
        self._by_first: dict[str, list[Override]] = {}
        for o in self.entries:
            self._by_first.setdefault(o.words[0], []).append(o)
        for group in self._by_first.values():
            group.sort(key=lambda o: o.rank, reverse=True)
        # stems: an unconditional word also fixes its inflected forms («زرلیوها»)
        self.stems: dict[str, Override] = {}
        for first, group in self._by_first.items():
            plain = [o for o in group if not o.when and len(o.words) == 1]
            if plain:
                self.stems[first] = plain[0]

    def __bool__(self) -> bool:
        return bool(self.entries)

    @classmethod
    def load(cls, *paths: Path | str, scopes: Iterable[str] | None = None) -> Overrides:
        """`scopes`: the active ids, e.g. {"project:zarlio", "doc:42"}. A scope with an id that is not named is
        left out; scopes without an id are always active."""
        active = set(scopes or ())
        out: list[Override] = []
        for path in paths:
            for n, line in enumerate(Path(path).read_text("utf-8").splitlines(), 1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as e:
                    raise OverrideError(f"{path}:{n}: not JSON ({e.msg})") from None
                if "regex" in entry:                  # number classes: the text normaliser's business
                    continue
                o = parse(entry, f"{path}:{n}", len(out))
                if ":" not in o.scope or o.scope in active:
                    out.append(o)
        return cls(out)

    @classmethod
    def of(cls, entries: Iterable[dict]) -> Overrides:
        return cls(parse(e, f"override {i + 1}", i) for i, e in enumerate(entries))

    def __add__(self, other: Overrides) -> Overrides:
        merged = []
        for i, o in enumerate([*self.entries, *other.entries]):
            merged.append(Override(o.words, o.readings, o.scope, o.when, o.pos, o.ezafe, o.source, i))
        return Overrides(merged)

    def find(self, words: list[Word], i: int) -> Override | None:
        for o in self._by_first.get(fold(words[i].norm), ()):
            if o.matches(words, i):
                return o
        return None
