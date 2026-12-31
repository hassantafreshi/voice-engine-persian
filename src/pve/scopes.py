"""Corrections that count only for one project or one document: the scopes with an id of `lexicon.overrides`."""
from __future__ import annotations

import json
from collections.abc import Collection, Iterable
from pathlib import Path

from .lexicon import Overrides
from .lexicon.overrides import RANK


def check_scopes(scopes: Iterable[str]) -> frozenset[str]:
    """{"project:NAME", "doc:42"}. A scope without an id ("user") always counts and is not named."""
    out = frozenset([scopes] if isinstance(scopes, str) else scopes)
    for x in out:
        layer, colon, name = x.partition(":") if isinstance(x, str) else ("", "", "")
        if layer not in RANK or not colon or not name.strip():
            raise ValueError(f'{x!r} is no scope with an id; write for example "project:NAME" or "doc:42"')
    return out


def load_all(path: Path) -> Overrides:
    """Every entry of a file, also those whose scope nobody has named."""
    return Overrides.load(path, scopes=_ids(path)) if path.exists() else Overrides()


def active(everything: Overrides, scopes: Collection[str]) -> Overrides:
    """The entries that count when `scopes` are named."""
    return Overrides(o for o in everything.entries if ":" not in o.scope or o.scope in scopes)


def _ids(path: Path) -> set[str]:
    """A broken line is left to Overrides.load, which names it."""
    out = set()
    for line in path.read_text("utf-8").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and isinstance(scope := entry.get("scope"), str) and ":" in scope:
            out.add(scope)
    return out


__all__ = ["active", "check_scopes", "load_all"]
