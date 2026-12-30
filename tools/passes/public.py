"""What the published tables may be made from.

The repository is public. Three shards of the lexicon stay on the machines of the project (their digital copies have
unverified licences, or they come from a private project). Everything in src/pve/data that is TRAINED is trained
without them: the candidates, their frequencies and the glosses that a tool sees are those of the public lexicon.
"""
from __future__ import annotations

LOCAL_ONLY = frozenset({"moein", "dehkhoda", "names"})


def public_shards() -> list[str]:
    from pve.lexicon.store import SHARDS
    return [n for n, s in SHARDS.items() if s.default and n not in LOCAL_ONLY]


def public_lexicon():
    from pve.lexicon import Lexicon
    return Lexicon(shards=public_shards())
