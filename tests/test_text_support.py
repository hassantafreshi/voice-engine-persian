"""How the tests of `pve.text` look at a parse. No tests here."""
from __future__ import annotations

from pve.ir import Break, Ezafe, Kind, Word
from pve.text import TextOptions, parse

SILENT = (Kind.PUNCT, Kind.SYMBOL)


def words(text: str, **options: object) -> list[Word]:
    return parse(text, options=TextOptions(**options)).words  # type: ignore[arg-type]


def read(text: str, **options: object) -> str:
    """The words that will be spoken, «،» where a pause falls between them."""
    spoken = [w for w in words(text, **options) if w.kind not in SILENT]
    out = [w.norm + ("،" if w.brk is Break.MINOR else "") for w in spoken[:-1]]
    return " ".join(out + [w.norm for w in spoken[-1:]])


def phones(text: str, **options: object) -> str:
    """The phones of the words that have a reading, with «-e» or «-ye» where the ezafe is known."""
    out = []
    for w in words(text, **options):
        if w.readings:
            link = "-" + w.ezafe_hard.value if w.ezafe_hard not in (None, Ezafe.NONE) else ""
            out.append(w.readings[0].phones + link)
    return " ".join(out)


def flags(text: str) -> set[str]:
    return {f for w in words(text) for f in w.flags}
