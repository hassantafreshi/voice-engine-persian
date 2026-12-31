"""Post-lexical phonology: how the decided words sound beside each other.

The IR keeps what was decided (`Word.phones`); this pass derives what is SAID from it and never changes a decision.
`surface(sentence, style)` returns one string of phones per word of the sentence, "" for what is silent.

Rules, in order: a word that leans on the one before («حجت الاسلام») drops its glottal stop; the clitic «و» leans on the word before it; the ezafe takes its form (-e, -ye); a hiatus between
an ezafe or a clitic and a vowel is bridged; a doubled consonant is only doubled before a vowel (haqq-e man, but
haq dArad, mohemtarin); «ن» before «ب» or «پ» is said m. With `Style.colloquial` the Tehrani reductions
of data/colloquial.tsv come before all this. Each rule can be switched off.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ..ir import Break, Ezafe, Kind, Sentence, Word
from ..phonemes import CONSONANTS, VOWELS, ezafe_form
from .pairs import PAIR
from .view import SILENT, is_finite

DATA = Path(__file__).resolve().parents[1] / "data"


_DOUBLED = re.compile(f"([{CONSONANTS}])\\1(?![{VOWELS}])")            # a doubled consonant with no vowel after it


@dataclass(frozen=True, slots=True)
class Style:
    """How the voice speaks. The defaults are the careful standard of a news reader."""
    colloquial: bool = False
    link_o: str = "pairs"        # «و» as -o: "never", "pairs" (زن و مرد, between two like words without a pause; رفت و آمد, a fixed pair), "always"
    assimilate: bool = True      # Sanbe -> Sambe
    drop_initial_glottal: bool = False   # keep "?" for a voice that has the phone


PLAIN = Style()


@lru_cache(maxsize=4)
def _colloquial(path: Path) -> tuple[dict[str, str], list[tuple[str, str, str]]]:
    """(word -> phones, [(which words, ending, ending said)])"""
    words: dict[str, str] = {}
    endings: list[tuple[str, str, str]] = []
    for line in path.read_text("utf-8").splitlines():
        if not line or line[0] == "#":
            continue
        kind, a, b = line.split("\t")[:3]
        if kind == "word":
            words[a] = b
        else:
            endings.append((kind, a, b))
    return words, endings


def surface(sentence: Sentence, style: Style = PLAIN, data: Path = DATA) -> list[str]:
    words = sentence.words
    out = [w.reading.phones if w.reading else "" for w in words]
    spoken = [i for i, w in enumerate(words) if out[i] and w.kind not in SILENT]
    if style.colloquial:
        lexical, endings = _colloquial(data / "colloquial.tsv")
        for i in spoken:
            out[i] = _reduce(words[i], out[i], lexical, endings)
    for n, i in enumerate(spoken):
        w = words[i]
        before = words[spoken[n - 1]] if n else None
        after = words[spoken[n + 1]] if n + 1 < len(spoken) else None
        if w.norm == "و" and _leans(w, before, after, style):
            last = out[spoken[n - 1]][-1:] if n else ""
            out[i] = "yo" if last == "i" else "vo" if last in VOWELS and last else "o"       # si-yo do, mA-vo to, zan-o mard
        if w.ezafe is not Ezafe.NONE:
            out[i] += ezafe_form(out[i])
        if before is not None and before.brk is Break.NONE and w.reading is not None and w.reading.feats.get("Liaison") and out[spoken[n - 1]][-1:] not in VOWELS:
            out[i] = out[i].removeprefix("?")                              # hojjat oleslAm; after a vowel it stays
    for n, i in enumerate(spoken):
        sound = out[spoken[n + 1]][:1] if n + 1 < len(spoken) and words[i].brk is Break.NONE else ""
        linked = sound != "" and sound in VOWELS                         # haqq o hoquq
        out[i] = _DOUBLED.sub(r"\1", out[i] + "a" * linked).removesuffix("a" * linked)
    if style.assimilate:
        for i in spoken:
            out[i] = out[i].replace("nb", "mb").replace("np", "mp")
    if style.drop_initial_glottal:
        for i in spoken:
            if out[i][:1] == "?" and out[i][1:2] in VOWELS:
                out[i] = out[i][1:]
    return out


def _leans(w: Word, before: Word | None, after: Word | None, style: Style) -> bool:
    """«زن و مرد» zan-o mard. In a number the verbaliser has already said so."""
    if w.reading is not None and w.reading.phones in ("o", "?o"):
        return True
    if style.link_o == "never" or before is None or after is None or before.brk is not Break.NONE or before.reading is None or after.reading is None:
        return False
    if style.link_o == "always" or style.colloquial or w.reading is not None and PAIR in w.reading.feats:
        return True
    a, b = before.reading, after.reading
    short = len(before.norm) <= 5 and len(after.norm) <= 5
    return short and a.pos == b.pos and a.pos in ("NOUN", "ADJ", "NUM", "PRON") and not is_finite(a) and before.ezafe is Ezafe.NONE and after.ezafe is Ezafe.NONE


def _reduce(w: Word, phones: str, lexical: dict[str, str], endings: list[tuple[str, str, str]]) -> str:
    r = w.reading
    if r is None or r.hard or w.kind is not Kind.WORD or r.register == "colloquial":
        return phones
    if w.norm in lexical:
        return lexical[w.norm]
    for kind, a, b in endings:
        fits = kind == "any" or kind == "verb" and is_finite(r) and r.pos == "VERB" or kind == "noun" and r.pos == "NOUN"
        if fits and phones.endswith(a) and len(phones) > len(a) + 1:
            return phones[: len(phones) - len(a)] + b
    return phones
