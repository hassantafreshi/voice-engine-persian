"""From a decided utterance to what a voice is told: words with phones, ezafe, stress and breaks.

    lines(utterance)            one Line per sentence, from the IR
    read_notation("...")        the same from a line of phones written by hand
    write_notation(line)        and back

The notation is the phone alphabet of the engine with these marks: ' before the stressed vowel (left out: the last
vowel), -e or -ye for the ezafe, * before a word with emphasis, _ before a word without stress of its own (not needed for
the little words be, rA, va ...), and a separate "," for a pause. The last token says how the line ends:
"." "!" "?" (yes-no question, rises) "?w" (question with a question word, falls) "…" (the text goes on).

    ?'ali sav'Ar-e kaSt'i S'od .

Persian word stress (`stress`) follows from the grammar, not from the spelling: the last syllable of a noun, an
adjective, an adverb or an infinitive, with plural and degree endings counted in; the prefix of a verb (mi-, be-, na-,
bar-); the syllable before the personal ending when there is no prefix; the -e of the participle in a perfect; never
an ezafe, a possessive, a copula or an object clitic; the first syllable of a word that is called out and of a few
conjunctions.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..ir import Break, Ezafe, Reading, Sentence, Utterance, Word
from ..passes.postlex import Style, surface
from ..phonemes import VOWELS, ezafe_form, is_valid

STANDARD = Style()
DATA = Path(__file__).resolve().parents[1] / "data"
CONTOURS = ("statement", "yes-no question", "wh-question", "exclamation", "command", "open")


@dataclass(frozen=True, slots=True)
class Spoken:
    phones: str                      # as said, without the ezafe
    ezafe: str = ""                  # "" | "e" | "ye"
    stress: int = -1                 # place of the stressed vowel in `phones`; -1: the word leans on its neighbour
    brk: Break = Break.NONE          # after the word
    emphasis: bool = False
    text: str = ""
    sentence: int = 0
    word: int = 0                    # index in Sentence.words
    start: int = 0                   # place in the original text
    end: int = 0
    source: Word | None = field(default=None, compare=False, repr=False)      # for a voice that reads marked spelling

    @property
    def said(self) -> str:
        return self.phones + self.ezafe


@dataclass(frozen=True, slots=True)
class Line:
    words: tuple[Spoken, ...]
    contour: str = "statement"
    paragraph: bool = False          # the last sentence of a paragraph


# ------------------------------------------------------------------------------------------------ stress
_FIRST = {"اگر", "مگر", "اما", "ولی", "لیکن", "ولیکن", "بلکه", "البته", "آیا", "آری", "بله", "خیلی", "شاید", "زیرا", "یعنی", "اگرچه", "هرگز", "حتما", "حتماً", "باید", "نباید"}
_LEANING = {"را", "رو", "و", "که", "از", "به", "در", "با", "تا", "بر", "ز", "کز"}
_LEAN = {"rA", "ro", "va", "o", "vo", "yo", "ke", "?az", "be", "dar", "bA", "tA", "bar", "?ast", "ast", "?e", "e", "st"}      # written without a mark
_PERSON = {"1Sing": r"[?y]?a?m$", "2Sing": r"[?y]?i$|y$", "3Sing": r"[?y]?a?d$|\?ast$|st$|s$|(?<=[^aAeoiu])e$", "1Plur": r"[?y]?i?m$", "2Plur": r"[?y]?i?[dn]$",
           "3Plur": r"[?y]?a?nd?$"}
_OWNER = {"1Sing": r"[?y]?a?m[oe]?$", "2Sing": r"[?y]?[ae]?t[oe]?$", "3Sing": r"[?y]?[ae]?S[oe]?$", "1Plur": r"[?y]?[ea]?m[Au]n[oe]?$", "2Plur": r"[?y]?[ea]?t[Au]n[oe]?$",
          "3Plur": r"[?y]?[ea]?S[Au]n[oe]?$"}
_BE = {"1Sing": r"[?y]?a?m$", "2Sing": r"[?y]?i$", "3Sing": r"\?ast$|a?st$|a?s$|\?e$|ye$|e$", "1Plur": r"[?y]?im$", "2Plur": r"[?y]?i[dn]$", "3Plur": r"[?y]?a?nd?$"}


@lru_cache(maxsize=1)
def _preverbs() -> tuple[tuple[str, str, frozenset[str]], ...]:
    """(letters, phones, infinitives) of the preverbs, from the table the morphology uses."""
    rows = [x.split("\t") for x in (DATA / "preverbs.tsv").read_text("utf-8").splitlines() if x and x[0] != "#"]
    return tuple((let, ph, frozenset(let + x.split(":")[0] + "ن" for x in stems.split())) for let, ph, stems in (r[:3] for r in rows))


def _preverb(phones: str, lemma: str) -> str:
    return next((ph for let, ph, lemmas in _preverbs() if lemma in lemmas and phones.startswith(ph)), "") if lemma else ""


def _vowels(phones: str) -> list[int]:
    return [i for i, c in enumerate(phones) if c in VOWELS]


def _cut(phones: str, ending: str | None) -> str:
    """`phones` without the ending, unless nothing speakable would be left."""
    if ending and (m := re.search(ending, phones)) and any(c in VOWELS for c in phones[: m.start()]):
        return phones[: m.start()]
    return phones


def last_vowel(phones: str) -> int:
    v = _vowels(phones)
    return v[-1] if v else -1


def stress(phones: str, reading: Reading | None = None, norm: str = "", vocative: bool = False) -> int:
    """Place of the stressed vowel, -1 when the word has none of its own."""
    v = _vowels(phones)
    if not v:
        return -1
    if reading is None:
        return v[-1]
    f, pos = reading.feats, reading.pos
    if norm in _LEANING or phones in ("o", "vo", "yo") or phones in ("?ast", "ast", "?e", "e", "st") and pos in ("AUX", "VERB", ""):
        return -1
    if vocative or norm in _FIRST:
        return v[0]
    stem = _cut(phones, _OWNER.get(f.get("Clitic", ""))) if f.get("CliticRole", "").startswith(("Poss", "Obj")) else phones
    if pos in ("VERB", "AUX") and (f.get("VerbForm") == "Fin" or f.get("Mood")) or f.get("Polarity") == "Neg" and f.get("VerbForm"):
        return _verb(stem, f, len(_preverb(stem, reading.lemma)))
    if "Cop" in f.get("CliticRole", "") and stem == phones:
        stem = _cut(stem, _BE[f["Clitic"]])
    if f.get("Case") == "Acc":
        stem = _cut(stem, r"[ry]?o$")
    if f.get("Ye") and pos != "ADJ":                          # mard-i "a man"; in an adjective the ending is part of it
        stem = _cut(stem, r"[?y]?i$")
    return last_vowel(stem)


def _verb(stem: str, f: dict[str, str], preverb: int) -> int:
    first = _vowels(stem)[0]
    if f.get("Polarity") == "Neg":                            # n'araftam, barn'adASte: the negation wins over the preverb
        no = re.compile(r"n[aei]").search(stem, preverb)
        return no.start() + 1 if no else first
    if preverb:                                               # b'argaSt, for'u mirizad
        return last_vowel(stem[:preverb])
    if f.get("Aspect") == "Imp" or f.get("Mood") in ("Sub", "Imp"):                   # m'iravad, b'eravad, b'oro
        return first
    person = _PERSON.get(f.get("Person", "") + f.get("Number", ""))
    if f.get("Aspect") == "Perf":                             # raft'e?am, raft'e ast
        e = [m.start() for m in re.finditer(r"e(?=\?|$)", stem)]
        return e[-1] if e else last_vowel(_cut(stem, person))
    if f.get("Tense") == "Past" and person is _PERSON["3Sing"]:
        return last_vowel(stem)                               # xar'id: no ending
    return last_vowel(_cut(stem, person))                     # x'ordam, d'Arad


# ------------------------------------------------------------------------------------------------ from the IR
def _split(word: Word, said: str) -> tuple[str, str]:
    """(phones, ezafe) of what `surface` returned."""
    if word.ezafe is Ezafe.NONE:
        return said, ""
    for form in ("ye", "e"):
        if said.endswith(form) and len(said) > len(form) and ezafe_form(said[: -len(form)]) == form:
            return said[: -len(form)], form
    return said, ""


def contour(sentence: Sentence, grammar=None) -> str:
    if grammar is not None:
        from ..passes import prosody
        return prosody.contour(sentence, grammar)
    return {"?": "yes-no question", "؟": "yes-no question", "!": "exclamation", "": "open"}.get(sentence.terminal, "statement")


def lines(utterance: Utterance, style: Style = STANDARD, grammar=None) -> list[Line]:
    out: list[Line] = []
    for n, s in enumerate(utterance.sentences):
        words: list[Spoken] = []
        for i, (w, said) in enumerate(zip(s.words, surface(s, style))):
            if not said:
                if words and w.brk > words[-1].brk:           # a mark carries its break itself when no word did
                    words[-1] = replace(words[-1], brk=w.brk)
                continue
            phones, ezafe = _split(w, said)
            words.append(Spoken(phones, ezafe, stress(phones, w.reading, w.norm, w.deprel == "vocative"), w.brk, False, w.text, n, i, w.start, w.end, w))
        if words:
            words[-1] = replace(words[-1], brk=Break.MAJOR)
            later = utterance.sentences[n + 1].start if n + 1 < len(utterance.sentences) else s.end
            out.append(Line(tuple(words), contour(s, grammar), "\n" in utterance.text[s.end - 1 : later]))
    return out


# ------------------------------------------------------------------------------------------------ words a voice does not say as asked
def special(table: Mapping[str, Any], phones: str) -> Any | None:
    """The entry of a voice's table for this word: by its phones, else by its ending ("~aS": places count from the end)."""
    if (v := table.get(phones)) is not None:
        return v
    for n in (4, 3, 2):
        if len(phones) > n + 1 and (v := table.get("~" + phones[-n:])) is not None:
            return v
    return None


# ------------------------------------------------------------------------------------------------ by hand
_ENDS = {".": "statement", "!": "exclamation", "?": "yes-no question", "?w": "wh-question", "…": "open"}
_MARK = {v: k for k, v in _ENDS.items()} | {"command": "."}


def read_notation(text: str) -> list[Line]:
    out: list[Line] = []
    words: list[Spoken] = []

    def close(kind: str, paragraph: bool = False) -> None:
        if words:
            words[-1] = replace(words[-1], brk=Break.MAJOR)
            out.append(Line(tuple(words), kind, paragraph))
            words.clear()

    for row in text.split("\n"):
        for token in row.split():
            if token in _ENDS:
                close(_ENDS[token])
            elif token == ",":
                if words:
                    words[-1] = replace(words[-1], brk=Break.MINOR)
            else:
                words.append(replace(_word(token), sentence=len(out), word=len(words)))
        close("statement", True)
    return out


def _word(token: str) -> Spoken:
    body = token.removeprefix("*").removeprefix("_")
    ezafe = next((x for x in ("ye", "e") if body.endswith("-" + x)), "")
    if ezafe:
        body = body[: -len(ezafe) - 1]
    at = body.find("'")
    phones = body.replace("'", "")
    if not is_valid(phones):
        raise ValueError(f"{token!r} is not written in the phone alphabet (see pve.phonemes)")
    if at >= 0 and (body.count("'") > 1 or phones[at : at + 1] not in tuple(VOWELS)):
        raise ValueError(f"{token!r}: the stress mark stands once, directly before a vowel")
    return Spoken(phones, ezafe, at if at >= 0 else -1 if phones in _LEAN or token.startswith(("_", "*_")) else last_vowel(phones), emphasis=token[0] == "*", text=token)


def write_notation(ls: Sequence[Line]) -> str:
    rows = []
    for x in ls:
        words = []
        for w in x.words:
            p = w.phones if w.stress < 0 else w.phones[: w.stress] + "'" + w.phones[w.stress :]
            words.append("*" * w.emphasis + "_" * (w.stress < 0 and w.phones not in _LEAN) + p + ("-" + w.ezafe if w.ezafe else "") + (" ," if w.brk is Break.MINOR else ""))
        rows.append(" ".join(words) + " " + _MARK[x.contour])
    return "\n".join(rows)


__all__ = ["CONTOURS", "Line", "Spoken", "contour", "last_vowel", "lines", "read_notation", "special", "stress", "write_notation"]
