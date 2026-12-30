"""Said against asked: which places differ, and in which class they are counted.

    text    what the compiler chose        against what the human said      errors of understanding
    voice   what the engine's clip says     against what the compiler chose  errors of the voice
    total   what the engine's clip says     against what the human said      what a listener would notice
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator

from candidates import CLASSES
from collect import Row
from measure import Said
from stats import Error, Place, Table, group, wilson

SURE = 2.0                                  # nats: the margin at which the instrument is right in 97 % of its answers
EZAFE_YES, EZAFE_NO = 0.5, -4.0             # log-odds that count as heard and as not heard: speakers swallow half of
                                            # the ezafes, so a missing one needs more evidence (set by run.py tune)
KINDS = ("choice", "single", "ezafe absent", "ezafe present")
STYLES = ("formal", "colloquial read", "colloquial spontaneous")


def differs(w: Said) -> tuple[str, bool, bool]:
    """(kind, decided, wrong) for the sound of a word."""
    if w.lost > 0.5:
        return ("choice" if w.choices > 1 else "single"), False, False
    if w.choices == 1:                      # the lexicon knows one way only: an alarm means that people say another
        return "single", True, w.open_margin >= SURE
    if w.open_margin >= SURE:
        return "choice", True, True
    if w.against:
        return "choice", w.against >= SURE, True
    return "choice", w.margin >= SURE, False


def differs_from(w: Said, sound: str) -> tuple[bool, bool]:
    """(decided, wrong) had the engine asked for this sound."""
    if w.lost > 0.5:
        return False, False
    if w.open_margin >= SURE:
        return True, w.open_best != sound
    if sound not in w.sounds:
        return False, True
    if w.kin[w.best] == w.kin[sound]:
        return w.margin >= SURE, False
    return -w.sounds[sound] >= SURE, True


def ezafe(w: Said, asked: bool) -> tuple[str, bool, bool] | None:
    if w.last or w.blind:
        return None
    return ("ezafe present" if asked else "ezafe absent"), ezafe_sure(w), (w.ezafe >= EZAFE_YES) != asked


def ezafe_sure(w: Said) -> bool:
    return w.lost <= 0.5 and not EZAFE_NO < w.ezafe < EZAFE_YES


def text_places(rows: Iterable[Row], voice: bool = False) -> Iterator[tuple[str, str, Place, Said, int]]:
    """(style, class, place, word, index) for a recording against what the compiler asked for. An ezafe that the
    spelling shows is no question of understanding; a `voice` has to say it all the same."""
    for n, r in enumerate(rows):
        if not r.fits:
            continue
        for i, w in enumerate(r.words):
            kind, decided, wrong = differs(w)
            yield r.segment.style, w.cls, Place(n, kind, decided, wrong), w, i
            if (voice or not w.written) and (e := ezafe(w, w.asked_ezafe)) is not None:
                kind, decided, wrong = e
                yield r.segment.style, "ezafe added" if w.asked_ezafe else "ezafe missing", Place(n, kind, decided, wrong), w, i


def pairs(spoken: list[Row], human: list[Row]) -> dict:
    """The engine's clip against the human's, both through the instrument: a check on the sum of the two causes, not
    corrected for anything. {style: {"every word: sound": {...}, "every word: ezafe": {...}}}"""
    count: dict = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for a, b in zip(spoken, human):
        if not (a.fits and b.fits):
            continue
        for x, y in zip(a.words, b.words):
            hx, hy = heard_sound(x), heard_sound(y)
            sure = differs(x)[1] and differs(y)[1]
            other = x.kin.get(hx, hx) != x.kin.get(hy, hy)
            looks = [(GROUPS[0], sure, other)]
            if not (x.last or x.blind):
                looks.append((GROUPS[1], ezafe_sure(x) and ezafe_sure(y), (x.ezafe >= EZAFE_YES) != (y.ezafe >= EZAFE_YES)))
            for g, decided, wrong in looks:
                for style in ("all", b.segment.style):
                    c = count[style][g]
                    c[0] += 1
                    c[1] += decided
                    c[2] += decided and wrong
    out: dict = {}
    for style, d in count.items():
        out[style] = {}
        for g, (n, k, w) in d.items():
            lo, hi = wilson(w, k)
            out[style][g] = {"n": n, "decided": k, "different": w, "raw": round(w / max(k, 1), 4), "raw interval": [round(lo, 4), round(hi, 4)]}
    return out


def heard_sound(w: Said) -> str:
    """The sound heard, whoever spoke."""
    return w.open_best if w.open_margin >= SURE else w.best


GROUPS = ("every word: sound", "every word: ezafe", "every word: sound or ezafe")
LINKS = ("ezafe missing", "ezafe added")
UNKNOWN = "word not in the dictionaries"    # a cut across the classes: its reading was derived or guessed


def tabulate(places: Iterable[tuple], errors: dict[str, Error], segments: int) -> dict:
    """{style or "all": {class or group: cell}}. The rates of `GROUPS` are per spoken word; "ezafe missing" is per word
    that was asked for without one, "ezafe added" per word asked for with one."""
    table = Table(errors, segments)
    rows = [(p[0], p[1], p[2], p[3].known) for p in places]
    out: dict = {}
    for style in ("all", *STYLES):
        by = group((c, p) for s, c, p, _ in rows if style in ("all", s))
        words = [p for c in CLASSES for p in by.get(c, ())]
        links = [p for c in LINKS for p in by.get(c, ())]
        if words:
            out[style] = {GROUPS[0]: table.cell(words), GROUPS[1]: table.cell(links, words), GROUPS[2]: table.cell([*words, *links], words)}
            out[style] |= {c: table.cell(by.get(c, ())) for c in (*CLASSES, *LINKS)}
            out[style][UNKNOWN] = table.cell([p for s, c, p, known in rows if not known and c in CLASSES and style in ("all", s)])
    return out


def reductions(rows: Iterable[Row]) -> dict:
    """How often people say a word shorter than it is written: {style: {reduction: {"n", "raw"}}}, where the
    instrument is sure."""
    count: dict = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in rows:
        if r.fits:
            for w in r.words:
                if w.forms and w.form_margin >= SURE and w.lost <= 0.5:
                    for style in ("all", r.segment.style):
                        for f in w.forms:
                            count[style][f][1] += w.form in (f, "")
                            count[style][f][0] += w.form == f
    return {s: {f: {"n": n, "raw": round(k / max(n, 1), 4)} for f, (k, n) in d.items()} for s, d in count.items()}
