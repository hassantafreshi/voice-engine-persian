"""Phrase breaks and the melody of a sentence.

`annotate` sets `Word.brk` after the search has decided: marks that the writer typed have set theirs already, the
rest comes from the syntax and from the length of a phrase. No break is ever put inside an ezafe chain, between a
light verb and its word, after a preposition or a determiner, or between a numeral and what it counts.
`contour` names the melody; `Phrase`s are what a voice without phoneme-level control can be given.
"""
from __future__ import annotations

from ..ir import Break, Ezafe, Sentence
from .grammar import Grammar
from .pairs import PAIR
from .view import Token, View, tag_of

LONGEST = 11             # spoken words in one breath
MODAL = frozenset(["خواستن", "توانستن", "بایستن", "شایستن"])
SHORTEST = 3             # a break leaves at least so many words on each side


def _tag(t: Token) -> str:
    r = t.word.reading
    return tag_of(r) if r else t.cls[:1]


def tight(t: Token, n: Token, grammar: Grammar) -> bool:
    """No pause may fall between these two words."""
    if t.word.ezafe is not Ezafe.NONE or (t.word.start, t.word.end) == (n.word.start, n.word.end):
        return True
    if n.form == "و" and n.word.reading is not None and PAIR in n.word.reading.feats:      # «رفت و آمد»
        return True
    a, b = _tag(t), _tag(n)
    if a in "PD" or t.form in ("و", "یا", "که", "هر", "این", "آن", "نه", "هیچ") or n.form in ("را", "رو", "هم", "نیز"):
        return True
    if b == "P" and (t.word.norm in grammar.sets["with_preposition"] or a in "BM" or n.form == "از" and t.form.endswith("تر")):      # «قبل از», «سردتر از», «سه بر یک»
        return True
    return a == "M" and b in "NMA" or b == "C" or (b == "V" and a in "NAB") or grammar.is_compound(t, n)


def _strength(ts: list[Token], i: int, grammar: Grammar) -> float:
    """How natural a pause after word i is; 0 = not possible."""
    t, n = ts[i], ts[i + 1]
    if tight(t, n, grammar) or _measure(ts, i, grammar) or _tag(t) in "VC" and _goes_on(ts, i):
        return 0.0
    if n.form in grammar.sets["clause"]:
        return 3.0
    if _tag(t) in "VC":
        return 0.5 if _subjunctive_follows(ts, i) else 2.5       # «قصد دارد مالیات را کاهش دهد»
    if n.form in ("و", "یا"):
        return 2.0 if any(_tag(x) in "VC" for x in ts[: i + 1]) and any(_tag(x) in "VC" for x in ts[i + 1 :]) else 0.8
    if t.form == "را":
        return 1.5
    if t.form in ("هم", "نیز"):
        return 1.2
    sure = max(0.0, 1.0 - 2.0 * t.word.ezafe_p)                  # where there may be an ezafe, a pause would be the worse mistake
    if _tag(n) == "P":
        return 1.2 * sure if _tag(t) in "NERA" else 0.4
    return sure if _tag(t) in "NE" else 0.6 * sure


def _measure(ts: list[Token], i: int, grammar: Grammar) -> bool:
    """«با یک بار شارژ», «چند لیوان آب»: a counted word and what it measures; a noun and its complement."""
    a = ts[i - 1] if i and not ts[i - 1].gap else None
    if a is not None and _tag(a) == "P" and _tag(ts[i]) == "N" and ts[i + 1].form in ("از", "به"):       # «برای بازدید از موزه»
        return True
    return a is not None and (_tag(a) == "M" or a.form in ("یک", "یه", "چند", "هر")) and ts[i].form in grammar.sets["counted"] and _tag(ts[i + 1]) in "NA"


def _goes_on(ts: list[Token], i: int) -> bool:
    """Does what follows the verb belong to it: «باید بیشتر کار کنم», «می‌تواند وارد شود», or the place it leads to, «ببرشان خانه و …»?"""
    if ts[i].stem in MODAL or ts[i].form in ("باید", "نباید", "شاید"):
        return ts[i + 1].form not in ("و", "که", "اما", "ولی")
    return _tag(ts[i + 1]) in "NE" and (i + 2 == len(ts) or bool(ts[i + 1].gap) or ts[i + 2].form in ("و", "تا", "که"))


def _subjunctive_follows(ts: list[Token], i: int) -> bool:
    """Is the next verb of the sentence, with no conjunction before it, a subjunctive that depends on this one?"""
    for x in ts[i + 1 :]:
        r = x.word.reading
        if x.form in ("و", "که", "تا", "اگر", "ولی", "اما"):
            return False
        if r is not None and tag_of(r) == "V":
            return r.feats.get("Mood") == "Sub" or r.feats.get("Tense") == "Pres" and r.feats.get("Aspect") != "Imp" and x.stem != "داشتن"      # «کاهش دهد»
        if x.gap:
            return False
    return False


def annotate(view: View, grammar: Grammar) -> None:
    ts = view.tokens
    for i in range(len(ts) - 1):                     # a comma inside a chain is the writer's; a break without a mark is ours
        t = ts[i]
        if t.word.brk is Break.NONE and not t.gap and _strength(ts, i, grammar) >= 2.5 and i + 1 >= SHORTEST and len(ts) - i - 1 >= SHORTEST:
            t.word.brk = Break.MINOR
        if t.word.brk is Break.MINOR and t.word.ezafe is not Ezafe.NONE:
            t.word.brk = Break.NONE
    start = 0
    for i in range(len(ts)):
        if ts[i].word.brk is not Break.NONE or i == len(ts) - 1:
            _divide(ts, start, i + 1, grammar)
            start = i + 1


def _divide(ts: list[Token], a: int, b: int, grammar: Grammar) -> None:
    """Halve a phrase that is too long for one breath, at the best place near its middle."""
    if b - a <= LONGEST:
        return
    middle = (a + b) / 2
    best, place = 0.0, -1
    for i in range(a + SHORTEST - 1, b - SHORTEST):
        s = _strength(ts, i, grammar)
        s = s * (1.0 - abs(i + 1 - middle) / (b - a)) if s else 0.0
        if s > best:
            best, place = s, i
    if place >= 0:
        ts[place].word.brk = Break.MINOR
        _divide(ts, a, place + 1, grammar)
        _divide(ts, place + 1, b, grammar)


def contour(sentence: Sentence, grammar: Grammar) -> str:
    """"statement" | "yes-no question" | "wh-question" | "exclamation" | "command" | "open" (the text goes on)"""
    words = [w for w in sentence.words if w.reading]
    asks = {w.norm for w in words} & grammar.sets["question"]
    if sentence.terminal == "?" or sentence.terminal == "؟":
        return "wh-question" if asks - {"آیا", "مگر"} else "yes-no question"
    if sentence.terminal == "!":
        return "exclamation"
    if words and words[0].norm == "آیا":
        return "yes-no question"
    if sentence.terminal == "":
        return "open"
    verbs = [w.reading for w in words if w.reading and w.reading.feats.get("VerbForm") == "Fin"]
    if verbs and verbs[-1].feats.get("Mood") == "Imp":
        return "command"
    return "statement"
