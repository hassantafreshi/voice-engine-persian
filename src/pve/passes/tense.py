"""Past or present? «می‌برد» is mibarad or mibord, «می‌خواند» mixAnad or mixAnd: one spelling of one verb in two tenses.

The words around such a verb do not tell, its topic is the same; the time of the sentence does. `evidence` collects it:

    r.tense_progressive   «داشت زمین را می‌کند», «دارد نان می‌برد»: the auxiliary has the tense
    r.tense_adverb        «آن سال‌ها», «دیروز», «پارسال» / «الان», «این روزها», «فردا» in the clause or in one joined to it
    r.tense_joined        a verb joined with «و», or one of a clause with «وقتی، هر بار», has the same tense
    r.tense_no_modal      «درآورد», «آورد»: without می- and without اگر، تا … it is the past
    r.tense_but_now       «می‌برد، اما حالا دیگر …»: what is contrasted with now was before

A clause with «که» after a verb of saying or seeing has a time of its own and tells nothing. `document` adds the tense of
the sentences around.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

from ..ir import Reading
from .view import Token, person_of

PAST, PRESENT = "Past", "Pres"
CLOSE = 3.0                                      # a reading so many log-odds behind the best does not count


@dataclass(slots=True)
class Clause:
    start: int
    end: int                                     # index of its verb
    link: str                                    # "and" «و», "but" «اما», "that" «که», "" none: how it follows the one before


def ongoing(t: Token) -> bool:
    """With می-: only then is a present an indicative."""
    return any(r.feats.get("Aspect") == "Imp" for r in t.word.live)


def tense_of(r: Reading) -> str:
    """Of an indicative; the perfect («رفته است») and the subjunctive say nothing about the time of others."""
    f = r.feats
    if not person_of(r) or f.get("Mood", "Ind") != "Ind" or f.get("Aspect") == "Perf":
        return ""
    return f.get("Tense", "")


def two_tenses(t: Token) -> str:
    """The verb whose past and present are spelled alike in this word and sound different; "" for none."""
    if len(t.sounds) < 2 or t.cls[:1] != "V":
        return ""
    seen: dict[tuple[str, str], set[str]] = {}
    for s in t.sounds:
        for k in s.readings:
            r = t.word.readings[k]
            if tense := tense_of(r):
                seen.setdefault((r.lemma, person_of(r)), set()).add(tense)
    return next((lemma for (lemma, _), x in seen.items() if len(x) > 1), "")


def settled(t: Token, who: str) -> str:
    """The tense of a verb that has only one, as far as it has the person `who`: «می‌خرید» he bought, you buy."""
    live = [r for r in t.word.live if person_of(r)]
    if not live:
        return ""
    live = [r for r in live if person_of(r) == who] or live
    top = max(r.scores.get("lex", 0.0) for r in live)
    found = {tense_of(r) for r in live if r.scores.get("lex", 0.0) > top - CLOSE}
    return found.pop() if len(found) == 1 else ""


def opens_subjunctive(t: Token) -> bool:
    """«می‌خواهد … آورد», «بیاید و آورد»: a verb after which a subjunctive may stand."""
    return t.stem in ("خواستن", "توانستن", "بایستن", "گذاشتن") or any(r.feats.get("Mood") == "Sub" for r in t.word.live[:1])


def _is_verb(ts: list[Token], i: int) -> bool:
    """A finite verb, not «برای ساخت»."""
    return bool(ts[i].person) and ts[i].cls[:1] in "VC" and not (ts[i].cls not in "VC" and i and not ts[i - 1].gap and ts[i - 1].cls == "P")


def clauses(ts: list[Token], sets: dict[str, frozenset[str]]) -> list[Clause]:
    """One clause per finite verb, each with the words before it."""
    out: list[Clause] = []
    start = 0
    for i, t in enumerate(ts):
        if _is_verb(ts, i):
            first = ts[start].form
            link = "and" if first in ("و", "یا") else "but" if first in ("اما", "ولی", "لیکن", "ولیکن") else "that" if first in sets["clause"] else ""
            out.append(Clause(start, i, link if out else ""))
            start = i + 1
    return out


def time_of(ts: list[Token], c: Clause, sets: dict[str, frozenset[str]]) -> str:
    """The tense that an adverb of time in the clause asks for."""
    found = set()
    for i in range(c.start, c.end):
        t, a = ts[i], ts[i - 1] if i > c.start and not ts[i - 1].gap else None
        if a is not None and i - 1 > c.start and not ts[i - 2].gap and (ts[i - 2].form in ("از", "درباره") or ts[i - 2].word.ezafe_logit.get("linear", 0.0) > 0):
            a = None                                             # «خاطرات سال گذشته», «مطالعه آن زمان»: not when it happens
        if t.form in ("قبل", "بعد", "پیش") and ts[i + 1].form == "از" or t.form == "پیش" and ts[i + 1].cls[:1] in "NER":
            continue                                             # «قبل از شام», «شب‌ها پیش ما می‌ماند»
        if t.form in sets["past_time"] or a is not None and (t.stem in sets["then"] and a.form in ("آن", "اون") or t.form in ("گذشته", "پیش", "قبل") and a.stem in sets["time"]):
            found.add(PAST)
        elif t.form in sets["present_time"] or a is not None and (t.stem in sets["then"] and a.form == "این" or t.form in ("آینده", "بعد", "دیگر") and a.stem in sets["time"]):
            found.add(PRESENT)
    return found.pop() if len(found) == 1 else ""


def evidence(ts: list[Token], i: int, sets: dict[str, frozenset[str]], is_compound: Callable[[Token, Token], bool]) -> Iterator[tuple[str, str]]:
    """(rule, tense) for word i, a verb with `two_tenses`."""
    cs = clauses(ts, sets)
    at = next((k for k, c in enumerate(cs) if c.end == i), -1)
    if at < 0:
        return
    who = ts[i].person
    if at and cs[at].link == "" and not ts[cs[at - 1].end].gap:
        k = cs[at - 1].end
        aux = ts[k]
        if aux.stem == "داشتن" and aux.person == who and not (k and is_compound(ts[k - 1], aux)) and (tense := settled(aux, who)):
            yield "r.tense_progressive", tense
            return
    if two_tenses(ts[i]) != max(ts[i].word.live, key=lambda r: r.scores.get("lex", 0.0)).lemma:
        return                                                   # «می‌کند»: mikonad, he does, has one tense; mikanad / mikand is rare
    bare = not ongoing(ts[i])
    if bare and not any(t.form in sets["modal"] or opens_subjunctive(t) for t in ts[cs[at - 1].start if at else 0 : i]):
        yield "r.tense_no_modal", PAST
    joined: set[str] = set()
    when = [any(t.form in sets["when"] for t in ts[c.start : c.end]) for c in cs]
    times = {time_of(ts, cs[at], sets)}
    for step in (-1, 1):                                         # to the left and to the right as long as the clauses are joined
        k = at
        while 0 <= k + step < len(cs):
            link = cs[max(k, k + step)].link
            if link == "but" and step > 0 and time_of(ts, cs[k + 1], sets) == PRESENT:
                yield "r.tense_but_now", PAST
            if not (link == "and" or link == "" and (when[k] or when[k + step])):
                break
            k += step
            times.add(time_of(ts, cs[k], sets))
            joined.add(settled(ts[cs[k].end], who))
    times.discard("")
    joined.discard("")
    if bare:                                                     # «امروز آورد»: the bare form is no present
        times.discard(PRESENT)
        joined.discard(PRESENT)
    if len(times) == 1:
        yield "r.tense_adverb", times.pop()
    if len(joined) == 1:
        yield "r.tense_joined", joined.pop()


def of_sentence(ts: list[Token], sets: dict[str, frozenset[str]]) -> str:
    """The tense a sentence is told in: that of its verbs, without those of a clause with «که»."""
    found = {settled(ts[c.end], ts[c.end].person) for c in clauses(ts, sets) if c.link != "that"} - {""}
    return found.pop() if len(found) == 1 else ""
