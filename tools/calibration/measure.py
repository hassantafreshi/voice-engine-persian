"""One recording against one text: what the speaker said, word by word, with its certainty."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from acoustic import Listener, listen
from candidates import OPEN_COST, Option, blind_ezafe, class_of, ezafe_impossible, heard, is_free, swaps
from pve.ir import Utterance
from pve.passes.view import loose


@dataclass(slots=True)
class Said:
    """What the instrument heard for one word of the text. Margins are natural-log odds."""
    word: str
    cls: str                                # class of the report
    pos: str
    asked: str                              # the sound the compiler chose
    asked_ezafe: bool
    p: float                                # the compiler's own certainty
    ezafe_p: float
    last: bool
    known: bool = True                      # some dictionary lists the spelling; else the reading is a guess
    # the sound
    best: str = ""                          # best of the plausible sounds
    margin: float = 0.0                     # over the best sound that is not a free variant of it
    against: float = 0.0                    # best sound minus asked sound; 0 when they are the same or free variants
    choices: int = 1                        # plausible sounds that are not free variants of one another
    sounds: dict[str, float] = field(default_factory=dict)              # every plausible sound, relative to the best
    kin: dict[str, str] = field(default_factory=dict)                   # sound -> the sound it is a free variant of
    open_best: str = ""                     # best of the open set, when it beats every plausible sound
    open_margin: float = 0.0
    swaps: list[float] = field(default_factory=list)                    # best sound over each change of one short vowel
    forms: list[str] = field(default_factory=list)                      # reductions that this word allows
    form: str = ""                          # the one heard, "" = said in full
    form_margin: float = 0.0
    # the ezafe
    ezafe: float = 0.0                      # log-odds
    blind: bool = False
    impossible: bool = False
    written: bool = False                   # the spelling itself says that there is one: «صدای»
    lost: float = 0.0                       # probability that the word was not said in any of these ways


def _lse(x) -> float:
    x = np.asarray(list(x), float)
    if not len(x):
        return -400.0
    m = x.max()
    return float(m + np.log(np.exp(x - m).sum()))


def measure(u: Utterance, sound: dict[str, np.ndarray]) -> tuple[list[Said], float]:
    """`sound`: what `Listener.hear` returned. -> (words, -log-likelihood per phone of the whole sentence)."""
    hs = heard(u)
    if not hs:
        return [], 99.0
    plain = [h.alternatives(False) for h in hs]
    opened = [h.alternatives(True) for h in hs]
    base, cost = listen(sound, plain)
    wide: list = [None] * len(hs)
    for parity in (0, 1):
        words = [o if i % 2 == parity else p for i, (p, o) in enumerate(zip(plain, opened))]
        scores, _ = listen(sound, words)
        for i in range(parity, len(hs), 2):
            wide[i] = scores[i]
    out = []
    for i, h in enumerate(hs):
        w = h.token.word
        s = Said(w.text, class_of(h), w.reading.pos, h.asked, bool(w.ezafe.value), round(w.p, 4), round(w.ezafe_p, 4), h.last)
        s.known = any(x.startswith("lex:") for r in w.readings for x in r.sources)
        options: list[Option] = [a.tag for a in plain[i][:-1]]
        score = base[i]
        s.lost = round(float(np.exp(score[-1])), 4)
        by = {k: _lse(x for o, x in zip(options, score) if o.sound == k) for k, _ in h.plausible}
        s.best = max(by, key=by.__getitem__)
        s.sounds = {k: round(v - by[s.best], 2) for k, v in by.items()}
        for k, _ in h.plausible:
            s.kin[k] = next((x for x in s.kin.values() if is_free(h.token, k, x)), k)
        rivals = [v for k, v in by.items() if not is_free(h.token, k, s.best)]
        s.choices = 1 + len(rivals)
        s.margin = round(by[s.best] - max(rivals), 2) if rivals else 99.0
        if not is_free(h.token, s.best, h.asked):
            s.against = round(by[s.best] - by[h.asked], 2)
        mine = [(o, x) for o, x in zip(options, score) if o.sound == s.best]
        forms = {f: _lse(x for o, x in mine if o.form == f) for f in {o.form for o, _ in mine}}
        s.forms = [f for f in forms if f]
        s.form = max(forms, key=forms.__getitem__)
        s.form_margin = round(forms[s.form] - max((v for f, v in forms.items() if f != s.form), default=-400.0), 2) if len(forms) > 1 else 99.0
        # the open set
        tags: list[Option] = [a.tag for a in opened[i][:-1]]
        rare: dict[str, list[float]] = {}
        for o, x in zip(tags, wide[i]):
            if o.tier and not is_free(h.token, o.sound, s.best) and not any(is_free(h.token, o.sound, k) for k, _ in h.plausible):
                rare.setdefault(o.sound, []).append(x)
        known = _lse(x for o, x in zip(tags, wide[i]) if not o.tier)
        if rare:
            k = max(rare, key=lambda k: _lse(rare[k]))
            s.open_best, s.open_margin = k, round(_lse(rare[k]) - known, 2)
        near = {loose(p) for k, phones in h.plausible if k == s.best for p in swaps(phones)}
        s.swaps = [round(known - _lse(v) - OPEN_COST, 1) for k, v in rare.items() if k in near]
        if not h.last:
            s.ezafe = round(_lse(x for o, x in zip(options, score) if o.ezafe) - _lse(x for o, x in zip(options, score) if not o.ezafe), 2)
            s.blind = blind_ezafe(h, hs[i + 1])
            s.impossible = ezafe_impossible(h)
            s.written = w.ezafe_hard is not None or "Ezafe" in w.reading.feats
        out.append(s)
    return out, cost


__all__ = ["Listener", "Said", "asdict", "measure"]
