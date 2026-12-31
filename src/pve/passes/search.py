"""The decision: one reading and one ezafe per word, from all the evidence at once.

A word is a set of states (reading, ezafe or not). The score of a state is the weighted sum of what the passes
wrote, the weights being fitted on development data; between two words the only question is whether the first may
link to the second as they are read, so «کشتیِ آزاد» and «آن را کشتی» are decided together with the sense.

`decide` sums over all readings of the sentence (forward-backward), which gives every sound and every ezafe a
probability; it takes the most probable sound of each word, since readings that sound alike support one another,
and then the best consistent path through those. `nbest` lists the most probable ways to say the whole sentence.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..ir import Ezafe, Reading
from ..phonemes import ezafe_form
from .grammar import Grammar
from .view import Token, View, tag_of

DATA = Path(__file__).resolve().parents[1] / "data"
NEVER = -60.0            # log-probability of what grammar forbids; finite, so that a wrong rule cannot break a sentence
TIE = 0.3                # log-odds; closer than this the lexicon does not prefer an explained sound to a guess
KEEP = 7                 # readings of a word that take part, best first
UNSURE, UNSURE_EZAFE = 0.80, 0.75


@dataclass(slots=True)
class Weights:
    """How much each pass counts. A profile holds when its passes are present; see tools/passes/fit.py."""
    reading: dict[str, float] = field(default_factory=lambda: {"lex": 1.0, "word": 1.0, "shape": 1.0, "grammar": 1.0, "collocation": 0.5, "document": 1.0, "structure": 1.0})
    ezafe: dict[str, float] = field(default_factory=lambda: {"linear": 1.0, "grammar": 0.5, "structure": 1.0})
    ezafe_bias: float = 0.0
    temperature: float = 1.0
    rules: dict[str, float] = field(default_factory=dict)         # weights of the grammar rules that differ from grammar.RULES

    @classmethod
    def load(cls, path: Path | str = DATA / "weights.json", profile: str = "base") -> Weights:
        p = Path(path)
        if not p.exists():
            return cls()
        d = json.loads(p.read_text("utf-8"))[profile]
        return cls(d["reading"], d["ezafe"], d["ezafe_bias"], d.get("temperature", 1.0), d.get("rules", {}))

    def with_model(self, meta: dict) -> Weights:
        """These weights with what the structural model brings along in its meta.json; without such keys, unchanged.

            "ezafe_combiner": {"w_engine": a, "w_rules": r, "w_model": b, "w_link": c, "bias": d}
                log-odds = a * (the engine's own, bias included) + b * (the model's ezafe_logit) + c * (1 if its tree
                links the word to what follows) + d; the rules of the grammar pass count r times instead, if it is given
            "reading_weight": weight of Reading.scores["structure"]
        """
        reading, ezafe, bias = self.reading, self.ezafe, self.ezafe_bias
        if "reading_weight" in meta:
            reading = reading | {"structure": float(meta["reading_weight"])}
        if k := meta.get("ezafe_combiner"):
            a = float(k["w_engine"])
            r = float(k.get("w_rules", a))
            ezafe = {n: (r if n == "grammar" else a) * v for n, v in ezafe.items()} | {"structure": float(k["w_model"]), "tree": float(k["w_link"])}
            bias = a * bias + float(k["bias"])
        return Weights(reading, ezafe, bias, self.temperature, self.rules)

    def of(self, r: Reading) -> float:
        w = self.reading
        return sum(w.get(k, 0.0) * v for k, v in r.scores.items() if k != "posterior")

    def link(self, logits: dict[str, float]) -> float:
        return self.ezafe_bias + sum(self.ezafe.get(k, 0.0) * v for k, v in logits.items())


@dataclass(slots=True)
class State:
    reading: int
    ezafe: bool
    score: float
    sound: str


class Lattice:
    """The states of one sentence and which of them may follow each other."""

    def __init__(self, view: View, grammar: Grammar | None, weights: Weights):
        self.view, self.grammar, self.weights = view, grammar, weights
        self.states: list[list[State]] = [self._states(i, t) for i, t in enumerate(view.tokens)]
        self.scores = [np.array([s.score for s in ss]) for ss in self.states]
        self.steps = [self._step(i) for i in range(len(self.states) - 1)]

    def _states(self, i: int, t: Token) -> list[State]:
        w, readings = t.word, t.word.readings
        found = [(self.weights.of(readings[k]) / self.weights.temperature, k, s.key) for s in t.sounds for k in s.readings]
        found = _no_better_than_known(found, t)
        found.sort(key=lambda x: (-x[0], x[1]))
        z = self.weights.link(w.ezafe_logit)
        yes, no = -math.log1p(math.exp(min(-z, 500.0))), -math.log1p(math.exp(min(z, 500.0)))
        last = i + 1 == len(self.view.tokens)
        out: list[State] = []
        for score, k, key in found[:KEEP]:
            written = w.ezafe_hard if w.ezafe_hard is not None else Ezafe.YE if readings[k].feats.get("Ezafe") else None
            if written is not None:
                out.append(State(k, written is not Ezafe.NONE, score, key))
                continue
            out.append(State(k, False, score + no, key))
            if not last:
                out.append(State(k, True, score + yes, key))
        return out

    def _step(self, i: int) -> np.ndarray:
        a, b = self.states[i], self.states[i + 1]
        t, n = self.view.tokens[i], self.view.tokens[i + 1]
        m = np.zeros((len(a), len(b)))
        if self.grammar is None:
            return m
        finite = [tag_of(n.word.readings[q.reading]) == "V" for q in b] if not t.gap else []
        written = any(finite) and not all(finite)                    # «راننده‌ی کرد»: a written ezafe is no fault of ours, but no
        for x, s in enumerate(a):                                    # finite verb can follow it when the word has another reading
            if written and s.ezafe and tag_of(t.word.readings[s.reading]) in "NAE" and (t.word.ezafe_hard is not None or t.word.readings[s.reading].feats.get("Ezafe")):
                m[x] = [NEVER if v else 0.0 for v in finite]
        if t.word.ezafe_hard is not None:
            return m
        for x, s in enumerate(a):
            r = t.word.readings[s.reading]
            if s.ezafe and not r.feats.get("Ezafe"):
                ok = {k: self.grammar.may_link(t, r, n, n.word.readings[k]) for k in {q.reading for q in b}}
                m[x] = [0.0 if ok[q.reading] else NEVER for q in b]
        return m

    # ------------------------------------------------------------------------------------ inference
    def marginals(self) -> list[np.ndarray]:
        """Probability of every state, summed over all readings of the other words."""
        n = len(self.states)
        fwd = [self.scores[0]]
        for i in range(n - 1):
            fwd.append(_lse(fwd[i][:, None] + self.steps[i], 0) + self.scores[i + 1])
        bwd = [np.zeros(len(s)) for s in self.states]
        for i in range(n - 2, -1, -1):
            bwd[i] = _lse(self.steps[i] + (self.scores[i + 1] + bwd[i + 1])[None, :], 1)
        out = []
        for f, b in zip(fwd, bwd):
            z = f + b
            z = np.exp(z - z.max())
            out.append(z / z.sum())
        return out

    def best_path(self, sounds: list[str]) -> list[int]:
        """Viterbi through the states with the given sounds."""
        masks = [np.array([0.0 if s.sound == want else -1e9 for s in ss]) for ss, want in zip(self.states, sounds)]
        score = self.scores[0] + masks[0]
        back = []
        for i, step in enumerate(self.steps):
            m = score[:, None] + step
            back.append(m.argmax(0))
            score = m.max(0) + self.scores[i + 1] + masks[i + 1]
        path = [int(score.argmax())]
        for b in reversed(back):
            path.append(int(b[path[-1]]))
        return path[::-1]

    def nbest(self, n: int) -> list[tuple[float, list[tuple[str, bool]]]]:
        """The n most probable ways to say the sentence: (log-probability, [(sound, ezafe)])."""
        if not self.states:
            return []
        beam: dict[tuple, dict[int, float]] = {}
        for k, s in enumerate(self.states[0]):
            beam.setdefault(((s.sound, s.ezafe),), {})[k] = s.score
        total = float(_lse(self._total(), 0))
        for i in range(len(self.states) - 1):
            nxt: dict[tuple, dict[int, float]] = {}
            for said, ends in beam.items():
                for k, s in enumerate(self.states[i + 1]):
                    v = _logsum([p + self.steps[i][a, k] for a, p in ends.items()]) + s.score
                    d = nxt.setdefault((*said, (s.sound, s.ezafe)), {})
                    d[k] = v
            ranked = sorted(nxt.items(), key=lambda x: -max(x[1].values()))[: max(4 * n, 16)]
            beam = dict(ranked)
        out = sorted(((_logsum(list(e.values())) - total, list(said)) for said, e in beam.items()), key=lambda x: -x[0])
        return out[:n]

    def _total(self) -> np.ndarray:
        f = self.scores[0]
        for i, step in enumerate(self.steps):
            f = _lse(f[:, None] + step, 0) + self.scores[i + 1]
        return f


def _no_better_than_known(found: list[tuple[float, int, str]], t: Token) -> list[tuple[float, int, str]]:
    """The context cannot make a bare guess («gerontrin») better than an explained sound that the lexicon puts before it
    («geruntarin»), and neither can the number of its variants: it stays behind as far as in the lexicon, unless that was a tie."""
    bare = {s.key for s in t.sounds if all(set(t.word.readings[k].sources) == {"guess"} for k in s.readings)}
    if not bare or len(bare) == len(t.sounds):
        return found
    total = {s.key: _logsum([z for z, _, key in found if key == s.key]) for s in t.sounds}
    lex = {s.key: s.lex for s in t.sounds}
    shift = {}
    for g in bare:
        limits = [total[k] - (lex[k] - lex[g]) for k in lex if k not in bare and lex[k] - lex[g] > TIE]
        shift[g] = min(0.0, max(limits) - total[g]) if limits else 0.0
    return [(z + shift.get(key, 0.0), k, key) for z, k, key in found]


def posteriors(lattice: Lattice) -> list[dict[str, float]]:
    """Probability of each sound of each word."""
    out = []
    for ss, m in zip(lattice.states, lattice.marginals()):
        d: dict[str, float] = {}
        for s, p in zip(ss, m):
            d[s.sound] = d.get(s.sound, 0.0) + float(p)
        out.append(d)
    return out


def decide(lattice: Lattice) -> None:
    """Fill chosen, ezafe, p, margin, ezafe_p and the flags of every word; the posterior of each reading goes to
    Reading.scores["posterior"] (natural log)."""
    if not lattice.states:
        return
    marginal = lattice.marginals()
    sounds: list[dict[str, float]] = []
    for ss, m in zip(lattice.states, marginal):
        d: dict[str, float] = {}
        for s, p in zip(ss, m):
            d[s.sound] = d.get(s.sound, 0.0) + float(p)
        sounds.append(d)
    path = lattice.best_path([max(d, key=d.__getitem__) for d in sounds])
    for t, ss, m, d, k in zip(lattice.view.tokens, lattice.states, marginal, sounds, path):
        w, best = t.word, ss[k]
        per: dict[int, float] = {}
        for s, p in zip(ss, m):
            per[s.reading] = per.get(s.reading, 0.0) + float(p)
        for j, p in per.items():
            w.readings[j].scores["posterior"] = math.log(max(p, 1e-12))
        w.chosen = best.reading
        r = w.readings[best.reading]
        w.ezafe = Ezafe.NONE if not best.ezafe else w.ezafe_hard or Ezafe(ezafe_form(r.phones))
        ranked = sorted(d.values(), reverse=True)
        w.p = min(ranked[0], 1.0)
        w.margin = w.p - (ranked[1] if len(ranked) > 1 else 0.0)
        w.ezafe_p = min(float(sum(p for s, p in zip(ss, m) if s.ezafe)), 1.0)
        if not r.hard and w.p < UNSURE:
            _flag(w.flags, "W-AMBIG")
        if w.ezafe_hard is None and 1 - UNSURE_EZAFE < w.ezafe_p < UNSURE_EZAFE:
            _flag(w.flags, "W-EZAFE")
        if "W-GUESS" in w.flags and r.pos == "PROPN":
            _flag(w.flags, "W-NAME")


def _flag(flags: list[str], code: str) -> None:
    if code not in flags:
        flags.append(code)


def _lse(a: np.ndarray, axis: int) -> np.ndarray:
    m = a.max(axis=axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.exp(a - m).sum(axis=axis))


def _logsum(xs: list[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))
