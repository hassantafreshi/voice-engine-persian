"""What the development recordings teach the scorers: examples with a weight, and how often each reading is really said.

    labels_dev.jsonl   one line per word on which the instrument has an opinion, in the format that tools/passes/prep.py
                       --examples reads: {"text", "word": index among the spoken words, "reading", "ezafe": 0/1/null,
                       "source": "speech", "weight"} and, to look things up, "spelling", "class", "asked", "id",
                       "recording_source", "licence".
                       A line teaches one thing: a reading (ezafe null) or an ezafe (reading "")
    priors_dev.jsonl   {"spelling", "said": {reading: summed weight}, "n"} for every spelling with a choice

The weight is the probability that the instrument is right at that margin, minus the probability that it is not, as
fitted on the hand-read sentences; where the hand key disagrees with it, there is no label. A label is never an override: a
speaker can misread, an instrument can mishear.
Recordings that may only be measured (`Segment.may_teach`) give no label, no prior, and no say in the weights.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import truth
from collect import Row
from compare import EZAFE_NO, EZAFE_YES, SURE


def logistic(x: np.ndarray, y: np.ndarray, ridge: float = 0.1) -> tuple[float, float]:
    """P(y) = 1 / (1 + exp(-(a + b x))) by Newton's method."""
    m, w = np.stack([np.ones_like(x), x], 1), np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-(m @ w)))
        h = (m * (p * (1 - p))[:, None]).T @ m + ridge * np.eye(2)
        step = np.linalg.solve(h, m.T @ (y - p) - ridge * w)
        w += step
        if np.abs(step).max() < 1e-6:
            break
    return float(w[0]), float(w[1])


class Trust:
    """Margins into probabilities, learned on the words whose truth is known."""

    def __init__(self, rows: list[Row], gold: dict):
        sound, link = [], []
        for _, _, w, g in truth.matched([r for r in rows if r.fits], gold):
            if w.lost > 0.5:
                continue
            if g["reading"] is not None and w.choices > 1:
                true = truth.sound_of(w, g["reading"])
                if true in w.kin:
                    sound.append((min(w.margin, 10.0), w.kin[w.best] == w.kin[true]))
            if g["ezafe"] is not None and not (w.last or w.blind or w.written):
                link.append((np.clip(w.ezafe, -10, 10), bool(g["ezafe"])))
        self.sound = logistic(*np.array(sound, float).T)
        self.link = logistic(*np.array(link, float).T)

    def reading(self, margin: float) -> float:
        return _sigmoid(self.sound[0] + self.sound[1] * min(margin, 10.0))

    def ezafe(self, llr: float) -> float:
        return _sigmoid(self.link[0] + self.link[1] * float(np.clip(llr, -10, 10)))


def _sigmoid(x: float) -> float:
    return float(1 / (1 + np.exp(-x)))


def write(rows: list[Row], gold: dict, out: Path) -> None:
    rows = [r for r in rows if r.segment.may_teach and r.segment.split == "dev"]
    trust = Trust(rows, gold)
    said: dict = defaultdict(lambda: defaultdict(float))
    examples, vetoed = [], 0
    for r in rows:
        if not r.fits:
            continue
        for i, w in enumerate(r.words):
            if w.lost > 0.5:
                continue
            g = gold.get((r.segment.id, i), {})
            g = g if g.get("word") == w.word else {}
            base = {"text": r.segment.text, "word": i, "source": "speech", "spelling": w.word, "class": w.cls, "asked": w.asked + ("-e" if w.asked_ezafe else ""), "id": r.segment.id,
                    "recording_source": r.segment.source, "licence": r.segment.licence}
            if w.choices > 1 and w.open_margin < SURE:
                weight = 2 * trust.reading(w.margin) - 1
                if g.get("reading") and w.kin.get(truth.sound_of(w, g["reading"])) != w.kin[w.best]:
                    vetoed += 1
                elif weight > 0.2:
                    examples.append(base | {"reading": w.best, "ezafe": None, "weight": round(weight, 3)})
                    said[w.word][w.best] += weight
            if not (w.last or w.blind or w.written or w.impossible) and not EZAFE_NO < w.ezafe < EZAFE_YES:
                p = trust.ezafe(w.ezafe)
                if g.get("ezafe") is not None and bool(g["ezafe"]) != (p > 0.5):
                    vetoed += 1
                    continue
                examples.append(base | {"reading": "", "ezafe": int(p > 0.5), "weight": round(abs(2 * p - 1), 3)})
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in examples), "utf-8")
    priors = [{"spelling": s, "said": {k: round(v, 2) for k, v in sorted(d.items(), key=lambda x: -x[1])}, "n": round(sum(d.values()), 2)} for s, d in said.items()]
    out.with_name("priors_dev.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in sorted(priors, key=lambda x: -x["n"])), "utf-8")
    print(len(examples), "examples:", sum(x["ezafe"] is None for x in examples), "readings,", sum(x["ezafe"] is not None for x in examples), "ezafe;", len(priors), "spellings with a choice;", vetoed, "dropped because the hand key says otherwise")
    for source in sorted({x["recording_source"] for x in examples}):
        x = [x for x in examples if x["recording_source"] == source]
        print(f"  {source}: {sum(e['ezafe'] is None for e in x)} readings, {sum(e['ezafe'] is not None for e in x)} ezafe, {x[0]['licence']}")
    print("P(right) of a reading at margin 0 1 2 4 8:", [round(trust.reading(m), 3) for m in (0, 1, 2, 4, 8)], " P(ezafe) at -6 -4 -2 0 2 4:", [round(trust.ezafe(m), 3) for m in (-6, -4, -2, 0, 2, 4)])
