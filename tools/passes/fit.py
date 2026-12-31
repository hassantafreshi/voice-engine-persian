"""Fit how much each pass counts (data/weights.json) on development data.

    python tools/passes/fit.py --out src/pve/data/weights.json [--structure DIR] [--rows 4000]

The decision is a log-linear model: the score of a reading is a weighted sum of what the passes wrote. The weights
are those that make the right sounds most probable, so the probabilities come out calibrated for the mixture they
were fitted on: running text and sense-balanced homograph sentences of the HomoRich development split, and this
project's own development sentences, each kind with the same total weight. Rules of grammar keep a weight each, pulled
towards the value given by hand. No test set is read.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/eval"), str(Path(__file__).resolve().parent)]
import sets as T
from prep import between, curated, gold, respaced, vocabulary
from public import public_shards

from pve.compiler import Compiler
from pve.passes.grammar import RULES
from pve.passes.view import View, sound_of
from pve.text import parse

READING = ["lex", "word", "shape", "collocation", "structure"]
NOISE = 1.8                                      # as in train.py: such labels of a machine are slips
LINK = ["linear", "structure", "tree"]
R_RULES = [r for r in RULES if r.startswith("r.")]
E_RULES = [r for r in RULES if r.startswith("e.")]
START = {"lex": 0.7, "word": 0.8, "shape": 0.5, "collocation": 0.4, "structure": 0.8}


class Samples:
    def __init__(self):
        self.x, self.sound, self.gold, self.kind = [], [], [], []
        self.lx, self.ly, self.lk = [], [], []
        self.heavy, self.lheavy = [], []

    def add(self, c: Compiler, views: list[View], labels: list[list[tuple[int, int]]], kind: str, weight: float = 1.0):
        for v, ls in zip(views, labels):
            for i, (t, (g, ez)) in enumerate(zip(v.tokens, ls)):
                readings = t.word.readings
                slip = kind not in ("human", "golden", "speech") and g >= 0 and t.sounds[g].lex < t.sounds[0].lex - NOISE
                if g >= 0 and t.ambiguous and t.sounds[1].lex > -9 and not slip:
                    fired: dict[int, Counter] = {}
                    for k, rule in c.grammar.reading_rules(v.tokens, i):
                        fired.setdefault(k, Counter())[rule] += 1
                    rows, snd = [], []
                    for j, s in enumerate(t.sounds):
                        for k in s.readings:
                            sc = readings[k].scores
                            rows.append([sc.get(n, 0.0) for n in READING] + [fired.get(k, {}).get(r, 0) for r in R_RULES])
                            snd.append(j)
                    self.x.append(np.array(rows, np.float32)); self.sound.append(np.array(snd)); self.gold.append(g); self.kind.append(kind); self.heavy.append(weight)
                if ez >= 0 and i + 1 < len(v.tokens) and t.word.ezafe_hard is None:
                    r = readings[t.sounds[max(g, 0)].readings[0]]
                    n = v.tokens[i + 1]
                    if not c.grammar.may_link(t, r, n, n.word.readings[n.sounds[0].readings[0]]):
                        continue
                    rules = Counter(c.grammar.ezafe_rules(v.tokens, i))
                    self.lx.append([t.word.ezafe_logit.get(n_, 0.0) for n_ in LINK] + [rules[r_] for r_ in E_RULES]); self.ly.append(ez); self.lk.append(kind); self.lheavy.append(weight)


def run(c: Compiler, text: str) -> list[View]:
    u = c.lexicon.annotate(parse(text))
    views = [v for v in (View(s) for s in u.sentences) if v.tokens]
    c._evidence(views, lambda name: name != "grammar")
    return views


def collect(c: Compiler, rows: int, speech: Path | None = None) -> Samples:
    out = Samples()
    dev = T.homorich_rows("dev")
    groups = {"running": [r for r in dev if r["src"] in ("ManaTTS", "CommonVoice") and r["al"]][:rows],
              "human": [r for r in dev if r["src"] == "human"][:rows], "machine": [r for r in dev if r["src"] == "GPT-4o"][:rows]}
    for kind, rs in groups.items():
        for r in rs:
            views = run(c, r["g"])
            toks = [t for v in views for t in v.tokens]
            aligned = len(toks) == len(r["pw"])
            flat = [gold(t, p) for t, p in zip(toks, r["pw"])] if aligned else [(-1, -1)] * len(toks)
            if kind != "running" and r["hg"] and r["hp"]:
                i = T.find([t.form for t in toks], r["hg"])
                label = T.corrected(r["g"], r["hg"], r["hp"])
                if i is not None:
                    g = curated(toks[i], label) if label else -1
                    flat = [(g if k == i else -1, e) for k, (_, e) in enumerate(flat)]
            it = iter(flat)
            out.add(c, views, [[next(it) for _ in v.tokens] for v in views], kind)
    everything = pickle.loads((T.scratch() / "data/work/homorich.pkl").read_bytes())
    words = vocabulary(everything)
    n = 0
    for r in (x for x in dev if x["al"]):                                        # compounds with a space for the half-space
        toks = [(v, i) for v in (View(s) for s in c.lexicon.annotate(parse(r["g"])).sentences) for i in range(len(v))]
        text, cut = respaced(words, r["g"], toks)
        if not cut or len(toks) != len(r["pw"]):
            continue
        views = run(c, text)
        new = [t for v in views for t in v.tokens]
        if len(new) != len(toks) + len(cut):
            continue
        at = {k + j: between(new[k + j], new[k + j + 1], r["pw"][k]) for j, k in enumerate(cut)}
        it = iter([(-1, at.get(k, -1)) for k in range(len(new))])
        out.add(c, views, [[next(it) for _ in v.tokens] for v in views], "apart")
        n += 1
        if n == rows:
            break
    for g in T.golden("dev_*.tsv"):
        views = run(c, g.text)
        toks = [t for v in views for t in v.tokens]
        if len(toks) != len(g.phones):
            continue
        flat = []
        for t, p, z in zip(toks, g.phones, g.ezafe):
            flat.append((max(sound_of(t.sounds, q) for q in p.split("|")), int(z)))
        it = iter(flat)
        out.add(c, views, [[next(it) for _ in v.tokens] for v in views], "golden")
    for line in speech.read_text("utf-8").splitlines() if speech else ():        # what was heard in recordings, one word a line
        e = json.loads(line)
        views = run(c, e["text"])
        toks = [t for v in views for t in v.tokens]
        k = e["word"]
        if k >= len(toks) or e["spelling"] not in (toks[k].form, toks[k].word.text):
            continue
        label = (sound_of(toks[k].sounds, e["reading"]) if e["reading"] else -1, -1 if e["ezafe"] is None else int(e["ezafe"]))
        it = iter([label if i == k else (-1, -1) for i in range(len(toks))])
        out.add(c, views, [[next(it) for _ in v.tokens] for v in views], "speech", float(e["weight"]))
    return out


def fit_readings(s: Samples, share: dict[str, float], ridge: float) -> tuple[dict[str, float], dict[str, float]]:
    X = np.concatenate(s.x)
    size = np.array([len(x) for x in s.x])
    start = np.r_[0, np.cumsum(size)[:-1]]
    owner = np.repeat(np.arange(len(size)), size)
    good = np.concatenate([snd == g for snd, g in zip(s.sound, s.gold)])
    kinds = np.array(s.kind)
    w = np.array(s.heavy, np.float64)
    for k, v in share.items():
        m = kinds == k
        if m.any():
            w[m] *= v / w[m].sum()
    w /= w.sum()
    prior = np.array([START[n] for n in READING] + [RULES[r] for r in R_RULES])
    present = np.abs(X).sum(0) > 0
    pull = np.array([0.002] * len(READING) + [ridge] * len(R_RULES))

    def f(p):
        z = X @ p
        z -= np.maximum.reduceat(z, start)[owner]
        e = np.exp(z)
        tot = np.add.reduceat(e, start)
        eg = np.where(good, e, 0)
        num = np.add.reduceat(eg, start) + 1e-12
        loss = float((w * (np.log(tot) - np.log(num))).sum()) + float((pull * (p - prior) ** 2).sum())
        grad = X.T @ ((e / tot[owner] - eg / num[owner]) * w[owner]) + 2 * pull * (p - prior)
        return loss, grad

    bounds = [(0.0, 3.0)] * len(READING) + [(0.0, 6.0) if v > 0 else (-6.0, 0.0) for v in (RULES[r] for r in R_RULES)]
    r = minimize(f, prior, jac=True, method="L-BFGS-B", bounds=bounds)
    p = np.where(present, r.x, prior)
    print("readings: loss", round(f(prior)[0], 4), "->", round(float(r.fun), 4), "samples", dict(Counter(s.kind)))
    z = X @ p
    top = [snd[z[a : a + n].argmax()] == g for snd, g, a, n in zip(s.sound, s.gold, start, size)]
    for k in share:
        m = kinds == k
        if m.any():
            print(f"   {k}: {100 * np.mean(np.array(top)[m]):.2f}% of {m.sum()}")
    return {n: round(float(v), 4) for n, v in zip(READING, p)}, {n: round(float(v), 3) for n, v in zip(R_RULES, p[len(READING):])}


def fit_links(s: Samples, share: dict[str, float], ridge: float) -> tuple[dict[str, float], dict[str, float], float]:
    X, y, kinds = np.array(s.lx, np.float64), np.array(s.ly, np.float64), np.array(s.lk)
    w = np.array(s.lheavy, np.float64)
    for k, v in share.items():
        m = kinds == k
        if m.any():
            w[m] *= v / w[m].sum()
    w /= w.sum()
    prior = np.array([0.8, 0.8 if np.abs(X[:, 1]).sum() else 0.0, 0.0] + [RULES[r] for r in E_RULES] + [0.0])
    pull = np.array([0.0005] * len(LINK) + [ridge] * len(E_RULES) + [0.0005])

    def f(p):
        z = X @ p[:-1] + p[-1]
        return float((w * (np.logaddexp(0, z) - y * z)).sum()) + float((pull * (p - prior) ** 2).sum()), \
            np.r_[X.T @ (w * (1 / (1 + np.exp(-z)) - y)), (w * (1 / (1 + np.exp(-z)) - y)).sum()] + 2 * pull * (p - prior)

    r = minimize(f, prior, jac=True, method="L-BFGS-B")
    p = r.x
    print("ezafe: loss", round(f(prior)[0], 4), "->", round(float(r.fun), 4), "samples", dict(Counter(s.lk)))
    h = X @ p[:-1] + p[-1] > 0
    for k in share:
        m = kinds == k
        if m.any():
            tp = (h[m] & (y[m] > 0)).sum()
            print(f"   {k}: P {100 * tp / max(1, h[m].sum()):.1f} R {100 * tp / max(1, y[m].sum()):.1f} (n={m.sum()})")
    return {n: round(float(v), 4) for n, v in zip(LINK, p)}, {n: round(float(v), 3) for n, v in zip(E_RULES, p[len(LINK):-1])}, round(float(p[-1]), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--correction", type=float, default=1.0, help="weight of the structural model's gated correction in the profile that has the model; "
                    "its part in the ezafe comes from \"ezafe_combiner\" in its meta.json")
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--share", default="running=1,human=1,machine=0.3,golden=0.7,apart=0.15,speech=0.7")
    ap.add_argument("--speech", type=Path, help="labels_dev.jsonl of tools/calibration: also fit to what was heard")
    ap.add_argument("--ridge", type=float, default=0.0008)
    a = ap.parse_args()
    share = {k: float(v) for k, v in (x.split("=") for x in a.share.split(","))}
    c = Compiler.load(structure="", shards=public_shards())
    c.structure = None
    s = collect(c, a.rows, a.speech)
    reading, r_rules = fit_readings(s, share, a.ridge)
    link, e_rules, bias = fit_links(s, share, a.ridge)
    profile = {"reading": reading | {"grammar": 1.0, "document": 0.7, "structure": 0.0}, "ezafe": link | {"grammar": 1.0, "structure": 0.0, "tree": 0.0},
               "ezafe_bias": bias, "temperature": 1.0, "rules": r_rules | e_rules}
    old = {"base": profile, "structure": profile | {"reading": profile["reading"] | {"structure": a.correction}}}
    a.out.write_text(json.dumps(old, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(profile, indent=1))


if __name__ == "__main__":
    main()
