"""Out-of-fold scores of the linear scorers (pve.passes.linear: `word`, `shape`) for the reading samples of
tools/passes/prep.py, so that the structural model can take them as an input without trusting them too much.

    python tools/structure/oof_linear.py --prep DIR --out OUT.npz --fold 0 [--folds 2]

The rows of the training split are cut in `folds` parts by row number. The scorers are trained (same code and
settings as tools/passes/train.py) on the training rows outside part `fold` and then score: the training rows of
that part, and every dev/test row when fold == 0. Run it once per fold; tools/structure/prep.py joins the files.
Output per sample (row, tok): for each sound of the word, word = log-probability by the `word` scorer (nan when the
scorer has no class for the word), shape = log-probability by the `shape` scorer; both without the prior, as
`Linear.score_words` writes them at run time.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))
spec = importlib.util.spec_from_file_location("passes_train", HERE.parents[1] / "passes" / "train.py")
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
L = T.L

ap = argparse.ArgumentParser()
ap.add_argument("--prep", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--folds", type=int, default=2)
ap.add_argument("--least", type=int, default=12)
ap.add_argument("--word", default="22,0.12,0.35,1.0,4", help="bits,alpha,l1,l2,epochs (defaults of tools/passes/train.py)")
ap.add_argument("--shape", default="18,0.08,1.0,1.0,2")
a = ap.parse_args()

d = T.load_readings(a.prep)
n = len(d["gold"])
fold = (d["row"].astype(np.int64) * 2654435761 >> 7) % a.folds
fit = (d["split"] == 0) & (fold != a.fold)
out = ((d["split"] == 0) & (fold == a.fold)) | ((d["split"] != 0) & (a.fold == 0))
print("samples", n, "fit", int(fit.sum()), "score", int(out.sum()), flush=True)
# the words that get weights of their own are chosen on the rows that are fitted only
dfit = dict(d); dfit["split"] = np.where(fit, 0, 1)
stems, curated = T.choose_stems(dfit, a.least)
print("words with weights of their own", len(stems), flush=True)

W, Sh, base = [], [], []
for sig in d["sigs"]:
    t = T.fake(sig)
    cs = L.word_classes(t, stems)
    W.append((np.array([L.class_hash(c) for x in cs for c in x], np.uint64), np.repeat(np.arange(len(cs)), [len(x) for x in cs])))
    rs = [r for _, _, x in sig[2] for r in x]
    Sh.append((np.array([L.class_hash(c) for r in rs for c in r[0]], np.uint64), np.repeat(np.arange(len(rs)), [len(r[0]) for r in rs]),
               np.repeat(np.arange(len(sig[2])), [len(x) for _, _, x in sig[2]]), np.array([r[3] for r in rs], np.float32)))
    lex = np.array([s[1] for s in sig[2]], np.float32)
    c = curated.get(sig[0]) or next((curated[s] for s in (sig[1],) if s in curated), None)
    if c:
        total = sum(c.values())
        bal = np.log(np.array([(sum(k_ for k, k_ in c.items() if s[0] == k or (sig[0] not in curated and s[0].startswith(k))) + 0.5) / (total + 1.0) for s in sig[2]], np.float32))
    else:
        bal = np.log((np.exp(lex) + 0.3) / (1 + 0.3 * len(lex)))
    base.append((lex, bal))
has_word = np.array([len(x[0]) > 0 for x in W])
nsound = np.array([len(s[2]) for s in d["sigs"]], np.int64)


def batch(ids, m, use_word, learn):
    """one step of tools/passes/train.py `readings.batch`; returns the raw score of every candidate and its sample"""
    lens = d["ng"][ids] + (d["nw"][ids] if use_word else 0)
    F = np.zeros((len(ids), int(lens.max())), np.uint32)
    cls, rowof, owner, cand_of, off, gold_c, snds = [], [], [], [], [], [], []
    nc = 0
    for b, i in enumerate(ids):
        g = d["gram"][d["og"][i]: d["og"][i + 1]]
        F[b, : len(g)] = g
        if use_word:
            w = d["word"][d["ow"][i]: d["ow"][i + 1]]
            F[b, len(g): len(g) + len(w)] = w
        s = d["sig"][i]
        lex, bal = base[s]
        o = bal if d["kind"][i] else lex
        if use_word:
            c, own = W[s]; cand = len(lex); of = o; snd = np.arange(cand)
        else:
            c, own, snd, rl = Sh[s]; cand = len(rl); of = rl + (o - lex)[snd]
        cls.append(c); rowof.append(np.full(len(c), b)); owner.append(own + nc)
        cand_of.append(np.full(cand, b)); off.append(of); gold_c.append(snd == d["gold"][i]); snds.append(snd)
        nc += cand
    cls, rowof, owner = np.concatenate(cls), np.concatenate(rowof), np.concatenate(owner)
    cand_of, off, gold_c = np.concatenate(cand_of), np.concatenate(off), np.concatenate(gold_c)
    starts = np.flatnonzero(np.r_[True, cand_of[1:] != cand_of[:-1]])
    heavy = d["w"][ids][cand_of]

    def soft(z):
        z = z - np.maximum.reduceat(z, starts)[cand_of]
        e = np.exp(z)
        return e / np.add.reduceat(e, starts)[cand_of]

    def back(score):
        z = np.zeros(nc); z[: len(score)] = score
        z += off
        return (soft(z) - soft(np.where(gold_c, z, -1e3))) * heavy

    score = T.step(m, F[rowof], cls, owner, back, learn)
    full = np.zeros(nc); full[: len(score)] = score
    return np.log(soft(full) + 1e-12), cand_of, np.concatenate(snds), starts


res = {}
rng = np.random.default_rng(2)
for name, spec_, use_word in (("word", a.word, True), ("shape", a.shape, False)):
    bits, alpha, l1, l2, ep = spec_.split(",")
    m = T.Ftrl(int(bits), float(alpha), float(l1), float(l2))
    sel = np.flatnonzero(fit & (has_word[d["sig"]] if use_word else True))
    for e in range(int(ep)):
        t0 = time.time(); rng.shuffle(sel)
        for k in range(0, len(sel), 512): batch(sel[k: k + 512], m, use_word, True)
        print(name, "epoch", e + 1, "%.0fs" % (time.time() - t0), flush=True)
    ids = np.flatnonzero(out & (has_word[d["sig"]] if use_word else True))
    vals = np.full(int(nsound[d["sig"]].sum()), np.nan, np.float32)
    start_of = np.concatenate([[0], np.cumsum(nsound[d["sig"]])])
    ok = 0
    for k in range(0, len(ids), 512):
        b = ids[k: k + 512]
        lp, cand_of, snd, starts = batch(b, m, use_word, False)
        for j, i in enumerate(b):
            s, e_ = starts[j], (starts[j + 1] if j + 1 < len(starts) else len(lp))
            v = np.full(nsound[d["sig"][i]], -np.inf)
            np.logaddexp.at(v, snd[s:e_], lp[s:e_])
            vals[start_of[i]: start_of[i + 1]] = v
            ok += int(v.argmax() == d["gold"][i])
    print(name, "scored", len(ids), "argmax of the context score alone = gold: %.2f%%" % (100 * ok / max(1, len(ids))), flush=True)
    res[name] = vals
keep = np.flatnonzero(out)
start_of = np.concatenate([[0], np.cumsum(nsound[d["sig"]])])
idx = np.concatenate([np.arange(start_of[i], start_of[i + 1]) for i in keep])
np.savez(a.out, row=d["row"][keep], tok=d["tok"][keep], n=nsound[d["sig"]][keep].astype(np.int16), word=res["word"][idx], shape=res["shape"][idx])
print("written", a.out, flush=True)
