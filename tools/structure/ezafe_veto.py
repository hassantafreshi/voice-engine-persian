"""Can the structural model veto wrong ezafes of the engine? Development split only (HomoRich dev, running text).

  python tools/structure/ezafe_veto.py WEIGHTS_DIR [--n 2500] [--speech labels_dev.jsonl]

With --speech the labels are those heard in recordings (development split, pve.calibrate), and a three-input
logistic combiner (engine logit, model logit, tree link) is cross-validated over sentences.

The engine decides as it does today (the weights of the model are 0). For every word where it says "ezafe" the
label derived from the annotated phones says whether that is right; the table shows what a veto by the model's ezafe
logit, and by its dependency output (nothing after the word hangs on it), would do.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/eval"), str(ROOT / "tools/passes")]
import sets as T
from prep import gold
from public import public_shards
from pve.compiler import Compiler
from pve.passes.view import View
from pve.structure import StructuralModel
ap = argparse.ArgumentParser(); ap.add_argument("weights"); ap.add_argument("--n", type=int, default=2500); ap.add_argument("--speech", default=""); a = ap.parse_args()
c = Compiler.load(structure=None, shards=public_shards()); c.structure = StructuralModel(a.weights)
w = c.weights["base"]; w.reading = dict(w.reading, structure=0.0); w.ezafe = dict(w.ezafe, structure=0.0); c.weights["structure"] = w
def sites(u, label):
    """label(k, token) -> 1/0/-1 for the k-th spoken word"""
    k = 0
    for s in u.sentences:
        v = View(s)
        for i, t in enumerate(v.tokens):
            ez = label(k, t); k += 1
            if ez < 0 or t.word.ezafe_hard is not None or "structure" not in t.word.ezafe_logit: continue
            linked = False                  # an ezafe links a head to what follows: the next word, or the head of its phrase, depends on this word
            if i + 1 < len(v.tokens):
                j = v.tokens[i + 1].at; hops = 0
                while j >= 0 and hops < 4:
                    if s.words[j].head == t.at: linked = True; break
                    if s.words[j].head <= t.at: break
                    j = s.words[j].head; hops += 1
            R.append((bool(t.word.ezafe.value), ez, t.word.ezafe_logit["structure"], linked, w.link(t.word.ezafe_logit), len(TEXTS)))
R = []; TEXTS = []; SRC = []
if a.speech:
    import json, collections
    by = collections.defaultdict(dict)
    for line in open(a.speech, encoding="utf-8"):
        d = json.loads(line)
        if d.get("ezafe") in (0, 1) and d.get("weight", 1.0) >= 0.8: by[d["text"]][d["word"]] = (d["ezafe"], d["spelling"])
    lost = 0
    for text, lab in by.items():
        u = c.compile(text); TEXTS.append(text)
        def label(k, t):
            x = lab.get(k)
            if x is None: return -1
            return x[0] if x[1] == t.form or x[1] == t.word.text else -2
        n0 = len(R); sites(u, label)
        lost += len(lab) - (len(R) - n0)
    print("speech labels used", len(R), "not matched to a word or hard", lost)
    SRC += ["speech"] * len(R)
if True:
    for r in [r for r in T.homorich_rows("dev") if r["src"] in ("ManaTTS", "CommonVoice") and r["al"]][: a.n]:
        u = c.compile(r["g"]); TEXTS.append(r["g"])
        toks = [t for s in u.sentences for t in View(s).tokens]
        if len(toks) != len(r["pw"]): continue
        gl = [gold(t, p)[1] for t, p in zip(toks, r["pw"])]
        sites(u, lambda k, t: gl[k])
    SRC += ["homorich"] * (len(R) - len(SRC))
SRC = np.array(SRC)
E_, G, Z, L, ZE, TX = (np.array([r[i] for r in R]) for i in range(6))
def prf(pred):
    tp = (pred & (G == 1)).sum(); return "P %.1f R %.1f F %.1f (says ezafe %d, wrong %d, missed %d)" % (100 * tp / max(1, pred.sum()), 100 * tp / max(1, (G == 1).sum()), 200 * tp / max(1, pred.sum() + (G == 1).sum()), pred.sum(), (pred & (G == 0)).sum(), (~pred & (G == 1)).sum())
print("sites", len(G), "with ezafe", int((G == 1).sum()))
print("engine today                 ", prf(E_))
print("model head alone (logit > 0) ", prf(Z > 0))
for th in (-4, -3, -2, -1, 0):
    print("engine, vetoed when the model's logit < %2d:" % th, prf(E_ & (Z >= th)))
print("engine, vetoed when the tree does not link the next word:", prf(E_ & L))
print("engine, vetoed when logit < -1 AND no link:", prf(E_ & ~((Z < -1) & ~L)))
fp = E_ & (G == 0); tp = E_ & (G == 1)
print("wrong engine ezafes: model logit median %.2f, share below 0: %.1f%%; right ones: median %.2f, share below 0: %.1f%%" % (np.median(Z[fp]), 100 * (Z[fp] < 0).mean(), np.median(Z[tp]), 100 * (Z[tp] < 0).mean()))
print("wrong engine ezafes with a link in the model's tree: %.1f%%; right ones: %.1f%%" % (100 * L[fp].mean(), 100 * L[tp].mean()))
# a combiner of the three, cross-validated over sentences; each source weighs the same in the fit
import json
def prf_on(pred, m):
    tp = (pred & (G == 1) & m).sum(); return "P %.1f R %.1f F %.1f (n=%d ezafes)" % (100 * tp / max(1, (pred & m).sum()), 100 * tp / max(1, ((G == 1) & m).sum()), 200 * tp / max(1, (pred & m).sum() + ((G == 1) & m).sum()), ((G == 1) & m).sum())
SW = np.ones(len(G))
for k in set(SRC.tolist()): SW[SRC == k] = len(G) / (SRC == k).sum()
def fit(X, tr):
    wv = np.zeros(X.shape[1])
    for _ in range(400):
        p_ = 1 / (1 + np.exp(-X[tr] @ wv)); wv -= 0.3 * (X[tr].T @ ((p_ - G[tr]) * SW[tr]) / SW[tr].sum() + 1e-3 * wv)
    return wv
X = np.stack([ZE, Z, L.astype(float), np.ones(len(G))], 1); X2 = X[:, [0, 3]]
pred = np.zeros(len(G), bool); pred2 = np.zeros(len(G), bool)
for f in range(5):
    tr = TX % 5 != f
    pred[~tr] = X[~tr] @ fit(X, tr) > 0; pred2[~tr] = X2[~tr] @ fit(X2, tr) > 0
for k in sorted(set(SRC.tolist())):
    m = SRC == k
    print(f"{k:9s} engine today: {prf_on(E_, m)} | engine logit rescaled: {prf_on(pred2, m)} | combiner: {prf_on(pred, m)}   (5 folds over sentences)")
wv = fit(X, np.ones(len(G), bool))
comb = {"logit": "w_engine * engine + w_model * model + w_link * link + bias; ezafe when > 0",
        "engine": "Weights.link(word.ezafe_logit) of the profile without the model (linear tagger, grammar, bias)",
        "model": "word.ezafe_logit['structure'] (calibrated)",
        "link": "1 when, in the model's tree, the next spoken word depends on this word, directly or through at most 3 heads to its right (Word.head); else 0",
        "w_engine": round(float(wv[0]), 3), "w_model": round(float(wv[1]), 3), "w_link": round(float(wv[2]), 3), "bias": round(float(wv[3]), 3),
        "fitted_on": {k: int((SRC == k).sum()) for k in sorted(set(SRC.tolist()))}}
print("combiner", json.dumps(comb, ensure_ascii=False))
mp = Path(a.weights) / "meta.json"; meta = json.loads(mp.read_text("utf-8")); meta["ezafe_combiner"] = comb; mp.write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
