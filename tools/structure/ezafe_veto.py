"""Can the structural model veto wrong ezafes of the engine? Development split only (HomoRich dev, running text).

  python tools/structure/ezafe_veto.py WEIGHTS_DIR [--n 2500] [--speech labels_dev.jsonl]

With --speech the labels are those heard in recordings (development split, pve.calibrate), and a three-input
combiner (engine logit, model logit, tree link) is cross-validated over sentences.

The engine decides as it does today (the weights of the model are 0). For every word where it says "ezafe" the
label derived from the annotated phones says whether that is right; the table shows what a veto by the model's ezafe
logit, and by its dependency output (nothing after the word hangs on it), would do.
"""
from __future__ import annotations

import argparse
import sys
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

ap = argparse.ArgumentParser(); ap.add_argument("weights"); ap.add_argument("--n", type=int, default=2500); ap.add_argument("--speech", default=""); ap.add_argument("--write", type=int, default=1, help="0: do not write the combiner to meta.json")
a = ap.parse_args()
c = Compiler.load(structure="", shards=public_shards()); c.structure = StructuralModel(a.weights)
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
R: list[tuple] = []; TEXTS: list[str] = []; sources: list[str] = []
if a.speech:
    import collections
    import json
    by: collections.defaultdict = collections.defaultdict(dict)
    for line in filter(None, Path(a.speech).read_text("utf-8").split("\n")):
        d = json.loads(line)
        if d.get("ezafe") in (0, 1) and d.get("weight", 1.0) >= 0.8: by[d["text"]][d["word"]] = (d["ezafe"], d["spelling"])
    lost = 0
    for text, lab in by.items():
        u = c.compile(text); TEXTS.append(text)
        def label(k, t):
            x = lab.get(k)  # noqa: B023 - called inside this iteration only
            if x is None: return -1
            return x[0] if x[1] == t.form or x[1] == t.word.text else -2
        n0 = len(R); sites(u, label)
        lost += len(lab) - (len(R) - n0)
    print("speech labels used", len(R), "not matched to a word or hard", lost)
    sources += ["speech"] * len(R)
if True:
    for r in [r for r in T.homorich_rows("dev") if r["src"] in ("ManaTTS", "CommonVoice") and r["al"]][: a.n]:
        u = c.compile(r["g"]); TEXTS.append(r["g"])
        toks = [t for s in u.sentences for t in View(s).tokens]
        if len(toks) != len(r["pw"]): continue
        gl = [gold(t, p)[1] for t, p in zip(toks, r["pw"])]  # type: ignore[operator]
        sites(u, lambda k, t, gl=gl: gl[k])
    sources += ["homorich"] * (len(R) - len(sources))
SRC = np.array(sources)
E_, G, Z, L, ZE, TX = (np.array([r[i] for r in R]) for i in range(6))
def prf(pred):
    tp = (pred & (G == 1)).sum(); return f"P {100 * tp / max(1, pred.sum()):.1f} R {100 * tp / max(1, (G == 1).sum()):.1f} F {200 * tp / max(1, pred.sum() + (G == 1).sum()):.1f} (says ezafe {pred.sum()}, wrong {(pred & (G == 0)).sum()}, missed {(~pred & (G == 1)).sum()})"
print("sites", len(G), "with ezafe", int((G == 1).sum()))
print("engine today                 ", prf(E_))
print("model head alone (logit > 0) ", prf(Z > 0))
for th in (-4, -3, -2, -1, 0):
    print(f"engine, vetoed when the model's logit < {th:2d}:", prf(E_ & (Z >= th)))
print("engine, vetoed when the tree does not link the next word:", prf(E_ & L))
print("engine, vetoed when logit < -1 AND no link:", prf(E_ & ~((Z < -1) & ~L)))
fp = E_ & (G == 0); tp = E_ & (G == 1)
print(f"wrong engine ezafes: model logit median {np.median(Z[fp]):.2f}, share below 0: {100 * (Z[fp] < 0).mean():.1f}%; right ones: median {np.median(Z[tp]):.2f}, share below 0: {100 * (Z[tp] < 0).mean():.1f}%")
print(f"wrong engine ezafes with a link in the model's tree: {100 * L[fp].mean():.1f}%; right ones: {100 * L[tp].mean():.1f}%")
# combiners, cross-validated over sentences: log-odds = engine + r * model + l * link + b. The engine keeps the weight 1,
# so that its grammar rules count as much as without the model. Chosen for the fewest errors of both kinds together (added
# + missed) in running text, among the settings where no source gets more added ezafes, and the heard labels not more
# errors, than the engine makes there today
import json


def count(pred, m):
    tp = (pred & (G == 1) & m).sum()
    add, miss = (pred & (G == 0) & m).sum(), (~pred & (G == 1) & m).sum()
    return f"P {100 * tp / max(1, (pred & m).sum()):.1f} R {100 * tp / max(1, ((G == 1) & m).sum()):.1f} F {200 * tp / max(1, (pred & m).sum() + ((G == 1) & m).sum()):.1f}, added {add} + missed {miss} = {add + miss}"


MODEL, LINK, BIAS = np.arange(0, 0.61, 0.05), np.arange(0, 1.01, 0.25), np.arange(-1.5, 1.01, 0.05)


def fit(rs, ls, tr):
    yes, src = G[tr] == 1, SRC[tr]
    kinds = sorted(set(src.tolist()))
    today = {k: ((E_[tr] & ~yes)[src == k].sum(), (E_[tr] != yes)[src == k].sum()) for k in kinds}
    best = ((0.0, 0.0), 0.0, 0.0, 0.0)
    first = (np.inf, 0.0)
    for r in rs:
        for l in ls:
            z = ZE[tr] + r * Z[tr] + l * L[tr]
            for b in BIAS:
                p_ = z + b > 0
                add = {k: (p_ & ~yes)[src == k].sum() for k in kinds}
                bad = {k: (p_ != yes)[src == k].sum() for k in kinds}
                over = sum(max(0, add[k] - today[k][0]) for k in kinds) + (max(0, bad["speech"] - today["speech"][1]) if "speech" in kinds else 0)
                v = (float(over), float(bad["homorich"]))
                if v < first: first, best = v, (v, float(r), float(l), float(b))
    return best[1:]


NONE = np.zeros(1)
SETS = {"engine logit, threshold moved": (NONE, NONE), "engine + model": (MODEL, NONE), "engine + model + link": (MODEL, LINK if L.any() else NONE)}
print("engine today:", " | ".join(f"{k}: {count(E_, SRC == k)} of {int(((G == 1) & (SRC == k)).sum())} ezafes" for k in sorted(set(SRC.tolist()))))
print("model head alone:", " | ".join(f"{k}: {count(Z > 0, SRC == k)}" for k in sorted(set(SRC.tolist()))))
full = {}
for name, (rs, ls) in SETS.items():
    pred = np.zeros(len(G), bool)
    for f in range(5):
        tr = TX % 5 != f
        r_, l_, b_ = fit(rs, ls, tr)
        pred[~tr] = (ZE + r_ * Z + l_ * L + b_)[~tr] > 0
    full[name] = r_, l_, b_ = fit(rs, ls, np.ones(len(G), bool))
    for how, q in (("5 folds over sentences", pred), ("on all", ZE + r_ * Z + l_ * L + b_ > 0)):
        print(f"{name} ({how}):", " | ".join(f"{k}: {count(q, SRC == k)}" for k in sorted(set(SRC.tolist()))), "model, link, bias", np.round(full[name], 2).tolist())
wv = full["engine + model + link"]
wn = full["engine + model"]
comb = {"logit": "w_engine * engine + w_model * model + w_link * link + bias; ezafe when > 0",
        "engine": "Weights.link(word.ezafe_logit) of the profile without the model (linear tagger, grammar, bias)",
        "model": "word.ezafe_logit['structure'] (calibrated)",
        "link": "1 when, in the model's tree, the next spoken word depends on this word, directly or through at most 3 heads to its right (Word.head); else 0",
        "w_engine": 1.0, "w_model": round(wv[0], 3), "w_link": round(wv[1], 3), "bias": round(wv[2], 3),
        "fitted_on": {k: int((SRC == k).sum()) for k in sorted(set(SRC.tolist()))}, "fitted_for": "fewest errors in running text, added + missed, with no more added ezafes than the engine on any source and no more errors on heard labels"}
no_tree = {"w_engine": 1.0, "w_model": round(wn[0], 3), "w_link": 0.0, "bias": round(wn[2], 3)}
print("combiner", json.dumps(comb, ensure_ascii=False))
print("combiner without the tree", json.dumps(no_tree))
if a.write:
    mp = Path(a.weights) / "meta.json"
    meta = json.loads(mp.read_text("utf-8"))
    meta["ezafe_combiner"] = comb if meta.get("tree", True) else dict(comb, **no_tree)
    meta["ezafe_combiner_without_tree"] = no_tree
    mp.write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
