"""Own-written sentences for homographs that HomoRich lacks -> training pickle + test list.

  python tools/structure/prep_own.py
Reads   DIR/data/own/own_homographs_{1,2}.tsv (group T: the last sentence of each (word, reading) block is a test item),
        own_homographs_z.tsv (group Z: test only; the model never sees these words as targets), readings.json
Writes  DIR/work/structure/own_train.pkl, own_test.json; appends the new token types and readings to data.pkl.
The sentences go through the engine (public lexicon, linear scorers), as at run time. A sentence whose gold sound
the lexicon does not offer is counted and left out.
"""
from __future__ import annotations
import collections, json, os, pickle, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/eval"), str(ROOT / "tools/passes")]
import sets as T
from public import public_shards
from pve.compiler import Compiler
from pve.passes.view import View, sound_of
from pve.structure import features as F
from pve.text import parse

S = str(T.S)
c = Compiler.load(structure=None, shards=public_shards())
D = pickle.load(open(S + "/work/structure/data.pkl", "rb"))
RD = json.load(open(S + "/data/own/readings.json", encoding="utf-8"))
tid = {t: i for i, t in enumerate(D["types"])}; wid = {w: i for i, w in enumerate(D["vocab"])}
rindex = {(r[0], r[1]): i for i, r in enumerate(D["readings"])}
n_types, n_read = len(D["types"]), len(D["readings"]); new_r = []
def type_id(t):
    if t not in tid: tid[t] = len(tid); D["types"].append(t)
    return tid[t]

def read(fn):
    out = collections.OrderedDict()
    for l in open(S + "/data/own/" + fn, encoding="utf-8"):
        if l.startswith("#") or not l.strip(): continue
        s, w, g = l.rstrip("\n").split("\t")
        out.setdefault((T.norm(w), g), []).append(s)
    return out

train = []; test = []; stat = collections.Counter()
for fn, grp in (("own_homographs_1.tsv", "T"), ("own_homographs_2.tsv", "T"), ("own_homographs_z.tsv", "Z")):
    for (w, g), sents in read(fn).items():
        variants = list(RD[w])
        for k, s in enumerate(sents):
            if grp == "Z" or k == len(sents) - 1:
                test.append(dict(s=s, target=w, gold=g, variants=variants, group=grp)); continue
            u = c.lexicon.annotate(parse(s)); done = False
            for sen in u.sentences:
                v = View(sen)
                i = T.find([t.form for t in v.tokens], w)
                if i is None: continue
                c.linear.score_words(v)
                t = v.tokens[i]; gi = sound_of(t.sounds, g)
                if gi < 0 or len(t.sounds) < 2: stat["gold sound not offered by the lexicon" if gi < 0 else "one sound only"] += 1; done = True; break
                rs = t.word.readings; rids = []; ext = []
                for snd in t.sounds:
                    q = (t.form, snd.key)
                    if q not in rindex:
                        pos, reg, gl, fe = F.describe([rs[j] for j in snd.readings])
                        rindex[q] = len(D["readings"]); D["readings"].append((t.form, snd.key, tuple(pos), reg, gl, fe)); new_r.append(snd.lex)
                    rids.append(rindex[q])
                    shp = [rs[j].scores["shape"] for j in snd.readings if "shape" in rs[j].scores]
                    ext.append(F.ext_feats(rs[snd.readings[0]].scores.get("word"), float(np.logaddexp.reduce(shp)) if shp else None))
                train.append((np.array([type_id(x) for x in F.stream(sen)], np.int64), t.at, rids, gi, np.array([x.lex for x in t.sounds], np.float32), np.stack(ext)))
                stat["train"] += 1; done = True; break
            if not done: stat["target not found"] += 1
new_t = D["types"][n_types:]
if new_t:
    D["type_chars"] = np.concatenate([D["type_chars"], np.stack([F.char_ids(t) for t in new_t]).astype(np.uint8)])
    D["type_wid"] = np.concatenate([D["type_wid"], np.array([wid.get(t, 1) for t in new_t], np.int32)])
if new_r:
    rr = D["readings"][n_read:]
    D["r_ph"] = np.concatenate([D["r_ph"], np.stack([F.phone_ids(r[1]) for r in rr]).astype(np.uint8)])
    D["r_feat"] = np.concatenate([D["r_feat"], np.stack([F.reading_feats(list(r[2]), r[3], bool(r[4]), r[5]) for r in rr])])
    D["r_gloss"] = np.concatenate([D["r_gloss"], np.stack([F.gloss_ids(r[4]) for r in rr]).astype(np.int32)])
    D["r_lex"] = np.concatenate([D["r_lex"], np.array(new_r, np.float32)])
    D["r_ident"] = np.concatenate([D["r_ident"], np.zeros(len(rr), np.int32)])
changed = bool(new_t or new_r)
for e in train:                                   # the sounds of a word with written sentences may be learned by heart
    for r in e[2]:
        if D["r_ident"][r] == 0: D["r_ident"][r] = D["r_ident"].max() + 1; changed = True
if changed:
    pickle.dump(D, open(S + "/work/structure/data.pkl.tmp", "wb"), protocol=4); os.replace(S + "/work/structure/data.pkl.tmp", S + "/work/structure/data.pkl")
pickle.dump(train, open(S + "/work/structure/own_train.pkl", "wb"))
json.dump(test, open(S + "/work/structure/own_test.json", "w"), ensure_ascii=False, indent=0)
print(dict(stat), "test items", dict(collections.Counter(t["group"] for t in test)), "new types", len(new_t), "new readings", len(new_r), "identity ids", int(D["r_ident"].max()))
