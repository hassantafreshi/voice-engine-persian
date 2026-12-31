"""Own-written sentences for homographs that HomoRich lacks -> training pickle, development and test lists.

  python tools/structure/prep_own.py [--scorers DIR]
Reads   DIR/data/own/own_homographs_{1,2}.tsv (group T: the last sentence of each (word, reading) block is a test item),
        own_homographs_z.tsv (group Z: test only; the model never sees these words as targets), readings.json,
        senses/sentences_*.jsonl and, when present, train2/sentences_*.jsonl, train{3,4}/final_*.jsonl
Writes  DIR/work/structure/own_train.pkl (training and development items; the last three fields: development or not, fold, source), own_dev.json,
        own_test.json; appends the new token types and readings to data.pkl.
A fifth of the sentences of every (word, reading) is the development set of the words HomoRich hardly covers; at
least one sentence stays for training, and a text that is in it is in no training item, whatever its target word.
When DIR/data/own/folds.json ({text: fold}) exists, its fold 4 is that fifth and texts it does not list are left out:
the linear scorers, whose scores are an input here, must have held out the same sentences.
"occurrence" in the files counts from 1. With --scorers (tools/structure/oof_scorers.py) a training sentence is scored
by the linear scorers that never saw its fold, any other one by those of the engine.
The sentences go through the engine (public lexicon, linear scorers), as at run time. A sentence whose gold sound
the lexicon does not offer is counted and left out.
"""
from __future__ import annotations

import collections
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/eval"), str(ROOT / "tools/passes")]
import sets as T
from public import public_shards

from pve.compiler import Compiler
from pve.passes.linear import Linear
from pve.passes.view import View, sound_of
from pve.structure import features as F
from pve.text import parse

S = str(T.scratch())
c = Compiler.load(structure="", shards=public_shards())
D = pickle.loads(Path(S + "/work/structure/data.pkl").read_bytes())
RD = json.loads(Path(S + "/data/own/readings.json").read_text("utf-8"))
tid = {t: i for i, t in enumerate(D["types"])}; wid = {w: i for i, w in enumerate(D["vocab"])}
rindex = {(r[0], r[1]): i for i, r in enumerate(D["readings"])}
n_types, n_read = len(D["types"]), len(D["readings"]); new_r: list[float] = []; new_s: list[bool] = []
def type_id(t):
    if t not in tid: tid[t] = len(tid); D["types"].append(t)
    return tid[t]

def read(fn):
    out = collections.OrderedDict()
    for l in filter(None, Path(S + "/data/own/" + fn).read_text("utf-8").split("\n")):
        if l.startswith("#") or not l.strip(): continue
        s, w, g = l.rstrip("\n").split("\t")
        out.setdefault((T.norm(w), g), []).append(s)
    return out

train: list[tuple] = []; test = []; dev_items: list[dict] = []; todo: list[tuple] = []; absent: collections.Counter = collections.Counter(); stat: collections.Counter = collections.Counter()
scorer_dir = Path(sys.argv[sys.argv.index("--scorers") + 1]) if "--scorers" in sys.argv else None
PARTS = {int(p.stem.split("_")[1]): Linear(p) for p in sorted(scorer_dir.glob("scorers_*.npz"))} if scorer_dir else {}
def add(s, w, g, occurrence=0, dev=False, source="", fold=-1):
    """one written sentence with its target word and the sound that is right -> an item"""
    u = c.lexicon.annotate(parse(s)); seen = 0
    for sen in u.sentences:
        v = View(sen)
        hits = [i for i, t in enumerate(v.tokens) if t.form.replace(F.ZW, "") == w.replace(F.ZW, "")]
        if not hits:
            i = T.find([t.form for t in v.tokens], w); hits = [] if i is None else [i]
        if len(hits) + seen <= occurrence: seen += len(hits); continue
        i = hits[occurrence - seen]
        PARTS.get(fold, c.linear).score_words(v)
        t = v.tokens[i]; gi = sound_of(t.sounds, g)
        if gi < 0 or len(t.sounds) < 2: absent[f"{t.form}={g}"] += 1; stat["gold sound not offered by the lexicon" if gi < 0 else "one sound only"] += 1; return
        rs = t.word.readings; rids = []; ext = []
        has = F.sense_flags(rs, [x.readings for x in t.sounds])
        for snd, h in zip(t.sounds, has):
            q = (t.form, snd.key)
            if q not in rindex:
                pos, reg, gl, fe = F.describe([rs[j] for j in snd.readings])
                rindex[q] = len(D["readings"]); D["readings"].append((t.form, snd.key, tuple(pos), reg, gl, fe)); new_r.append(snd.lex); new_s.append(h)
            rids.append(rindex[q])
            shp = [rs[j].scores["shape"] for j in snd.readings if "shape" in rs[j].scores]
            ext.append(F.ext_feats(rs[snd.readings[0]].scores.get("word"), float(np.logaddexp.reduce(shp)) if shp else None))
        train.append((np.array([type_id(x) for x in F.stream(sen)], np.int64), t.at, rids, gi, np.array([x.lex for x in t.sounds], np.float32), np.stack(ext), dev, fold, source))
        if dev: dev_items.append({"s": s, "target": w, "gold": g, "occurrence": occurrence, "source": source})
        stat["development" if dev else "train"] += 1; return
    stat["target not found"] += 1

for fn, grp in (("own_homographs_1.tsv", "T"), ("own_homographs_2.tsv", "T"), ("own_homographs_z.tsv", "Z")):
    for (w, g), sents in read(fn).items():
        variants = list(RD[w])
        for k, s in enumerate(sents):
            if grp == "Z" or k == len(sents) - 1: test.append({"s": s, "target": w, "gold": g, "variants": variants, "group": grp})
            else: todo.append((s, w, g, 0, "homographs"))
# sentences written for the sense inventory (data/own/senses/sentences_*.jsonl): never those of the words in --skip-words
import glob
import zlib

skip = set(json.loads(Path(sys.argv[sys.argv.index("--skip-words") + 1]).read_text("utf-8"))) if "--skip-words" in sys.argv else set()
ztest = {t["target"] for t in test if t["group"] == "Z"}          # the Z words stay without any training sentence
overlap = set()
if os.path.exists(S + "/data/own/overlap.json"):
    o = json.loads(Path(S + "/data/own/overlap.json").read_text("utf-8")); overlap = set(o if isinstance(o, list) and (not o or isinstance(o[0], str)) else [x.get("text", "") for x in o] if isinstance(o, list) else o.keys())
for fn in sorted(glob.glob(S + "/data/own/senses/sentences_*.jsonl")) + sorted(glob.glob(S + "/data/own/train2/sentences_*.jsonl")) + sorted(glob.glob(S + "/data/own/train[34]/final_*.jsonl")):
    for line in filter(None, Path(fn).read_text("utf-8").split("\n")):
        d = json.loads(line)
        if d["word"] in skip or d["word"].split(F.ZW)[0] in skip or d["text"] in overlap or T.norm(d["word"]) in ztest: stat["skipped (held-out word, Z word or overlap)"] += 1; continue
        todo.append((d["text"], T.norm(d["word"]), d["phones"], int(d.get("occurrence") or 1) - 1, Path(fn).parent.name))
crc = lambda x: zlib.crc32(x.encode("utf-8"))
groups = collections.defaultdict(set)
for s, w, g, _, _ in todo: groups[(w, g)].add(s)
dev_texts = set()
shared = Path(S + "/data/own/folds.json")               # {text: fold} of the linear scorers: fold 4 is held out there too
FOLD = json.loads(shared.read_text("utf-8")) if shared.exists() else {}
if FOLD:
    dev_texts = {s for s, k in FOLD.items() if k == 4}
    stat["not in folds.json, left out"] = sum(x[0] not in FOLD for x in todo); todo = [x for x in todo if x[0] in FOLD]
for (w, g), texts in sorted(groups.items()) if not FOLD else ():
    k = min(int(len(texts) / 5 + crc(w + "|" + g) / 2**32), len(texts) - 1)         # a fifth on average, also of small groups
    dev_texts.update(sorted(texts, key=lambda s: (crc(s), s))[:k])
done = set()
for s, w, g, occ, source in todo:
    if (s, w, g, occ) in done: stat["written twice"] += 1; continue
    done.add((s, w, g, occ)); add(s, w, g, occ, s in dev_texts, source, FOLD.get(s, -1))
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
    D["r_sense"] = np.concatenate([D["r_sense"], np.array(new_s, dtype=np.bool_)])
    D["r_ident"] = np.concatenate([D["r_ident"], np.zeros(len(rr), np.int32)])
changed = bool(new_t or new_r)
for e in (x for x in train if not x[6]):          # the sounds of a word with written sentences may be learned by heart
    for r in e[2]:
        if D["r_ident"][r] == 0: D["r_ident"][r] = D["r_ident"].max() + 1; changed = True
if changed:
    Path(S + "/work/structure/data.pkl.tmp").write_bytes(pickle.dumps(D, protocol=4)); os.replace(S + "/work/structure/data.pkl.tmp", S + "/work/structure/data.pkl")
Path(S + "/work/structure/own_train.pkl").write_bytes(pickle.dumps(train))
Path(S + "/work/structure/own_dev.json").write_text(json.dumps(dev_items, ensure_ascii=False, indent=0), "utf-8")
Path(S + "/work/structure/own_test.json").write_text(json.dumps(test, ensure_ascii=False, indent=0), "utf-8")
print(dict(stat), "test items", dict(collections.Counter(t["group"] for t in test)), "new types", len(new_t), "new readings", len(new_r), "identity ids", int(D["r_ident"].max()))
print("readings of written sentences that the lexicon does not offer as a choice:", " ".join(f"{k}:{n}" for k, n in absent.most_common()))
