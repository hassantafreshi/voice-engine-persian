"""Frozen pretrained-encoder features for the scratch-versus-pretrained experiment (run C; experiment code, not shipped).

  python tools/structure/pt_feats.py --model e5-small --train 30000 --out FEATS.npz

For the development sentences that train.py reports on and a random sample of training sentences with a curated
target: the vector of each ambiguous word that has a reading label (mean of its sub-word states), the mean vector
of the sentence, and one vector per candidate reading from its description ("word (POS): gloss").
"""
from __future__ import annotations
import argparse, os, pickle, sys, time
import numpy as np, torch
ap = argparse.ArgumentParser()
ap.add_argument("--scratch", default=os.environ.get("PVE_SCRATCH", "/tmp/claude-0/s/287057087961/scratchpad"))
ap.add_argument("--model", default="e5-small")
ap.add_argument("--train", type=int, default=30000)
ap.add_argument("--dev", type=int, default=4000)
ap.add_argument("--out", required=True)
a = ap.parse_args()
S = a.scratch
MODELS = {"distilbert-fa": "HooshvareLab/distilbert-fa-zwnj-base", "e5-small": "intfloat/multilingual-e5-small"}
os.environ["HF_HOME"] = S + "/models/hf"; os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import AutoModel, AutoTokenizer
torch.set_num_threads(1)
tok = AutoTokenizer.from_pretrained(MODELS[a.model]); model = AutoModel.from_pretrained(MODELS[a.model]).eval()
D = pickle.load(open(S + "/work/structure/data.pkl", "rb")); H = D["hr"]; off = H["off"]; hlen = np.diff(off)
rng = np.random.default_rng(1)
dev = np.flatnonzero(H["split"] == 1); dev = dev[hlen[dev] <= 64][: a.dev]
has_tgt = np.zeros(len(H["split"]), bool); has_tgt[H["g_sent"][H["g_kind"] == 0]] = True
tr = np.flatnonzero((H["split"] == 0) & has_tgt & (hlen <= 64)); tr = rng.choice(tr, min(a.train, len(tr)), replace=False)
sents = np.concatenate([dev, np.sort(tr)])
order = np.argsort(H["g_sent"], kind="stable"); gstart = np.searchsorted(H["g_sent"][order], np.arange(len(H["split"]) + 1))
pre = "query: " if a.model.startswith("e5") else ""

@torch.no_grad()
def embed(texts, word_lists=None):
    enc = tok(texts if word_lists is None else word_lists, is_split_into_words=word_lists is not None, return_tensors="pt", padding=True, truncation=True, max_length=128)
    hs = model(**enc).last_hidden_state; m = enc["attention_mask"].unsqueeze(-1).float()
    return enc, hs.numpy(), ((hs * m).sum(1) / m.sum(1)).numpy()

g_ids, g_vec, s_vec = [], [], []; t0 = time.time()
for i in range(0, len(sents), 32):
    b = sents[i: i + 32]
    words = [[D["types"][t] for t in H["tok"][off[s]: off[s + 1]]] for s in b]
    if pre: words = [[pre.strip()] + w for w in words]
    enc, hs, mean = embed(None, words)
    for k, s in enumerate(b):
        wid = np.array([-1 if w is None else w for w in enc.word_ids(k)])
        for g in order[gstart[s]: gstart[s + 1]]:
            sel = wid == H["g_tok"][g] + (1 if pre else 0)
            if sel.any(): g_ids.append(g); g_vec.append(hs[k][sel].mean(0)); s_vec.append(mean[k])
    if i % 3200 == 0: print(i, len(sents), "%.0fs" % (time.time() - t0), flush=True)
g_ids = np.array(g_ids)
rids = np.unique(np.concatenate([D["csets"][c] for c in np.unique(H["g_cset"][g_ids])]))
texts = []
for r in rids:
    form, key, pos, reg, gloss, feats = D["readings"][r]
    texts.append(("query: " if pre else "") + f"{form} ({' '.join(pos)}): {gloss}")
r_vec = np.concatenate([embed(texts[i: i + 64])[2] for i in range(0, len(texts), 64)])
np.savez(a.out, g=g_ids, g_vec=np.stack(g_vec).astype(np.float16), s_vec=np.stack(s_vec).astype(np.float16), rids=rids, r_vec=r_vec.astype(np.float16), dev=dev, train=tr)
print("written", a.out, len(g_ids), "groups", len(rids), "readings", "%.0fs" % (time.time() - t0))
