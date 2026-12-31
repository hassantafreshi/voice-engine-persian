"""Teacher -> own text. A model trained WITH the treebanks labels HomoRich (CC0) sentences with POS, head,
relation and ezafe probability; a student is then trained on HomoRich + these labels only (train.py --silver),
so that no treebank sentence is in the training data of the shipped weights.

  python tools/structure/label_silver.py TEACHER.pt OUT.npz [--n 120000]
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Net

from pve.structure import features as F

ap = argparse.ArgumentParser(); ap.add_argument("teacher"); ap.add_argument("out"); ap.add_argument("--n", type=int, default=120000)
ap.add_argument("--pos-conf", type=float, default=0.7); ap.add_argument("--arc-conf", type=float, default=0.5)
args = ap.parse_args()
torch.set_num_threads(1)
S = os.environ["PVE_SCRATCH"]
D = pickle.loads(Path(S + "/work/structure/data.pkl").read_bytes()); H = D["hr"]
c = torch.load(args.teacher, map_location="cpu", weights_only=False); net = Net(c["cfg"]); net.load_state_dict(c["model"]); net.eval()
TC = torch.from_numpy(D["type_chars"].astype(np.int64)); TW = torch.from_numpy(D["type_wid"].astype(np.int64))
off = H["off"]; n_tok = len(H["tok"])
pos = np.full(n_tok, -1, np.int8); head = np.full(n_tok, -1, np.int16); rel = np.zeros(n_tok, np.int8); ezp = np.full(n_tok, -1, np.float32)
rng = np.random.default_rng(7)
train = np.flatnonzero(H["split"] == 0); L = np.diff(off); train = train[L[train] <= 64]
sel = rng.choice(train, min(args.n, len(train)), replace=False); sel = sel[np.argsort(L[sel], kind="stable")]
t0 = time.time()
with torch.no_grad():
    for i in range(0, len(sel), 128):
        b = sel[i: i + 128]; T = int(L[b].max()); ids = np.zeros((len(b), T), np.int64)
        for k, s in enumerate(b): ids[k, : L[s]] = H["tok"][off[s]: off[s + 1]]
        mask = torch.from_numpy(ids > 0); uniq, inv = np.unique(ids, return_inverse=True)
        h = net.encode(TC[uniq], TW[uniq], torch.from_numpy(inv.reshape(ids.shape)), mask)
        ez, p, _ = net.token_heads(h); arc = net.arcs(h, mask); pa = torch.softmax(arc, -1); ah = pa.argmax(-1); r = net.rels(h, ah).argmax(-1)
        pp = torch.softmax(p, -1); pc, pi = pp.max(-1); ac = pa.max(-1).values; ezs = torch.sigmoid(ez)
        for k, s in enumerate(b):
            a, e = off[s], off[s + 1]; n = e - a
            pos[a:e] = np.where(pc[k, :n].numpy() >= args.pos_conf, pi[k, :n].numpy(), -1)
            head[a:e] = np.where(ac[k, :n].numpy() >= args.arc_conf, ah[k, :n].numpy(), -1); rel[a:e] = r[k, :n].numpy()
            is_punct = D["type_chars"][H["tok"][a:e], 0] >= F.CHAR_ID["."]
            ezp[a:e] = np.where(is_punct, -1, ezs[k, :n].numpy())
        if (i // 128) % 50 == 0: print(i, len(sel), "%.0fs" % (time.time() - t0), flush=True)
np.savez_compressed(args.out, pos=pos, head=head, rel=rel, ezp=ezp, sents=sel)
print("labelled sentences", len(sel), "tokens with pos", int((pos >= 0).sum()), "with head", int((head >= 0).sum()))
