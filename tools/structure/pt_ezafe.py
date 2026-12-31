"""Train the ezafe head of the sense model on frozen encoder features (tools/structure/pt_feats.py).

  python tools/structure/pt_ezafe.py --feats FEATS.npz --out RUN_DIR [--epochs 6]

Input per word: its vector, the vector of the next word and the sentence vector; label: the ezafe derived from the
annotated phones of HomoRich (train rows; the dev rows of the feature file are the report). No treebank is used.
"""
from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
import torch
from torch import nn


class EzafeHead(nn.Module):
    def __init__(self, dim: int, d: int = 256):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(3 * dim, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, x):
        return self.f(x).squeeze(-1)


def prf(pred, gold):
    tp = float((pred & (gold == 1)).sum())
    p, r = tp / max(1, pred.sum()), tp / max(1, (gold == 1).sum())
    return f"P {100 * p:.1f} R {100 * r:.1f} F {200 * p * r / max(1e-9, p + r):.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=os.environ.get("PVE_SCRATCH", ""))
    ap.add_argument("--feats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.manual_seed(1)
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    with open(a.scratch + "/work/structure/data.pkl", "rb") as f:
        H = pickle.load(f)["hr"]
    Z = np.load(a.feats)
    sents, eo = Z["ez"], Z["ez_off"]
    W = Z["ez_vec"].astype(np.float32)
    nxt = np.concatenate([W[1:], np.zeros((1, W.shape[1]), np.float32)])
    last = eo[1:] - 1
    nxt[last] = 0.0                                             # the last word of a sentence has no next word
    sv = np.repeat(Z["ez_svec"].astype(np.float32), np.diff(eo), 0)
    X = torch.from_numpy(np.concatenate([W, nxt, sv], 1))
    y = np.concatenate([H["ez"][H["off"][s] : H["off"][s + 1]] for s in sents])
    dev = np.repeat(H["split"][sents] == 1, np.diff(eo))
    tr = np.flatnonzero(~dev & (y >= 0))
    dv = np.flatnonzero(dev & (y >= 0))
    Y = torch.from_numpy(y.astype(np.float32))
    net = EzafeHead(W.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    steps = a.epochs * (len(tr) // 512)
    print("train words", len(tr), "dev words", len(dv), f"ezafe share {float(y[tr].mean()):.3f}", flush=True)
    rng = np.random.default_rng(1)
    step = 0
    for ep in range(a.epochs):
        perm = rng.permutation(tr)
        for i in range(0, len(perm) - 511, 512):
            b = torch.from_numpy(perm[i : i + 512])
            loss = nn.functional.binary_cross_entropy_with_logits(net(X[b]), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            for g in opt.param_groups:
                g["lr"] = 1e-3 * min(1, step / 100) * max(0.05, 1 - step / steps)
        net.eval()
        with torch.no_grad():
            z = net(X[torch.from_numpy(dv)]).numpy()
        net.train()
        print("epoch", ep + 1, "dev", prf(z > 0, y[dv]), f"wrong at 0: added {((z > 0) & (y[dv] == 0)).sum()} missed {((z <= 0) & (y[dv] == 1)).sum()} of {(y[dv] == 1).sum()} ezafes", flush=True)
    torch.save({"model": net.state_dict(), "dim": W.shape[1]}, os.path.join(a.out, "ezafe.pt"))


if __name__ == "__main__":
    main()
