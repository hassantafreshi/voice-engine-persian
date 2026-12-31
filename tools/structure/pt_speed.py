"""Cost of fine-tuning a pretrained encoder on this machine: sentences per second, forward and backward, one thread.

  python tools/structure/pt_speed.py [--model e5-small] [--top 2]      # --top N: only the top N layers are trained (0: all)
Uses real HomoRich sentences and a dummy loss; it measures cost, not accuracy.
"""
from __future__ import annotations

import argparse
import os
import pickle
import time
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--model", default="e5-small"); ap.add_argument("--top", type=int, default=2); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--steps", type=int, default=12)
a = ap.parse_args(); S = os.environ["PVE_SCRATCH"]
MODELS = {"distilbert-fa": "HooshvareLab/distilbert-fa-zwnj-base", "e5-small": "intfloat/multilingual-e5-small"}
os.environ["HF_HOME"] = S + "/models/hf"; os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import AutoModel, AutoTokenizer

torch.set_num_threads(1)
tok = AutoTokenizer.from_pretrained(MODELS[a.model]); model = AutoModel.from_pretrained(MODELS[a.model]).train()
layers = model.encoder.layer if hasattr(model, "encoder") else model.transformer.layer
if a.top:
    for p in model.parameters(): p.requires_grad = False
    for l in layers[-a.top:]:
        for p in l.parameters(): p.requires_grad = True
D = pickle.loads(Path(S + "/work/structure/data.pkl").read_bytes()); H = D["hr"]; off = H["off"]
sents = [[D["types"][t] for t in H["tok"][off[s]: off[s + 1]]] for s in range(2000, 2000 + a.bs * (a.steps + 2))]
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5); ts = []
for i in range(a.steps + 2):
    enc = tok(sents[i * a.bs: (i + 1) * a.bs], is_split_into_words=True, return_tensors="pt", padding=True, truncation=True, max_length=128)
    t0 = time.perf_counter()
    hs = model(**enc).last_hidden_state         # autograd builds no graph below the first trainable layer
    loss = hs.pow(2).mean(); opt.zero_grad(); loss.backward(); opt.step(); ts.append(time.perf_counter() - t0)
t = float(np.median(ts[2:]))
print(f"{a.model} top={a.top or 'all'} trainable {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f}M of {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M: {a.bs / t:.1f} sentences/s, {t:.2f} s per step of {a.bs}")
