"""Pack a trained sense model into the directory the engine loads (pve.structure.sense).

  python tools/structure/pt_export.py --run RUN_DIR --feats FEATS.npz --encoder ENC_DIR --out WEIGHTS_DIR [--tree SCRATCH_MODEL_DIR]

RUN_DIR holds final.pt (pt_train.py) and optionally ezafe.pt (pt_ezafe.py). Written: encoder.onnx, the tokenizer
model, structure.onnx (reading head), ezafe.onnx, glosses.npz, meta.json, model.pt (for the parity test), and with
--tree a copy of a from-scratch model that supplies POS and dependencies (its training used the UD treebanks).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[2] / "src"), str(HERE.parent)]
from pt_ezafe import EzafeHead
from pt_train import N_FLAG, Head

from pve.structure import features as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=os.environ.get("PVE_SCRATCH", ""))
    ap.add_argument("--run", required=True)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tree", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.scratch + "/work/structure/data.pkl", "rb") as f:
        D = pickle.load(f)
    ck = torch.load(os.path.join(a.run, "final.pt"), map_location="cpu", weights_only=False)
    net = Head(ck["dim"], ck["n_ident"])
    net.load_state_dict(ck["model"])
    net.eval()
    dim = ck["dim"]
    n = 5
    ex = (torch.randn(n, 2 * dim), torch.randn(n, dim), torch.zeros(n, F.N_RFEAT), torch.zeros(n, N_FLAG), torch.zeros(n, dtype=torch.long))
    names = ["ctx", "rv", "rf", "flags", "rid"]
    torch.onnx.export(net, ex, os.path.join(a.out, "structure.onnx"), input_names=names, output_names=["net", "corr"],
                      dynamic_axes={k: {0: "n"} for k in [*names, "net", "corr"]}, opset_version=17, dynamo=False)
    state = {"head": ck["model"], "dim": dim, "n_ident": ck["n_ident"]}
    ez = os.path.join(a.run, "ezafe.pt")
    if os.path.exists(ez):
        e = torch.load(ez, map_location="cpu", weights_only=False)
        eh = EzafeHead(e["dim"])
        eh.load_state_dict(e["model"])
        eh.eval()
        torch.onnx.export(eh, (torch.randn(3, 3 * e["dim"]),), os.path.join(a.out, "ezafe.onnx"), input_names=["x"], output_names=["logit"],
                          dynamic_axes={"x": {0: "n"}, "logit": {0: "n"}}, opset_version=17, dynamo=False)
        state["ezafe"] = e["model"]
    tuned = os.path.join(a.run, "tagger.pt")                   # pt_tagger.py: the encoder and both heads were trained together
    if os.path.exists(tuned) and os.path.exists(os.path.join(a.encoder, "ezafe.onnx")):
        state["tagger_head"] = {k[5:]: v for k, v in torch.load(tuned, map_location="cpu").items() if k.startswith("head.")}
        shutil.copyfile(os.path.join(a.encoder, "ezafe.onnx"), os.path.join(a.out, "ezafe.onnx"))
    torch.save(state, os.path.join(a.out, "model.pt"))
    for fn in ("encoder.onnx", "sentencepiece.bpe.model", "pieces.npy"):
        src = os.path.join(a.encoder, fn)
        if os.path.exists(src):
            shutil.copyfile(os.path.realpath(src), os.path.join(a.out, fn))
    Z = np.load(a.feats)
    np.savez(os.path.join(a.out, "glosses.npz"), vec=Z["d_vec"].astype(np.float16))
    key = lambda r: D["readings"][r][0] + "|" + D["readings"][r][1]
    meta = {
        "kind": "sense",
        "encoder": "intfloat/multilingual-e5-small (MIT), ONNX int8, " + ("fine-tuned" if os.path.exists(tuned) else "frozen"),
        "gloss_keys": [str(x) for x in Z["desc"]],
        "known_readings": {key(r): int(D["r_ident"][r]) for r in np.flatnonzero(ck["known"]) if r > 0},
        "heldout": ck["heldout"],
        "trained_against": ck["trained_against"],
        "train_args": {k: v for k, v in ck["args"].items() if k not in ("scratch", "feats", "out")},
        "tree": bool(a.tree),
    }
    old = os.path.join(a.out, "meta.json")
    if os.path.exists(old):                                   # keep an earlier calibration when the same model is packed again
        with open(old, encoding="utf-8") as f:
            prev = json.load(f)
        meta.update({k: prev[k] for k in ("gate", "gate_cv", "gate_dev", "ezafe_temperature", "ezafe_bias", "fusion", "ezafe_combiner", "reading_weight") if k in prev})
    with open(old, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    if a.tree:
        os.makedirs(os.path.join(a.out, "tree"), exist_ok=True)
        for fn in ("structure.onnx", "meta.json"):
            shutil.copyfile(os.path.join(a.tree, fn), os.path.join(a.out, "tree", fn))
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(a.out) for f in fs if f != "model.pt") / 1e6
    print("written", a.out, f"{size:.0f} MB without model.pt", "descriptions", len(Z["desc"]), "identities", len(meta["known_readings"]))


if __name__ == "__main__":
    main()
