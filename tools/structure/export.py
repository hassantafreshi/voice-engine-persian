"""Export a trained checkpoint to the weights directory used by the engine.

  python tools/structure/export.py CHECKPOINT.pt OUTDIR [--meta key=value ...]

Writes OUTDIR/structure.onnx, meta.json (vocabulary, relations, calibration constants),
model.pt (kept for the parity test and further training).
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from model import Export, Net

from pve.structure import features as F

ck, out = sys.argv[1], sys.argv[2]
extra = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a and not a.startswith("--"))
S = os.environ["PVE_SCRATCH"]
os.makedirs(out, exist_ok=True)
c = torch.load(ck, map_location="cpu", weights_only=False)
D = pickle.loads(Path(S + "/work/structure/data.pkl").read_bytes())
net = Net(c["cfg"]); net.load_state_dict(c["model"]); net.eval()
T, R = 5, 3
dummy = (torch.randint(1, F.N_CHARS, (T, F.MAX_CHARS)), torch.randint(1, 100, (T,)), torch.tensor([0, 0, 2]),
         torch.randint(1, F.N_PHONES, (R, F.MAX_PHONES)), torch.zeros(R, F.N_RFEAT), torch.randint(0, 100, (R, F.MAX_GLOSS)), torch.tensor([0, 1, 2]), torch.zeros(R, F.N_EXT))
names_in = ["chars", "wids", "r_tok", "r_ph", "r_feat", "r_gloss", "r_id", "r_ext"]
names_out = ["ezafe", "pos", "name", "arc", "rel", "reading", "states", "reading_net"]
dyn = {"chars": {0: "T"}, "wids": {0: "T"}, "r_tok": {0: "R"}, "r_ph": {0: "R"}, "r_feat": {0: "R"}, "r_gloss": {0: "R"}, "r_id": {0: "R"}, "r_ext": {0: "R"}, "reading_net": {0: "R"},
       "ezafe": {0: "T"}, "pos": {0: "T"}, "name": {0: "T"}, "arc": {0: "T", 1: "T1"}, "rel": {0: "T"}, "reading": {0: "R"}, "states": {0: "T"}}
torch.onnx.export(Export(net), dummy, out + "/structure.onnx", input_names=names_in, output_names=names_out, dynamic_axes=dyn, opset_version=17, dynamo=False)
known = {D["readings"][int(r)][0] + "|" + D["readings"][int(r)][1]: int(D["r_ident"][int(r)]) for r in c.get("known", []) if 0 < int(r) < len(D["readings"]) and D["r_ident"][int(r)] > 0}
meta = {"version": 1, "known_readings": known, "step": int(c.get("step", 0)), "cfg": c["cfg"], "rels": D["rels"], "vocab": D["vocab"], "upos": F.UPOS,
            "reading_temperature": 1.0, "prior_weight": 1.0, "net_temperature": 1.0, "net_prior_weight": 1.0, "ezafe_temperature": 1.0, "ezafe_bias": 0.0,
            "heldout": c.get("heldout", []), "linear_weights": [float(x) for x in c["model"]["ext"]]}
old = out + "/meta.json"
if os.path.exists(old):                               # keep calibration constants fitted earlier unless overridden
    o = json.loads(Path(old).read_text("utf-8"))
    for k in ("reading_temperature", "prior_weight", "net_temperature", "net_prior_weight", "ezafe_temperature", "ezafe_bias"):
        if k in o and extra.get("keepcal", "1") == "1": meta[k] = o[k]
for k, v in extra.items():
    if k != "keepcal": meta[k] = float(v) if v.replace(".", "").replace("-", "").isdigit() else v
Path(out + "/meta.json").write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
torch.save({"model": c["model"], "cfg": c["cfg"], "step": c.get("step", 0), "known": [int(x) for x in c.get("known", [])]}, out + "/model.pt")
print("exported", out, {f: os.path.getsize(out + "/" + f) >> 10 for f in os.listdir(out)}, "KiB")
