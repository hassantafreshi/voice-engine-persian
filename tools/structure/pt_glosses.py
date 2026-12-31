"""Refresh the stored description vectors of a packed sense model after the lexicon changed. No training.

  python tools/structure/pt_glosses.py WEIGHTS_DIR --encoder ENC_DIR [--scratch DIR]

The descriptions are those of the candidate tables (SCRATCH/work/structure/data.pkl, rebuilt by prep.py for the
new lexicon). ENC_DIR holds the full encoder (not the pruned copy), so that English glosses are read exactly.
Descriptions that are not stored are embedded by the engine when it first meets them, so this step only saves
that time and keeps the numbers exact.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def main():
    from pve.structure import features as F
    from pve.structure.encoder import Encoder

    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--scratch", default=os.environ.get("PVE_SCRATCH", ""))
    a = ap.parse_args()
    with open(a.scratch + "/work/structure/data.pkl", "rb") as f:
        D = pickle.load(f)
    desc = sorted({F.description(r[0], r[2], r[4]) for r in D["readings"][1:]})
    meta_path = Path(a.weights) / "meta.json"
    meta = json.loads(meta_path.read_text("utf-8"))
    old = {k: i for i, k in enumerate(meta["gloss_keys"])}
    vec = np.load(os.path.join(a.weights, "glosses.npz"))["vec"]
    enc = Encoder(a.encoder)
    out = np.stack([vec[old[d]] if d in old else enc.text(d).astype(np.float16) for d in desc])
    np.savez(os.path.join(a.weights, "glosses.npz"), vec=out)
    meta["gloss_keys"] = desc
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
    print("descriptions", len(desc), "new", sum(d not in old for d in desc), "dropped", len(set(old) - set(desc)))


if __name__ == "__main__":
    main()
