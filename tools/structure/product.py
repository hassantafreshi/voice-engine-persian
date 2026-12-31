"""One command: build, train, pack, calibrate and test the sense model that ships.

  python tools/structure/product.py --name NAME [--tables PASSES_PREP_DIR] [--tree SCRATCH_MODEL_DIR] [--check 3] [--from STAGE]

Everything lives under $PVE_SCRATCH (or --scratch). Stages, in order (--from starts at one of them):
  fixes      label corrections (label_fixes.py)
  tables     only with --tables: the linear scorers without a part of the rows, the candidate tables from the present
             lexicon, the written sentences (oof_scorers.py, prep.py, prep_own.py). Run this after the lexicon, the
             scorers or weights.json changed; PASSES_PREP_DIR is the output of tools/passes/prep.py for that lexicon.
  encoder    the ONNX encoder when it does not exist yet, and its pruned copy when it is older than the tables
             (pt_encoder.py, pt_prune.py)
  features   frozen-encoder vectors of all labelled words and of the candidate descriptions (pt_feats.py); only
             what is new since the file of --reuse is computed
  train      the reading head without held-out words and the ezafe head (pt_train.py, pt_ezafe.py), then the
             report on understanding and memory (pt_memory.py)
  pack       the weights directory SCRATCH/models/structure/NAME (pt_export.py)
  calibrate  gate, ezafe calibration and combiner, development split only (evaluate.py --calibrate, ezafe_veto.py)
  groups     the engine with and without the model per group, through the compiler (groups.py)
  check      with --check N: N runs with 40 held-out words each, the test that the recipe generalises
  test       the parity test on the packed weights
No stage reads the challenge set, SentenceBench, the HomoRich test split or test audio.
"""
from __future__ import annotations

import argparse
import os
import pickle
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGES = ["fixes", "tables", "encoder", "features", "train", "pack", "calibrate", "groups", "check", "test"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=os.environ.get("PVE_SCRATCH", ""))
    ap.add_argument("--name", required=True)
    ap.add_argument("--tables", default="", help="output directory of tools/passes/prep.py; rebuilds the tables")
    ap.add_argument("--tree", default="", help="a from-scratch model that supplies POS and dependencies (UD treebanks inside)")
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--reuse", default="", help="feature file of an earlier run whose vectors of unchanged sentences are taken over; default: the one of this NAME")
    ap.add_argument("--from", dest="start", default=STAGES[0], choices=STAGES)
    ap.add_argument("--speech", default="", help="speech labels (development) for the ezafe combiner; default SCRATCH/data/speech/labels_dev.jsonl")
    a = ap.parse_args()
    S = a.scratch
    work = S + "/work/structure"
    env = dict(os.environ, PVE_SCRATCH=S, PYTHONPATH=str(ROOT / "src"))
    feats, run, out = f"{work}/feats_{a.name}.npz", f"{work}/runs/{a.name}", f"{S}/models/structure/{a.name}"
    enc, enc_small = f"{work}/encoder", f"{work}/encoder_fa"

    def py(script, *args):
        cmd = [sys.executable, "-W", "ignore", str(HERE / script), *[str(x) for x in args]]
        print("\n$", " ".join(cmd), flush=True)
        subprocess.run(["nice", "-n", "10", *cmd], check=True, env=env, cwd=ROOT)

    def due(stage):
        return STAGES.index(stage) >= STAGES.index(a.start)

    if due("fixes"):
        py("label_fixes.py", S + "/data/work/label_fixes.jsonl")
    if a.tables and due("tables"):
        scorers = work + "/oof_" + a.name
        py("oof_scorers.py", "--prep", a.tables, "--out", scorers, "--jobs", min(2, a.jobs))
        py("prep.py", "--passes-prep", a.tables, "--scorers", scorers, "--jobs", a.jobs)
        py("prep_own.py", "--scorers", scorers)
    if due("encoder"):
        if not os.path.exists(enc + "/encoder.onnx"):
            py("pt_encoder.py", enc)
        small = Path(enc_small + "/encoder.onnx")
        if not small.exists() or small.stat().st_mtime < os.path.getmtime(work + "/data.pkl"):      # new glosses bring new pieces
            with open(work + "/data.pkl", "rb") as f:                 # every word form of the training text
                D = pickle.load(f)
            words = {t.replace(" ", "") for t in D["types"] if t.strip()}
            words |= {w for r in D["readings"] for w in (" ".join(r[2]) + " " + r[4]).split()}      # and of the descriptions
            Path(work + "/types.txt").write_text("\n".join(sorted(words)), "utf-8")
            words = [p for p in (work + "/types.txt", S + "/data/freq/fa_full.txt", S + "/data/freq/wiki_words.json") if os.path.exists(p)]
            py("pt_prune.py", "--encoder", enc, "--out", enc_small, "--words", *words)
    if due("features"):
        py("pt_feats.py", "--encoder", enc, "--out", feats, "--jobs", a.jobs, *(["--reuse", a.reuse or feats] if a.reuse or os.path.exists(feats) else []))
    if due("train"):
        py("pt_train.py", "--part", "held", "--feats", feats, "--out", run, "--steps", a.steps)
        py("pt_ezafe.py", "--feats", feats, "--out", run)
        py("pt_memory.py", run)
    if due("pack"):
        py("pt_export.py", "--run", run, "--feats", feats, "--encoder", enc_small, "--out", out, *(["--tree", a.tree] if a.tree else []))
    if due("calibrate"):
        py("evaluate.py", out, "--calibrate", "--name", a.name)
        speech = a.speech or S + "/data/speech/labels_dev.jsonl"
        py("ezafe_veto.py", out, *(["--speech", speech] if os.path.exists(speech) else []))
    if due("groups"):
        os.makedirs(work + "/eval", exist_ok=True)
        py("groups.py", out, "--details", f"{work}/eval/{a.name}_changes.jsonl")
    if a.check and due("check"):
        for k in range(a.check):
            py("pt_train.py", "--feats", feats, "--out", f"{run}_held{k}", "--steps", a.steps, "--holdout", 40, "--holdout-own", 80, "--holdout-set", k)
        py("pt_memory.py", *[f"{run}_held{k}" for k in range(a.check)])
    if due("test"):
        cmd = [sys.executable, "-m", "pytest", "-q", str(ROOT / "tests/test_structure_parity.py")]
        subprocess.run(cmd, check=True, env=dict(env, PVE_STRUCTURE_WEIGHTS=out), cwd=ROOT)
    print("\nweights:", out)


if __name__ == "__main__":
    main()
