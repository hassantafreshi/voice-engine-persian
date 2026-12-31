"""The linear scorers trained without a part of the sentences, so that the structural model can take their scores as an
input in training without trusting them too much.

  python tools/structure/oof_scorers.py --prep DIR --out DIR [--parts 4] [--jobs 2]

DIR of --prep is the output of tools/passes/prep.py. For each part the samples of its rows are hidden and
tools/passes/train.py runs as it is, with the settings of tools/passes/refit.py; OUT gets scorers_0.npz, ... The
rows of a part are scored later by the scorers that never saw them, with the code of the engine itself
(tools/structure/prep.py, prep_own.py). A row of HomoRich belongs to part_of(row); an own sentence to the part of its
fold (tools/passes/own_sentences.py), fold 4 to none: no scorer sees it.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OWN_ROW = 30_000_000          # tools/passes/own_sentences.py: OWN_ROW + 10 n + fold
HIDDEN = 9                    # neither training nor development for train.py


def part_of(row, parts: int):
    """the part of a HomoRich row (a number or an array)"""
    return (np.asarray(row, np.int64) * 2654435761 >> 7) % parts


def one(job) -> str:
    part, parts, prep, out, args = job
    tmp = out / f"samples_{part}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for p in prep.iterdir():
        if not p.name.startswith("ho_"):
            (tmp / p.name).symlink_to(p)
            continue
        with np.load(p) as z:
            d = {k: z[k] for k in z.files}
        row = d["row"].astype(np.int64)
        mine = np.where(row >= OWN_ROW, row % 10 == part, part_of(row, parts) == part)
        d["split"] = np.where((d["split"] == 0) & mine, HIDDEN, d["split"]).astype(d["split"].dtype)
        np.savez(tmp / p.name, **d)
    target = out / f"scorers_{part}.npz"
    shutil.copyfile(ROOT / "src/pve/data/scorers.npz", target)           # train.py replaces the reading scorers in it
    r = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "tools/passes/train.py"), "--prep", str(tmp), "--out", str(target), "--only", "readings", *args],
                       capture_output=True, text=True, env=os.environ | {"OMP_NUM_THREADS": "1"}, check=False)
    shutil.rmtree(tmp)
    if r.returncode:
        target.unlink()
        raise SystemExit(f"train.py failed for part {part}:\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")
    return f"part {part}: " + " | ".join(x for x in r.stdout.split("\n") if "epoch 2" in x or x.startswith(("words with", "label fixes")))[:900]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=os.environ.get("PVE_SCRATCH", ""))
    ap.add_argument("--prep", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "tools/passes"))
    from refit import READINGS

    shutil.rmtree(a.out, ignore_errors=True)
    a.out.mkdir(parents=True)
    work = Path(a.scratch) / "data/work"
    args = [*READINGS, "--fixes", str(work / "label_fixes.jsonl"), "--rows", str(work / "homorich.pkl"), "--own-out", "4"]
    with mp.get_context("spawn").Pool(a.jobs, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(one, [(k, a.parts, a.prep.resolve(), a.out.resolve(), args) for k in range(a.parts)]):
            print(line, flush=True)


if __name__ == "__main__":
    main()
