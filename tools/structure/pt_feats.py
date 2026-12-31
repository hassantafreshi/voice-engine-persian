"""Frozen-encoder features for the sense model, computed with the run-time encoder (pve.structure.encoder).

  python tools/structure/pt_feats.py --encoder DIR --out FEATS.npz [--train N] [--dev N] [--senses DIR] [--jobs 3]

For HomoRich train and dev sentences that hold a reading label (never the test split): the vector of each labelled
word and of its sentence; for a sample of sentences the vectors of all words (ezafe head); for the written
sentences of prep_own.py the same; and one vector per candidate reading from its description
("word (POS): gloss lemma", pve.structure.features.description; the glosses are those of the lexicon).
Because the vectors come from the encoder file that ships, training and run time see the same numbers.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))
ENC = None


def start(path, file):
    global ENC
    from pve.structure.encoder import Encoder

    ENC = Encoder(path, file=file)


def sentences(job):
    """[(tokens, wanted positions or None for all)] -> word vectors, sentence vectors"""
    words, sents = [], []
    for tokens, want in job:
        w, s = ENC.states(tokens)
        words.append(w if want is None else w[want])
        sents.append(s)
    return np.concatenate(words).astype(np.float16), np.stack(sents).astype(np.float16)


def texts(job):
    return np.stack([ENC.text(t) for t in job]).astype(np.float16)


def chunks(items, size):
    return [items[i : i + size] for i in range(0, len(items), size)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=os.environ.get("PVE_SCRATCH", ""))
    ap.add_argument("--encoder", required=True, help="directory with encoder.onnx and sentencepiece.bpe.model")
    ap.add_argument("--file", default="encoder.onnx", help="the encoder file inside it (the float32 one for the int8 comparison)")
    ap.add_argument("--train", type=int, default=0, help="training sentences, 0 = all that hold a label")
    ap.add_argument("--dev", type=int, default=0, help="development sentences, 0 = all")
    ap.add_argument("--ezafe", type=int, default=30000, help="training sentences whose every word is kept (ezafe head)")
    ap.add_argument("--ezafe-dev", type=int, default=3000)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    work = a.scratch + "/work/structure"
    with open(work + "/data.pkl", "rb") as f:
        D = pickle.load(f)
    with open(work + "/own_train.pkl", "rb") as f:
        own = pickle.load(f)
    H = D["hr"]
    off, types = H["off"], D["types"]
    rng = np.random.default_rng(1)
    has = np.zeros(len(H["split"]), bool)
    has[H["g_sent"]] = True
    short = np.diff(off) <= 96
    tr = np.flatnonzero((H["split"] == 0) & has & short)
    dv = np.flatnonzero((H["split"] == 1) & has & short)
    if a.train and a.train < len(tr):
        tr = np.sort(rng.choice(tr, a.train, replace=False))
    if a.dev and a.dev < len(dv):
        dv = np.sort(rng.choice(dv, a.dev, replace=False))
    sents = np.concatenate([dv, tr])
    order = np.argsort(H["g_sent"], kind="stable")
    gstart = np.searchsorted(H["g_sent"][order], np.arange(len(H["split"]) + 1))
    ez_tr = rng.choice(np.flatnonzero((H["split"] == 0) & short), a.ezafe, replace=False)
    ez_dv = rng.choice(np.flatnonzero((H["split"] == 1) & short), a.ezafe_dev, replace=False)
    ez = np.concatenate([np.sort(ez_dv), np.sort(ez_tr)])

    def toks(s):
        return [types[t] for t in H["tok"][off[s] : off[s + 1]]]

    g_ids = np.concatenate([order[gstart[s] : gstart[s + 1]] for s in sents])
    jobs_g = [(toks(s), H["g_tok"][order[gstart[s] : gstart[s + 1]]].tolist()) for s in sents]
    jobs_e = [(toks(s), None) for s in ez]
    jobs_o = [([types[t] for t in e[0]], [int(e[1])]) for e in own]

    from pve.structure import features as F

    rids = np.unique(np.concatenate([np.concatenate([D["csets"][c] for c in np.unique(H["g_cset"][g_ids])]), np.concatenate([np.array(e[2]) for e in own])]))
    desc = [F.description(D["readings"][r][0], D["readings"][r][2], D["readings"][r][4]) for r in rids]
    uniq = sorted(set(desc))
    print("sentences", len(sents), "labelled words", len(g_ids), "ezafe sentences", len(ez), "written", len(own), "readings", len(rids),
          "with a gloss", int(D["r_sense"][rids].sum()), "different descriptions", len(uniq), flush=True)

    t0 = time.time()
    with mp.get_context("spawn").Pool(a.jobs, initializer=start, initargs=(a.encoder, a.file)) as pool:
        d_vec = np.concatenate(pool.map(texts, chunks(uniq, 500)))
        print("readings done %.0fs" % (time.time() - t0), flush=True)
        o = pool.map(sentences, chunks(jobs_o, 500))
        e = pool.map(sentences, chunks(jobs_e, 500))
        print("ezafe and written done %.0fs" % (time.time() - t0), flush=True)
        g_vec, s_vec = [], []
        for i, (w, s) in enumerate(pool.imap(sentences, chunks(jobs_g, 1000))):
            g_vec.append(w)
            s_vec.append(s)
            if i % 40 == 0:
                print(i * 1000, len(sents), "%.0fs" % (time.time() - t0), flush=True)
    g_sidx = np.repeat(np.arange(len(sents)), [gstart[s + 1] - gstart[s] for s in sents])
    np.savez(a.out, sents=sents, g=g_ids, g_vec=np.concatenate(g_vec), g_sidx=g_sidx, s_vec=np.concatenate(s_vec),
             o_vec=np.concatenate([x[0] for x in o]), o_svec=np.concatenate([x[1] for x in o]),
             ez=ez, ez_off=np.concatenate([[0], np.cumsum([off[s + 1] - off[s] for s in ez])]), ez_vec=np.concatenate([x[0] for x in e]),
             ez_svec=np.concatenate([x[1] for x in e]), rids=rids, r_desc=np.searchsorted(uniq, desc), desc=np.array(uniq), d_vec=d_vec)
    print("written", a.out, "%.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
