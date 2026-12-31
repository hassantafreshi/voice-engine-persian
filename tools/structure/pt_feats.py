"""Frozen-encoder features for the sense model, computed with the run-time encoder (pve.structure.encoder).

  python tools/structure/pt_feats.py --encoder DIR --out FEATS.npz [--train N] [--dev N] [--senses DIR] [--jobs 3]

For HomoRich train and dev sentences that hold a reading label (never the test split): the vector of each labelled
word and of its sentence; for a sample of sentences the vectors of all words (ezafe head); for the written
sentences of prep_own.py the same; and one vector per candidate reading from its description
("word (POS): gloss lemma", pve.structure.features.description; the glosses are those of the lexicon).
Because the vectors come from the encoder file that ships, training and run time see the same numbers.
--reuse OLD.npz takes over the vectors of every sentence and description that is the same there, word for word, when
the encoder file is the same too: after a change of the lexicon or of the written sentences only the rest is computed.
"""
from __future__ import annotations

import argparse
import hashlib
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


def file_hash(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "blake2b").hexdigest()[:16]


def sentence_keys(jobs) -> np.ndarray:
    """one 64-bit number per sentence, from its tokens"""
    return np.array([int.from_bytes(hashlib.blake2b("\x1f".join(t).encode(), digest_size=8).digest(), "little", signed=True) for t, _ in jobs], np.int64)


def known_rows(old_key, old_sidx, old_at, key, sidx, at) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """for each new sentence its row in the old file, for each new labelled word its row there, and which sentences
    are there with all their labelled words"""
    order = np.argsort(old_key, kind="stable")
    k = np.minimum(np.searchsorted(old_key[order], key), len(order) - 1)
    row = np.where(old_key[order][k] == key, order[k], -1)
    code = old_sidx.astype(np.int64) << 12 | old_at
    o2 = np.argsort(code, kind="stable")
    want = np.where(row[sidx] >= 0, row[sidx].astype(np.int64) << 12 | at, -1)
    k2 = np.minimum(np.searchsorted(code[o2], want), len(o2) - 1)
    word = np.where(code[o2][k2] == want, o2[k2], -1)
    lost = np.bincount(sidx, word < 0, len(key)) > 0
    return row, word, (row >= 0) & ~lost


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
    ap.add_argument("--reuse", default="", help="an earlier output of this script")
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
    enc_id = file_hash(os.path.join(a.encoder, a.file))
    g_sidx = np.repeat(np.arange(len(sents)), [gstart[s + 1] - gstart[s] for s in sents])
    g_at = H["g_tok"][g_ids].astype(np.int64)
    key, ez_key = sentence_keys(jobs_g), sentence_keys(jobs_e)
    old = np.load(a.reuse) if a.reuse and os.path.exists(a.reuse) else {}
    if "enc" not in old or str(old["enc"]) != enc_id:
        if a.reuse:
            print("nothing to reuse: no earlier file, or another encoder", flush=True)
        old = {}
    have = {str(t): i for i, t in enumerate(old["desc"])} if old else {}
    if old:
        row, word, ok = known_rows(old["s_key"], old["g_sidx"], old["g_at"], key, g_sidx, g_at)
    else:
        row, word, ok = np.full(len(sents), -1), np.full(len(g_ids), -1), np.zeros(len(sents), bool)
    same_ez = bool(old) and np.array_equal(old["ez_key"], ez_key)
    fresh, fresh_d = np.flatnonzero(~ok), [t for t in uniq if t not in have]
    print("to compute: sentences", len(fresh), "descriptions", len(fresh_d), "ezafe sentences", 0 if same_ez else len(ez), flush=True)
    with mp.get_context("spawn").Pool(a.jobs, initializer=start, initargs=(a.encoder, a.file)) as pool:
        new_d = pool.map(texts, chunks(fresh_d, 500))
        print("readings done %.0fs" % (time.time() - t0), flush=True)
        o = pool.map(sentences, chunks(jobs_o, 500))
        e = [] if same_ez else pool.map(sentences, chunks(jobs_e, 500))
        print("ezafe and written done %.0fs" % (time.time() - t0), flush=True)
        g_new, s_new = [], []
        for i, (w, s) in enumerate(pool.imap(sentences, chunks([jobs_g[k] for k in fresh], 1000))):
            g_new.append(w)
            s_new.append(s)
            if i % 40 == 0:
                print(i * 1000, len(fresh), "%.0fs" % (time.time() - t0), flush=True)
    dim = o[0][0].shape[1]
    g_vec, s_vec, d_vec = (np.zeros((n, dim), np.float16) for n in (len(g_ids), len(sents), len(uniq)))
    if old:
        take = ok[g_sidx]
        g_vec[take] = old["g_vec"][word[take]]
        s_vec[ok] = old["s_vec"][row[ok]]
        kept = [i for i, t in enumerate(uniq) if t in have]
        d_vec[kept] = old["d_vec"][[have[uniq[i]] for i in kept]]
    if len(fresh):
        g_vec[~ok[g_sidx]], s_vec[fresh] = np.concatenate(g_new), np.concatenate(s_new)
    if fresh_d:
        d_vec[[i for i, t in enumerate(uniq) if t not in have]] = np.concatenate(new_d)
    out = a.out + ".tmp.npz"
    np.savez(out, sents=sents, g=g_ids, g_vec=g_vec, g_sidx=g_sidx, s_vec=s_vec, g_at=g_at, s_key=key, ez_key=ez_key, enc=np.array(enc_id),
             o_vec=np.concatenate([x[0] for x in o]), o_svec=np.concatenate([x[1] for x in o]),
             ez=ez, ez_off=np.concatenate([[0], np.cumsum([off[s + 1] - off[s] for s in ez])]),
             ez_vec=old["ez_vec"] if same_ez else np.concatenate([x[0] for x in e]), ez_svec=old["ez_svec"] if same_ez else np.concatenate([x[1] for x in e]),
             rids=rids, r_desc=np.searchsorted(uniq, desc), desc=np.array(uniq), d_vec=d_vec)
    os.replace(out, a.out)                                    # the earlier file may be the one that was reused
    print("written", a.out, "%.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
