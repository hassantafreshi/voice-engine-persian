"""Train the scorers of `pve.passes.linear` from the samples of tools/passes/prep.py.

    python tools/passes/train.py --prep DIR --out src/pve/data/scorers.npz [--epochs 3] [--report report.json]

Follow-the-regularised-leader with L1 and L2 on hashed features (numpy only). Every example carries an offset,
the log-share of its readings where it was drawn: the natural share in running text, the share in the balanced
rows of the corpus for the curated homographs. What is learned is therefore what the CONTEXT adds. Regularisation
was chosen on the development split; the test split is only counted at the end when --test is given.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pve.ir import Reading, Word                                      # noqa: E402
from pve.passes import linear as L                                    # noqa: E402
from pve.passes.tables import FEATURES                                # noqa: E402
from pve.passes.view import Sound, Token                              # noqa: E402

K1, K2 = L._K1, L._K2
_NUMBER = {"s": "Sing", "p": "Plur"}


class Ftrl:
    def __init__(self, bits: int, alpha: float, l1: float, l2: float):
        self.bits, self.alpha, self.l1, self.l2 = bits, alpha, l1, l2
        self.z = np.zeros(1 << bits, np.float32)
        self.n = np.zeros(1 << bits, np.float32)

    def weights(self, idx: np.ndarray | None = None) -> np.ndarray:
        z, n = (self.z, self.n) if idx is None else (self.z[idx], self.n[idx])
        w = -(z - np.sign(z) * self.l1) / ((1.0 + np.sqrt(n)) / self.alpha + self.l2)
        return np.where(np.abs(z) <= self.l1, 0.0, w).astype(np.float32)

    def update(self, idx: np.ndarray, w: np.ndarray, g: np.ndarray) -> None:
        g2 = g * g
        s = (np.sqrt(self.n[idx] + g2) - np.sqrt(self.n[idx])) / self.alpha
        self.z[idx] += g - s * w
        self.n[idx] += g2


def cells(feat: np.ndarray, cls: np.ndarray, bits: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = (feat.astype(np.uint64) * K1) ^ cls
        x ^= x >> np.uint64(29)
        return ((x * K2) >> np.uint64(64 - bits)).astype(np.int64)


def step(m: Ftrl, feat: np.ndarray, cls: np.ndarray, owner: np.ndarray, back, learn: bool) -> np.ndarray:
    """feat [rows, F] with 0 = absent; cls [rows]; owner: candidate of a row. `back(scores)` gives d loss/d score."""
    mask = feat != 0
    idx = cells(feat, cls[:, None], m.bits)[mask]
    row = np.nonzero(mask)[0]
    uniq, inv = np.unique(idx, return_inverse=True)
    w = m.weights(uniq)
    z = np.bincount(row, w[inv], len(feat))
    score = np.bincount(owner, z, owner.max() + 1 if len(owner) else 0)
    if learn:
        g = back(score)[owner][row]
        m.update(uniq, w, np.bincount(inv, g, len(uniq)).astype(np.float32))
    return score


# ----------------------------------------------------------------------------------------------- ezafe
def ezafe(prep: Path, a) -> tuple[Ftrl, dict]:
    parts = sorted(prep.glob("ez_feat_*.npy"), key=lambda p: int(p.stem.split("_")[-1]))
    meta = [np.load(prep / p.name.replace("ez_feat_", "ez_").replace(".npy", ".npz")) for p in parts]
    use = [i for i in range(len(L_SRC)) if L_SRC[i] in a.ezafe_src.split(",")]
    m = Ftrl(a.ezafe_bits, a.ezafe_alpha, a.ezafe_l1, a.ezafe_l2)
    rng = np.random.default_rng(1)
    one = L.class_hash("ezafe")
    ny = np.zeros(2)
    for d in meta:
        y = d["y"][(d["split"] == 0)]
        ny += np.bincount(y, minlength=2)
    bias = math.log(ny[1] / ny[0])

    def scores(f, y, learn, heavy=None):
        out = np.empty(len(f))
        for k in range(0, len(f), 2048):
            fb, yb = f[k : k + 2048], y[k : k + 2048]
            wb = 1.0 if heavy is None else heavy[k : k + 2048]
            out[k : k + 2048] = step(m, fb, np.full(len(fb), one, np.uint64), np.arange(len(fb)), lambda s, yb=yb, wb=wb: wb * (1 / (1 + np.exp(-(s + bias))) - yb), learn) + bias
        return out

    for ep in range(a.ezafe_epochs):
        loss = n = 0.0
        for p, d in zip(parts, meta):
            sel = np.flatnonzero((d["split"] == 0) & np.isin(d["src"], use))
            rng.shuffle(sel)
            f = np.load(p, mmap_mode="r")[np.sort(sel)]
            y = d["y"][np.sort(sel)].astype(np.float32)
            heavy = d["w"][np.sort(sel)] if "w" in d else np.ones(len(y), np.float32)
            o = rng.permutation(len(y))
            z = scores(f[o], y[o], True, heavy[o])
            loss += float(np.logaddexp(0, z).sum() - (y[o] * z).sum())
            n += len(y)
        print(f"ezafe epoch {ep + 1}: progressive loss {loss / n:.4f} on {n:.0f}", flush=True)
    res, Z, Y, SR = {}, [], [], []
    for p, d in zip(parts, meta):
        sel = np.flatnonzero(d["split"] == 1)
        Z.append(scores(np.load(p, mmap_mode="r")[sel], d["y"][sel], False)); Y.append(d["y"][sel]); SR.append(d["src"][sel])
    Z, Y, SR = np.concatenate(Z), np.concatenate(Y), np.concatenate(SR)
    t = min(np.exp(np.linspace(-0.7, 1.4, 43)), key=lambda t: float((np.logaddexp(0, Z / t) - Y * Z / t).mean()))
    for name, s in [("all", np.ones(len(Y), bool))] + [(n, SR == i) for i, n in enumerate(L_SRC)]:
        if s.any():
            h, g = Z[s] > 0, Y[s] > 0
            tp = (h & g).sum()
            res[name] = dict(P=round(100 * tp / max(1, h.sum()), 2), R=round(100 * tp / max(1, g.sum()), 2), F=round(200 * tp / max(1, h.sum() + g.sum()), 2), n=int(s.sum()))
    res["temperature"] = float(t)
    print("ezafe dev", json.dumps(res), "nonzero", int((m.weights() != 0).sum()), flush=True)
    return m, dict(res=res, bias=bias, t=float(t))


L_SRC = ["human", "GPT-4o", "GPTInformal", "ManaTTS", "CommonVoice"]


# -------------------------------------------------------------------------------------------- readings
def fake(sig: tuple) -> Token:
    form, stem, sounds = sig
    w = Word(form, form, 0, 0)
    out = []
    for key, lex, readings in sounds:
        ids = []
        for attrs, lemma, person, p in readings:
            feats = {"VerbForm": "Fin", "Person": person[0], "Number": _NUMBER[person[1]]} if person else {}
            ids.append(len(w.readings))
            w.readings.append(Reading(key, "VERB" if person else "", lemma, feats=feats, scores={"lex": p}))
        out.append(Sound(key, ids, lex))
    return Token(w, 0, form, stem, "", "", "", "", out)


def load_readings(prep: Path) -> dict:
    out = defaultdict(list)
    sigs: list[tuple] = []
    index: dict[tuple, int] = {}
    for p in sorted(prep.glob("ho_*.npz"), key=lambda p: int(p.stem.split("_")[-1])):
        d = np.load(p)
        local = pickle.load(open(prep / p.name.replace("ho_", "sig_").replace(".npz", ".pkl"), "rb"))
        remap = np.array([index.setdefault(s, len(index)) for s in local], np.int64)
        for k in ("gram", "word", "ng", "nw", "gold", "kind", "src", "split", "row", "tok"):
            out[k].append(d[k])
        out["sig"].append(remap[d["sig"]])
        out["w"].append(d["w"] if "w" in d else np.ones(len(d["gold"]), np.float32))
    d = {k: np.concatenate(v) for k, v in out.items()}
    d["og"] = np.concatenate([[0], np.cumsum(d["ng"], dtype=np.int64)])
    d["ow"] = np.concatenate([[0], np.cumsum(d["nw"], dtype=np.int64)])
    d["sigs"] = list(index)
    return d


def choose_stems(d: dict, least: int) -> tuple[dict[str, tuple[str, ...]], dict]:
    """The words and verbs that get weights of their own, with the sounds seen for each."""
    train = d["split"] == 0
    forms: dict[str, Counter] = defaultdict(Counter)
    curated: dict[str, Counter] = defaultdict(Counter)
    verbs: Counter = Counter()
    rivals: dict[str, set] = defaultdict(set)
    pairs = Counter(zip(d["sig"][train].tolist(), d["gold"][train].tolist(), d["kind"][train].tolist()))
    for (s, g, kind), n in pairs.items():
        form, stem, sounds = d["sigs"][s]
        key, lex, readings = sounds[g]
        forms[form][key] += n
        if kind:
            curated[form][key] += n
        verb = next((x[1] for x in readings if x[2]), "")
        if verb:
            verbs[verb] += n
            for j, (_, lx, rs) in enumerate(sounds):
                other = next((x[1] for x in rs if x[2]), "")
                if j != g and other and other != verb and lx > -7:
                    rivals[verb].add(other)
        elif stem != form:
            pass
    stems = {}
    for form, c in forms.items():
        keep = [k for k, n in c.most_common() if n >= least]
        if len(keep) > 1:
            stems[form] = tuple(keep)
    for v, n in verbs.items():
        if any(verbs[o] >= least for o in rivals[v]) and n >= least:
            stems.setdefault(v, tuple(["*"]))
    return stems, curated


def readings(prep: Path, a) -> tuple[Ftrl, Ftrl, dict, dict]:
    d = load_readings(prep)
    print("reading samples", len(d["gold"]), Counter(zip(d["split"].tolist(), d["kind"].tolist())), "signatures", len(d["sigs"]), flush=True)
    stems, curated = choose_stems(d, a.least)
    print("words with weights of their own", len(stems), flush=True)
    # per signature: rows of (class, candidate sound) for `word`; (class, candidate reading) for `shape`
    W, Sh, base = [], [], []
    for sig in d["sigs"]:
        t = fake(sig)
        cs = L.word_classes(t, stems)
        W.append((np.array([L.class_hash(c) for x in cs for c in x], np.uint64), np.repeat(np.arange(len(cs)), [len(x) for x in cs])))
        rs = [r for _, _, x in sig[2] for r in x]
        Sh.append((np.array([L.class_hash(c) for r in rs for c in r[0]], np.uint64), np.repeat(np.arange(len(rs)), [len(r[0]) for r in rs]),
                   np.repeat(np.arange(len(sig[2])), [len(x) for _, _, x in sig[2]]), np.array([r[3] for r in rs], np.float32)))
        lex = np.array([s[1] for s in sig[2]], np.float32)
        c = curated.get(sig[0]) or next((curated[s] for s in (sig[1],) if s in curated), None)
        if c:
            total = sum(c.values())
            bal = np.log(np.array([(sum(n for k, n in c.items() if s[0] == k or (sig[0] not in curated and s[0].startswith(k))) + 0.5) / (total + 1.0) for s in sig[2]], np.float32))
        else:
            bal = np.log((np.exp(lex) + 0.3) / (1 + 0.3 * len(lex)))
        base.append((lex, bal))
    has_word = np.array([len(x[0]) > 0 for x in W])
    word, shape = Ftrl(a.word_bits, a.word_alpha, a.word_l1, a.word_l2), Ftrl(a.shape_bits, a.shape_alpha, a.shape_l1, a.shape_l2)
    rng = np.random.default_rng(2)

    def batch(ids: np.ndarray, m: Ftrl, use_word: bool, learn: bool) -> list[np.ndarray]:
        n = len(ids)
        lens = d["ng"][ids] + (d["nw"][ids] if use_word else 0)
        F = np.zeros((n, int(lens.max())), np.uint32)
        cls, rowof, owner, cand_of, off, gold_c = [], [], [], [], [], []
        nc = 0
        for b, i in enumerate(ids):
            g = d["gram"][d["og"][i] : d["og"][i + 1]]
            F[b, : len(g)] = g
            if use_word:
                w = d["word"][d["ow"][i] : d["ow"][i + 1]]
                F[b, len(g) : len(g) + len(w)] = w
            s = d["sig"][i]
            lex, bal = base[s]
            o = bal if d["kind"][i] else lex
            if use_word:
                c, own = W[s]
                cand = len(lex)
                of = o
                snd = np.arange(cand)
            else:
                c, own, snd, rl = Sh[s]
                cand = len(rl)
                of = rl + (o - lex)[snd]
            cls.append(c); rowof.append(np.full(len(c), b)); owner.append(own + nc)
            cand_of.append(np.full(cand, b)); off.append(of); gold_c.append(snd == d["gold"][i])
            nc += cand
        cls, rowof, owner = np.concatenate(cls), np.concatenate(rowof), np.concatenate(owner)
        cand_of, off, gold_c = np.concatenate(cand_of), np.concatenate(off), np.concatenate(gold_c)
        starts = np.flatnonzero(np.r_[True, cand_of[1:] != cand_of[:-1]])
        heavy = d["w"][ids][cand_of]

        def soft(z):
            z = z - np.maximum.reduceat(z, starts)[cand_of]
            e = np.exp(z)
            return e / np.add.reduceat(e, starts)[cand_of]

        keep: dict = {}

        def back(score):
            z = np.zeros(nc); z[: len(score)] = score
            z += off
            p = soft(z)
            q = soft(np.where(gold_c, z, -1e3))
            keep["p"] = p
            return (p - q) * heavy

        score = step(m, F[rowof], cls, owner, back, learn)
        full = np.zeros(nc); full[: len(score)] = score
        p = soft(full + off)
        gp = np.add.reduceat(np.where(gold_c, p, 0), starts)
        if use_word:
            ok = np.array([p[s:e].argmax() == g for s, e, g in zip(starts, np.r_[starts[1:], nc], d["gold"][ids])])
        else:
            ok = np.array([np.bincount(Sh[d["sig"][i]][2], p[s:e]).argmax() == d["gold"][i] for i, s, e in zip(ids, starts, np.r_[starts[1:], nc])])
        return [gp, ok]

    def run(ids, m, use_word, learn):
        gp, ok = [], []
        for k in range(0, len(ids), 512):
            g, o = batch(ids[k : k + 512], m, use_word, learn)
            gp.append(g); ok.append(o)
        return np.concatenate(gp), np.concatenate(ok)

    rep: dict = {}
    for name, m, use_word, epochs in (("word", word, True, a.word_epochs), ("shape", shape, False, a.shape_epochs)):
        sel = np.flatnonzero((d["split"] == 0) & (has_word[d["sig"]] if use_word else True))
        dev = {f"{L_SRC[s]}{'/curated' if k else '/running'}": np.flatnonzero((d["split"] == 1) & (d["src"] == s) & (d["kind"] == k) & (has_word[d["sig"]] if use_word else True))[: a.ndev]
               for s in range(5) for k in (1, 0)}
        for ep in range(epochs):
            rng.shuffle(sel)
            gp, ok = run(sel, m, use_word, True)
            line = {"train loss": round(float(-np.log(gp + 1e-9).mean()), 4), "train acc": round(100 * float(ok.mean()), 2)}
            for k, ids in dev.items():
                if len(ids) > 50:
                    gp, ok = run(ids, m, use_word, False)
                    line[k] = f"{100 * ok.mean():.2f} ({-np.log(gp + 1e-9).mean():.3f}, n={len(ids)})"
            print(name, "epoch", ep + 1, json.dumps(line, ensure_ascii=False), "nonzero", int((m.weights() != 0).sum()), flush=True)
            rep[name] = line
    return word, shape, stems, rep


def pack(w: np.ndarray) -> tuple[np.ndarray, float]:
    top = float(np.quantile(np.abs(w[w != 0]), 0.9995)) if (w != 0).any() else 1.0
    scale = top / 127
    return np.clip(np.rint(w / scale), -127, 127).astype(np.int8), scale


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--only", default="ezafe,readings")
    ap.add_argument("--least", type=int, default=12, help="occurrences a sound needs to get weights of its own")
    ap.add_argument("--ndev", type=int, default=6000)
    ap.add_argument("--ezafe-src", default="human,GPT-4o,GPTInformal,ManaTTS,CommonVoice")
    for n, bits, alpha, l1, l2, ep in (("ezafe", 21, 0.1, 0.6, 1.0, 3), ("word", 22, 0.12, 0.35, 1.0, 4), ("shape", 18, 0.08, 1.0, 1.0, 2)):
        ap.add_argument(f"--{n}-bits", type=int, default=bits)
        ap.add_argument(f"--{n}-alpha", type=float, default=alpha)
        ap.add_argument(f"--{n}-l1", type=float, default=l1)
        ap.add_argument(f"--{n}-l2", type=float, default=l2)
        ap.add_argument(f"--{n}-epochs", type=int, default=ep)
    a = ap.parse_args()
    out = dict(np.load(a.out)) if a.out.exists() else {}
    report = {}
    if "ezafe" in a.only:
        m, e = ezafe(a.prep, a)
        out["ezafe"], out["ezafe_scale"] = pack(m.weights())
        out["ezafe_bias"], out["ezafe_t"] = e["bias"], e["t"]
        report["ezafe"] = e["res"]
    if "readings" in a.only:
        word, shape, stems, rep = readings(a.prep, a)
        out["word"], out["word_scale"] = pack(word.weights())
        out["shape"], out["shape_scale"] = pack(shape.weights())
        out["stems"] = "\n".join(f"{k}\t{','.join(v)}" for k, v in sorted(stems.items()))
        report["readings"] = rep
    out["features"] = FEATURES
    np.savez_compressed(a.out, **out)
    print("wrote", a.out, a.out.stat().st_size, "bytes")
    if a.report:
        a.report.write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    main()
