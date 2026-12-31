"""Train the sense model: a light reading head on the frozen encoder features of tools/structure/pt_feats.py.

  python tools/structure/pt_train.py --feats FEATS.npz --out RUN_DIR [--holdout 0] [--holdout-set N] [--steps 6000]

Recipe of the product run (--holdout 0):
  rows      running text at its natural frequency, the curated homograph rows and the written sentences
  labels    corrected by DIR/data/work/label_fixes.jsonl (tools/structure/label_fixes.py); undecidable ones weigh 0.2
  choice    a word is in the running rows when its second most usual sound is not rarer than e^-6.2. The samples of
            tools/passes/prep.py ask that of the sounds other than the labelled one, so of a word with a very clear
            prior they hold only the rows labelled with a rare sound («به»: 458 of 153,454, none of them "be")
  slips     the labels of running text come from a machine romanisation. A label more than --noise behind the usual
            reading is not trained on unless 20 curated rows have that reading of the word as well (written sentences
            do not count: they exist for every rare reading, also for those the machine writes by mistake, «طور» tur)
            Where the label lacks a doubled consonant that another reading has, see doubt.py
  base      what the engine has without the model: its prior weight times the lexicon prior (running text; the
            balanced share for curated rows) plus its weights times the out-of-fold linear scores, all fixed;
            the head learns only the correction, which starts at zero
  glosses   the description vector of a reading is used only when every sound of the word has a gloss
            (pve.structure.features.sense_flags, the same test as pve.lexicon.all_glossed); else it is zero for all
With --holdout N the N curated words of set --holdout-set (and with --holdout-own M further words that only the
written sentences cover) are hidden in all their forms (rows, written sentences, identities) and reported apart:
the check that the recipe generalises to words without training rows. The written sentences that prep_own.py set
aside for development are never trained on; they are scored on the engine's own prior.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))
from doubt import undecided

from pve.structure import features as F

D_HEAD = 256
RIVAL = -6.2          # tools/passes/prep.py
N_FLAG = 2            # every sound of the word has a gloss; this sound has one


def fold(p: str) -> str:
    return re.sub(r"(.)\1", r"\1", p.replace("?", "").replace("ow", "o"))


class Head(nn.Module):
    """generic part: the word and sentence vectors against the description vector and grammar of the reading;
    specific part: the identity of a reading met in training, zero for any other. Returns (network alone,
    correction): the correction is what is added to the engine's base."""

    def __init__(self, dim: int, n_ident: int):
        super().__init__()
        d = D_HEAD
        self.dim = dim
        self.c = nn.Sequential(nn.Linear(2 * dim, d), nn.GELU(), nn.Linear(d, d))
        self.g = nn.Sequential(nn.Linear(dim + F.N_RFEAT + N_FLAG, d), nn.GELU(), nn.Linear(d, d))
        self.sim = nn.Linear(dim, d, bias=False)
        self.simq = nn.Linear(dim, d, bias=False)
        self.rsg = nn.Sequential(nn.Linear(3 * d + 3, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, 2))
        self.rid = nn.Embedding(n_ident, d, padding_idx=0)
        self.wide = nn.Embedding(n_ident, 2 * dim, padding_idx=0)
        self.rs = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, 2))
        self.wg = nn.Parameter(torch.zeros(1))
        nn.init.zeros_(self.wide.weight)
        last_s, last_g = self.rs[3], self.rsg[3]
        assert isinstance(last_s, nn.Linear) and isinstance(last_g, nn.Linear)
        nn.init.zeros_(last_s.weight)
        nn.init.zeros_(last_s.bias)
        nn.init.zeros_(last_g.weight[1:])
        nn.init.zeros_(last_g.bias)

    def forward(self, ctx, rv, rf, flags, rid):
        dim, d = self.dim, D_HEAD
        cos = nn.functional.cosine_similarity
        c = self.c(ctx)
        g = self.g(torch.cat([rv, rf, flags], 1))
        sims = torch.stack([cos(ctx[:, :dim], rv, dim=1), cos(ctx[:, dim:], rv, dim=1), (self.sim(ctx[:, :dim]) * self.simq(rv)).sum(1) / d**0.5], 1)
        sg = self.rsg(torch.cat([c, g, c * g, sims * flags[:, :1]], 1))
        q = self.rid(rid)
        ss = self.rs(torch.cat([c, q, c * q], 1))
        known = (rid > 0).float()
        w = (self.wide(rid) * ctx).sum(-1) / (2 * dim) ** 0.5
        return sg[:, 0] + known * (ss[:, 0] + w), sg[:, 1] + known * (ss[:, 1] + self.wg * w)


def label_fixes(D, scratch):
    """gold index and weight per labelled word after the corrections; (gold, weight, counts)"""
    H = D["hr"]
    gold = H["g_gold"].copy()
    weight = np.ones(len(gold), np.float32)
    path = scratch + "/data/work/label_fixes.jsonl"
    stat = collections.Counter()
    if not os.path.exists(path):
        return gold, weight, {"no file": 1}
    with open(scratch + "/data/work/homorich.pkl", "rb") as f:
        rows = pickle.load(f)
    by_text = collections.defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            by_text[x["text"]].append(x)
    plain = lambda w: w.replace(F.ZW, "").replace("ي", "ی").replace("ك", "ک")
    for g in range(len(gold)):
        fx = by_text.get(rows[H["row"][H["g_sent"][g]]]["g"])
        if not fx:
            continue
        cs = H["g_cset"][g]
        form = plain(D["cset_words"][cs])
        hit = [x for x in fx if plain(x["spelling"]) == form]
        if not hit:
            continue
        x = hit[0]
        if x["new"] is None:
            weight[g] = 0.2
            stat["low weight"] += 1
            continue
        new = fold(x["new"])
        keys = [fold(D["readings"][r][1]) for r in D["csets"][cs]]
        j = [i for i, k in enumerate(keys) if new == k] or [i for i, k in enumerate(keys) if new.startswith(k) and new[len(k) :] in ("e", "ye")]
        if j:
            stat["fixed" if j[0] != gold[g] else "already right"] += 1
            gold[g] = j[0]
        else:
            weight[g] = 0.0
            stat["new reading not offered, dropped"] += 1
    return gold, weight, dict(stat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=os.environ.get("PVE_SCRATCH", ""))
    ap.add_argument("--feats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout", type=int, default=0)
    ap.add_argument("--holdout-set", type=int, default=0)
    ap.add_argument("--holdout-own", type=int, default=0, help="hide this many further words of the written sentences")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mix", default="0.45,0.40,0.15", help="share of running, curated and written rows in a batch")
    ap.add_argument("--prior", type=float, default=0.5, help="prior under the curated and written rows in training: 0 the share of the readings among these rows, 1 the engine's; they are always scored on the engine's")
    ap.add_argument("--noise", type=float, default=1.8, help="a running label this far (nats) behind the usual reading is taken for a slip of the machine that romanised the text and is not trained on")
    ap.add_argument("--confirm", type=int, default=1, help="1: unless the curated rows teach that reading of the word too")
    ap.add_argument("--fixes", type=int, default=1)
    ap.add_argument("--gloss-gate", type=int, default=1, help="0: use the description vectors also of incomplete words")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.manual_seed(1)
    torch.set_num_threads(a.threads)
    rng = np.random.default_rng(1)
    os.makedirs(a.out, exist_ok=True)
    with open(a.scratch + "/work/structure/data.pkl", "rb") as f:
        D = pickle.load(f)
    with open(a.scratch + "/work/structure/own_train.pkl", "rb") as f:
        own = pickle.load(f)
    with open(HERE.parents[2] / "src/pve/data/weights.json", encoding="utf-8") as f:
        ew = json.load(f)["base"]["reading"]
    w_lex = float(ew["lex"])
    w_ext = torch.tensor([float(ew["word"]), 0.0, float(ew["shape"]), 0.0])
    H, csets = D["hr"], D["csets"]
    Z = np.load(a.feats)
    order_of = lambda w: zlib.crc32((w + (str(a.holdout_set) if a.holdout_set else "")).encode())
    hw = set(sorted(D["cur_words"], key=order_of)[: a.holdout])
    hw |= set(sorted({D["readings"][e[2][0]][0] for e in own} - hw, key=order_of)[: a.holdout_own])
    is_held = lambda w: w in hw or w.split(F.ZW)[0] in hw
    held = np.array([is_held(w) for w in D["cset_words"]])
    for cs in np.unique(H["g_cset"][np.isin(H["g_hg"], [i for i, w in enumerate(D["hg_names"]) if w in hw])]):
        held[cs] = True
    gold_all, weight_all, fstat = label_fixes(D, a.scratch) if a.fixes else (H["g_gold"], np.ones(len(H["g_gold"]), np.float32), {})
    G = Z["g"]
    GV, SV = Z["g_vec"], Z["s_vec"]                      # float16; turned into float32 batch by batch
    sidx = Z["g_sidx"]
    rpos = np.full(len(D["readings"]), -1, np.int64)
    rpos[Z["rids"]] = Z["r_desc"]
    RV = torch.from_numpy(Z["d_vec"].astype(np.float32))
    has_sense = np.asarray(D["r_sense"], bool)
    RF = torch.from_numpy(D["r_feat"])
    known = D["r_ident"] > 0
    for i, c in enumerate(csets):
        if held[i]:
            known[list(c)] = False
    for e in own:
        if is_held(D["readings"][e[2][0]][0]):
            known[list(e[2])] = False
    RID = torch.from_numpy(np.where(known, D["r_ident"], 0).astype(np.int64))
    OV = torch.from_numpy(np.concatenate([Z["o_vec"], Z["o_svec"]], 1).astype(np.float32))
    own_dev = np.array([len(e) > 6 and bool(e[6]) for e in own])
    own_held = np.array([is_held(D["readings"][e[2][0]][0]) for e in own])
    own_ok = ~own_held & ~own_dev
    is_dev = H["split"][H["g_sent"][G]] == 1
    kind = H["g_kind"][G]
    usable = ~held[H["g_cset"][G]] & (weight_all[G] > 0)
    second = np.array([np.sort(D["r_lex"][list(c)])[-2] if len(c) > 1 else -99.0 for c in csets])
    fair = (kind != 1) | (second[H["g_cset"][G]] > RIVAL)
    phones = [[D["readings"][r][1] for r in c] for c in csets]
    single = np.array([k == 1 and undecided(phones[c], D["r_lex"][list(csets[c])], int(g)) for c, g, k in zip(H["g_cset"][G], gold_all[G], kind)])
    print("running labels that differ from another reading by a doubled consonant", int((single & usable & ~is_dev).sum()), "train", int((single & is_dev).sum()), "dev", flush=True)
    fair &= ~single
    print("running rows left out, chosen by their label or undecided", int((~fair & usable & ~is_dev).sum()), "train", int((~fair & is_dev).sum()), "dev", flush=True)
    usable &= fair
    behind = np.array([D["r_lex"][csets[c][g]] - max(D["r_lex"][list(csets[c])]) for c, g in zip(H["g_cset"][G], gold_all[G])])
    taught = collections.Counter((D["cset_words"][H["g_cset"][g]], csets[H["g_cset"][g]][gold_all[g]]) for g in G[~is_dev & (kind == 0)])
    confirmed = np.array([taught[D["cset_words"][c], csets[c][g]] >= 20 for c, g in zip(H["g_cset"][G], gold_all[G])])
    clean = (kind != 1) | (behind > -a.noise) | (confirmed & bool(a.confirm))
    print("running labels taken for noise", int((~clean & usable & ~is_dev).sum()), "train", int((~clean & fair & is_dev).sum()), "dev", flush=True)
    usable &= clean
    pools = [np.flatnonzero(~is_dev & usable & (kind == 1)), np.flatnonzero(~is_dev & usable & (kind == 0)), np.flatnonzero(own_ok)]
    mix = np.array([float(x) for x in a.mix.split(",")])
    mix = mix * np.array([len(p) > 0 for p in pools])
    mix /= mix.sum()
    seen_form = np.zeros(len(csets), bool)               # the word form has a labelled occurrence in the training rows
    seen_form[np.unique(H["g_cset"][G[np.concatenate(pools[:2])]])] = True
    seen_words = {D["cset_words"][c] for c in np.flatnonzero(seen_form)}
    seen_form |= np.isin(np.array(D["cset_words"]), list({D["cset_words"][c] for c in np.flatnonzero(seen_form)}))
    dv = np.flatnonzero(is_dev & (weight_all[G] >= 1.0) & fair)
    if len(dv) > 30000:
        dv = np.sort(rng.choice(dv, 30000, replace=False))
    dev_rows = [(0, int(j)) for j in dv] + [(2, int(j)) for j in np.flatnonzero(own_dev | own_held)]

    def reading_side(r):
        """vectors, grammar, flags of the candidate sounds of one word"""
        r = np.asarray(r)
        h = has_sense[r]
        complete = bool(h.all())
        rv = RV[rpos[r]]
        if a.gloss_gate and not complete:
            rv = torch.zeros_like(rv)
        flags = torch.stack([torch.full((len(r),), float(complete)), torch.from_numpy(h).float()], 1)
        return rv, RF[torch.from_numpy(r)], flags, complete

    def batch(items, train):
        """items: (pool number, index). pool 0/1: index into G; pool 2: index into the written sentences"""
        ctx, rv, rf, fl, rid, ext, pri, gid, gold, wt, info = [], [], [], [], [], [], [], [], [], [], []
        for b, (p, i) in enumerate(items):
            if p < 2:
                g = G[i]
                cs = H["g_cset"][g]
                r = np.asarray(csets[cs])
                n = len(r)
                c = torch.from_numpy(np.concatenate([GV[i], SV[sidx[i]]]).astype(np.float32))
                lex = D["r_lex"][r]
                bal = D["cset_bal"][cs]
                k = H["g_kind"][g]
                prior = w_lex * lex
                if k == 0 and train:
                    even = bal if bal is not None and not held[cs] else np.log((np.exp(lex) + 0.3) / (1 + 0.3 * n))
                    prior = a.prior * prior + (1 - a.prior) * even
                o = H["g_off"][g]
                hide = held[cs] or (train and rng.random() < 0.15)
                e = np.stack([F.ext_feats(None if hide else H["g_word"][o + j], None if (hide and not held[cs]) else H["g_shape"][o + j]) for j in range(n)])
                gd, w, hd, word = gold_all[g], weight_all[g], held[cs], D["cset_words"][cs]
            else:
                _tids, _tok, r, gd, lex, e = own[i][:6]
                r = np.asarray(r)
                n = len(r)
                c = OV[i]
                word = D["readings"][r[0]][0]
                prior = w_lex * lex * (a.prior if train else 1.0)
                k, w, hd = 2, 1.0, is_held(word)
                if train and rng.random() < 0.15:
                    e = np.zeros_like(e)
            v, f, flags, complete = reading_side(r)
            ids = RID[torch.from_numpy(r)]
            if train and rng.random() < 0.3:
                ids = torch.zeros_like(ids)
            ctx.append(c.expand(n, -1))
            rv.append(v)
            rf.append(f)
            fl.append(flags)
            rid.append(ids)
            ext.append(torch.from_numpy(np.asarray(e, np.float32)))
            pri.append(torch.from_numpy(np.asarray(prior, np.float32)))
            gid += [b] * n
            gold += (np.arange(n) == gd).tolist()
            wt.append(float(w))
            info.append((int(k), bool(hd), complete, word))
            info[-1] += (bool(seen_form[H["g_cset"][G[i]]]) if p < 2 else word in seen_words,)
        return (torch.cat(ctx), torch.cat(rv), torch.cat(rf), torch.cat(fl), torch.cat(rid), torch.cat(ext), torch.cat(pri),
                torch.tensor(gid), torch.tensor(gold), torch.tensor(wt), info)

    def gce(sc, gid, gm, n, w):
        m = torch.full((n,), -1e9).scatter_reduce(0, gid, sc, "amax")
        lse = torch.log(torch.zeros(n).index_add_(0, gid, torch.exp(sc - m[gid]))) + m
        return ((lse - sc[gm]) * w).sum() / w.sum()

    net = Head(GV.shape[1], int(D["r_ident"].max()) + 2)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    print("pools running/curated/written", [len(p) for p in pools], "mix", mix.round(2).tolist(), "dev", len(dv), "held words", len(hw),
          "label fixes", fstat, "engine weights lex/word/shape", w_lex, w_ext[0].item(), w_ext[2].item(), flush=True)

    def evaluate(final=False):
        """accuracy per group; with final=True also the per-row outcome and what is left of the correction without
        its two word-specific sources (dev_rows.npz, read by tools/structure/pt_memory.py)"""
        net.eval()
        ok = {"comb": [], "net": [], "lin": []}
        if final:
            ok |= {"noid": [], "nogloss": [], "neither": [], "gap": [], "g": []}
        info = []
        with torch.no_grad():
            for i in range(0, len(dev_rows), 512):
                rows = dev_rows[i : i + 512]
                ctx, rv, rf, fl, rid, ext, pri, gid, gm, _w, inf = batch(rows, False)
                sn, corr = net(ctx, rv, rf, fl, rid)
                base = ext @ w_ext + pri
                for nm, s in (("comb", corr + base), ("net", sn + pri), ("lin", base)):
                    best = torch.full((len(inf),), -1e9).scatter_reduce(0, gid, s, "amax")
                    ok[nm].append((s[gm] >= best - 1e-6).numpy())
                if final:
                    zero_v, zero_f = torch.zeros_like(rv), torch.zeros_like(fl)
                    for nm, (v, f, r) in {"noid": (rv, fl, torch.zeros_like(rid)), "nogloss": (zero_v, zero_f, rid),
                                          "neither": (zero_v, zero_f, torch.zeros_like(rid))}.items():
                        s = net(ctx, v, rf, f, r)[1] + base
                        best = torch.full((len(inf),), -1e9).scatter_reduce(0, gid, s, "amax")
                        ok[nm].append((s[gm] >= best - 1e-6).numpy())
                    p = [np.sort(pri[gid == b].numpy() / w_lex)[::-1] for b in range(len(inf))]
                    ok["gap"].append(np.array([x[0] - x[1] if len(x) > 1 else 99.0 for x in p]))
                    ok["g"].append(np.array([G[j] if q == 0 else -1 - j for q, j in rows]))
                info += inf
        net.train()
        ok = {k: np.concatenate(v) for k, v in ok.items()}
        k = np.array([x[0] for x in info])
        h = np.array([x[1] for x in info])
        cp = np.array([x[2] for x in info])
        sf = np.array([x[4] for x in info])
        cl = np.array([q != 0 or kind[j] == 0 or behind[j] > -1.8 for q, j in dev_rows])

        if final:
            words = np.array([x[3] for x in info])
            tr_words = np.concatenate([pools[0], pools[1]])
            seen = collections.Counter(D["cset_words"][c] for c in H["g_cset"][G[tr_words]])
            np.savez(os.path.join(a.out, "dev_rows.npz"), kind=k, held=h, complete=cp, seen_form=sf, word=words,
                     count=np.array([seen[w] for w in words]), **ok)

        def f3(m):
            return f"comb {100 * ok['comb'][m].mean():.2f} net {100 * ok['net'][m].mean():.2f} lin {100 * ok['lin'][m].mean():.2f} (n={m.sum()})" if m.any() else "-"

        return {"curated seen": f3((k == 0) & ~h), "curated seen, complete glosses": f3((k == 0) & ~h & cp), "held-out words": f3((k == 0) & h),
                "held-out, complete glosses": f3((k == 0) & h & cp), "held-out, incomplete": f3((k == 0) & h & ~cp),
                "running": f3((k == 1) & ~h), "running, complete glosses": f3((k == 1) & ~h & cp), "running, incomplete": f3((k == 1) & ~h & ~cp),
                "running, usual reading or close": f3((k == 1) & ~h & cl), "running, rare label": f3((k == 1) & ~h & ~cl),
                "running, form labelled in training": f3((k == 1) & ~h & sf), "running, form never labelled in training": f3((k == 1) & ~h & ~sf),
                "running, incomplete, form never labelled in training": f3((k == 1) & ~h & ~cp & ~sf),
                "written development sentences": f3((k == 2) & ~h), "written, complete glosses": f3((k == 2) & ~h & cp),
                "written, held-out words": f3((k == 2) & h)}

    log = open(os.path.join(a.out, "train.log"), "a", encoding="utf-8")  # noqa: SIM115
    for step in range(1, a.steps + 1):
        which = rng.choice(3, a.bs, p=mix)
        items = [(int(p), int(rng.choice(pools[p]))) for p in which]
        ctx, rv, rf, fl, rid, ext, pri, gid, gm, w, inf = batch(items, True)
        sn, corr = net(ctx, rv, rf, fl, rid)
        loss = gce(corr + ext @ w_ext + pri, gid, gm, len(inf), w) + 0.5 * gce(sn + pri, gid, gm, len(inf), w)
        opt.zero_grad()
        loss.backward()
        opt.step()
        for g_ in opt.param_groups:
            g_["lr"] = a.lr * min(1, step / 200) * max(0.05, 1 - step / a.steps)
        if step % a.eval_every == 0 or step == a.steps:
            line = f"EVAL {step} loss {float(loss):.3f} {json.dumps(evaluate(final=step == a.steps))}"
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
            torch.save({"model": net.state_dict(), "dim": GV.shape[1], "n_ident": int(D["r_ident"].max()) + 2, "known": known, "heldout": sorted(hw),
                        "trained_against": {"lex": w_lex, "word": float(w_ext[0]), "shape": float(w_ext[2])}, "args": vars(a)}, os.path.join(a.out, "final.pt"))
    log.close()


if __name__ == "__main__":
    main()
