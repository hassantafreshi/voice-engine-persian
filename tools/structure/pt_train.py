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
the check that the recipe generalises to words without training rows. Fold 4 of the written sentences is never trained
on; choices are made with --part tune, --part held gives the numbers of the finished recipe. All is scored on the engine's own prior.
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
LONGEST = 96          # words of a sentence; longer ones are not read
HELD, TUNE = 4, 3     # folds of the written sentences (folds.json)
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


class Rows:
    """The labelled words both trainers of the reading use (this one and pt_tagger.py): which are trained on, which are
    reported, and what the engine knows of each without the model. `a`: the options of `options`; `G`: the rows of
    HomoRich that may be used, None for all of the training and development part."""

    def __init__(self, a, G=None):
        with open(a.scratch + "/work/structure/data.pkl", "rb") as f:
            self.D = D = pickle.load(f)
        with open(a.scratch + "/work/structure/own_train.pkl", "rb") as f:
            self.own = own = pickle.load(f)
        with open(HERE.parents[2] / "src/pve/data/weights.json", encoding="utf-8") as f:
            ew = json.load(f)["base"]["reading"]
        self.a = a
        self.w_lex = float(ew["lex"])
        self.w_ext = torch.tensor([float(ew["word"]), 0.0, float(ew["shape"]), 0.0])
        self.H, self.csets = H, csets = D["hr"], D["csets"]
        if G is None:
            short = np.diff(H["off"]) <= LONGEST
            G = np.flatnonzero((H["split"][H["g_sent"]] < 2) & short[H["g_sent"]])
        self.G = G
        order_of = lambda w: zlib.crc32((w + (str(a.holdout_set) if a.holdout_set else "")).encode())
        hw = set(sorted(D["cur_words"], key=order_of)[: a.holdout])
        hw |= set(sorted({D["readings"][e[2][0]][0] for e in own} - hw, key=order_of)[: a.holdout_own])
        self.hidden = hw
        self.held = held = np.array([self.is_held(w) for w in D["cset_words"]])
        for cs in np.unique(H["g_cset"][np.isin(H["g_hg"], [i for i, w in enumerate(D["hg_names"]) if w in hw])]):
            held[cs] = True
        self.gold, self.weight, fstat = label_fixes(D, a.scratch) if a.fixes else (H["g_gold"], np.ones(len(H["g_gold"]), np.float32), {})
        gold_all = self.gold
        self.has_sense = np.asarray(D["r_sense"], bool)
        self.RF = torch.from_numpy(D["r_feat"])
        self.known = known = D["r_ident"] > 0
        for i, c in enumerate(csets):
            if held[i]:
                known[list(c)] = False
        for e in own:
            if self.is_held(D["readings"][e[2][0]][0]):
                known[list(e[2])] = False
        self.n_ident = int(D["r_ident"].max()) + 2
        self.RID = torch.from_numpy(np.where(known, D["r_ident"], 0).astype(np.int64))
        fold_of = np.array([e[7] for e in own])
        own_dev = fold_of == (TUNE if a.part == "tune" else HELD)
        own_held = np.array([self.is_held(D["readings"][e[2][0]][0]) for e in own])
        own_ok = ~own_held & (fold_of != HELD) & ~own_dev
        is_dev = H["split"][H["g_sent"][G]] == 1
        kind = H["g_kind"][G]
        usable = ~held[H["g_cset"][G]] & (self.weight[G] > 0)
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
        self.kind, self.behind = kind, behind
        self.pools = pools = [np.flatnonzero(~is_dev & usable & (kind == 1)), np.flatnonzero(~is_dev & usable & (kind == 0)), np.flatnonzero(own_ok)]
        mix = np.array([float(x) for x in a.mix.split(",")]) * np.array([len(p) > 0 for p in pools])
        self.mix = mix / mix.sum()
        self.rare = [np.ones(len(p), np.float32) for p in pools]
        for p in (1, 2) if a.rare else ():               # running text keeps the frequencies of the language
            reading = [csets[H["g_cset"][G[i]]][gold_all[G[i]]] if p == 1 else own[i][2][own[i][3]] for i in pools[p]]
            n = collections.Counter(reading)
            x = np.array([n[r] ** -a.rare for r in reading], np.float32)
            self.rare[p] = x / x.mean() if len(x) else x
        self.weight_of = [dict(zip(p.tolist(), r.tolist())) for p, r in zip(pools, self.rare)] if a.rare else None
        seen_form = np.zeros(len(csets), bool)           # the word form has a labelled occurrence in the training rows
        seen_form[np.unique(H["g_cset"][G[np.concatenate(pools[:2])]])] = True
        self.seen_words = {D["cset_words"][c] for c in np.flatnonzero(seen_form)}
        self.seen_form = seen_form | np.isin(np.array(D["cset_words"]), list(self.seen_words))
        dv = np.flatnonzero(is_dev & (self.weight[G] >= 1.0) & fair & ((H["g_sent"][G] % 4 == 0) == (a.part == "tune")))
        self.dev = [(0, int(j)) for j in dv] + [(2, int(j)) for j in np.flatnonzero(own_dev | (own_held & (fold_of != HELD)))]
        print("pools running/curated/written", [len(p) for p in pools], "mix", self.mix.round(2).tolist(), a.part, len(dv), "+", len(self.dev) - len(dv),
              "held words", len(hw), "label fixes", fstat, "engine weights lex/word/shape", self.w_lex, self.w_ext[0].item(), self.w_ext[2].item(), flush=True)

    def is_held(self, w: str) -> bool:
        return w in self.hidden or w.split(F.ZW)[0] in self.hidden

    def candidates(self, item) -> tuple[int, ...]:
        p, i = item
        return tuple(self.csets[self.H["g_cset"][self.G[i]]] if p < 2 else self.own[i][2])

    def complete(self, r) -> bool:
        return bool(self.has_sense[list(r)].all())

    def draw(self, rng, n: int) -> list[tuple[int, int]]:
        return [(int(p), int(rng.choice(self.pools[p]))) for p in rng.choice(3, n, p=self.mix)]

    def batch(self, items, train: bool, rng, vector):
        """items: (pool number, index). pool 0/1: index into G; pool 2: index into the written sentences.
        vector(readings) -> their description vectors. Everything a Head needs but the word and sentence vectors."""
        a, D, H = self.a, self.D, self.H
        rv, rf, fl, rid, ext, pri, gid, gold, wt, info = [], [], [], [], [], [], [], [], [], []
        for b, (p, i) in enumerate(items):
            r = np.asarray(self.candidates((p, i)))
            n = len(r)
            if p < 2:
                g = self.G[i]
                cs = H["g_cset"][g]
                lex = D["r_lex"][r]
                bal = D["cset_bal"][cs]
                k, hd, word = H["g_kind"][g], self.held[cs], D["cset_words"][cs]
                prior = self.w_lex * lex
                if k == 0 and train:
                    even = bal if bal is not None and not hd else np.log((np.exp(lex) + 0.3) / (1 + 0.3 * n))
                    prior = a.prior * prior + (1 - a.prior) * (1 - a.rare) * even       # the shares as the weights leave them
                o = H["g_off"][g]
                hide = hd or (train and rng.random() < 0.15)
                e = np.stack([F.ext_feats(None if hide else H["g_word"][o + j], None if (hide and not hd) else H["g_shape"][o + j]) for j in range(n)])
                gd, w, seen = self.gold[g], self.weight[g], bool(self.seen_form[cs])
            else:
                gd, lex, e = self.own[i][3:6]
                word = D["readings"][r[0]][0]
                prior = self.w_lex * lex * (a.prior if train else 1.0)
                k, w, hd, seen = 2, 1.0, self.is_held(word), word in self.seen_words
                if train and rng.random() < 0.15:
                    e = np.zeros_like(e)
            if train and self.weight_of:
                w = w * self.weight_of[int(k == 0) if p < 2 else 2][i]
            h, complete = self.has_sense[r], self.complete(r)
            v = vector(r)
            rv.append(torch.zeros_like(v) if a.gloss_gate and not complete else v)
            rf.append(self.RF[torch.from_numpy(r)])
            fl.append(torch.stack([torch.full((n,), float(complete)), torch.from_numpy(h).float()], 1))
            ids = self.RID[torch.from_numpy(r)]
            rid.append(torch.zeros_like(ids) if train and rng.random() < a.forget else ids)
            ext.append(torch.from_numpy(np.asarray(e, np.float32)))
            pri.append(torch.from_numpy(np.asarray(prior, np.float32)))
            gid += [b] * n
            gold += (np.arange(n) == gd).tolist()
            wt.append(float(w))
            info.append((int(k), bool(hd), complete, word, seen))
        return (torch.cat(rv), torch.cat(rf), torch.cat(fl), torch.cat(rid), torch.cat(ext), torch.cat(pri),
                torch.tensor(gid), torch.tensor(gold), torch.tensor(wt), info)

    def loss(self, net: Head, ctx, x):
        """ctx: [word vector, sentence vector] per item; x: what `batch` returned"""
        rv, rf, fl, rid, ext, pri, gid, gm, w, info = x
        sn, corr = net(ctx[gid], rv, rf, fl, rid)

        def gce(sc):
            m = torch.full((len(info),), -1e9).scatter_reduce(0, gid, sc, "amax")
            lse = torch.log(torch.zeros(len(info)).index_add_(0, gid, torch.exp(sc - m[gid]))) + m
            return ((lse - sc[gm]) * w).sum() / w.sum()

        return gce(corr + ext @ self.w_ext + pri) + 0.5 * gce(sn + pri)

    def report(self, net: Head, context, vector, out: str = "") -> dict[str, str]:
        """accuracy per group. context(items) -> [word vector, sentence vector]; with `out` also the outcome per row and
        what is left of the correction without its two word-specific sources (dev_rows.npz, read by pt_memory.py)"""
        net.eval()
        ok = collections.defaultdict(list)
        info = []
        with torch.no_grad():
            for i in range(0, len(self.dev), 512):
                rows = self.dev[i : i + 512]
                rv, rf, fl, rid, ext, pri, gid, gm, _w, inf = self.batch(rows, False, None, vector)
                ctx = context(rows)[gid]
                sn, corr = net(ctx, rv, rf, fl, rid)
                base = ext @ self.w_ext + pri
                scores = {"comb": corr + base, "net": sn + pri, "lin": base}
                if out:
                    zero_v, zero_f, zero_r = torch.zeros_like(rv), torch.zeros_like(fl), torch.zeros_like(rid)
                    for nm, (v, f, r) in {"noid": (rv, fl, zero_r), "nogloss": (zero_v, zero_f, rid), "neither": (zero_v, zero_f, zero_r)}.items():
                        scores[nm] = net(ctx, v, rf, f, r)[1] + base
                    p = [np.sort(pri[gid == b].numpy() / self.w_lex)[::-1] for b in range(len(inf))]
                    ok["gap"].append(np.array([x[0] - x[1] if len(x) > 1 else 99.0 for x in p]))
                    ok["g"].append(np.array([self.G[j] if q == 0 else -1 - j for q, j in rows]))
                for nm, s in scores.items():
                    best = torch.full((len(inf),), -1e9).scatter_reduce(0, gid, s, "amax")
                    ok[nm].append((s[gm] >= best - 1e-6).numpy())
                info += inf
        net.train()
        done = {k: np.concatenate(v) for k, v in ok.items()}
        k, h, cp, sf = (np.array([x[j] for x in info]) for j in (0, 1, 2, 4))
        cl = np.array([q != 0 or self.kind[j] == 0 or self.behind[j] > -1.8 for q, j in self.dev])
        H = self.H
        gold = [self.csets[H["g_cset"][g := self.G[j]]][self.gold[g]] if q == 0 else self.own[j][2][self.own[j][3]] for q, j in self.dev]
        count = collections.Counter(self.csets[H["g_cset"][g]][self.gold[g]] for g in self.G[self.pools[1]]) + collections.Counter(self.own[i][2][self.own[i][3]] for i in self.pools[2])
        few = np.array([count[r] < 30 for r in gold])
        source = np.array(["" if q == 0 else self.own[j][8] for q, j in self.dev])
        if out:
            seen = collections.Counter(self.D["cset_words"][c] for c in H["g_cset"][self.G[np.concatenate(self.pools[:2])]])
            words = np.array([x[3] for x in info])
            table = done | {"kind": k, "held": h, "complete": cp, "seen_form": sf, "word": words, "few": few, "source": source,
                            "reading": np.array(gold), "count": np.array([seen[w] for w in words])}
            np.savez(os.path.join(out, "dev_rows.npz"), **table)  # type: ignore[arg-type]

        def f3(m):
            return " ".join(f"{nm} {100 * done[nm][m].mean():.2f}" for nm in ("comb", "net", "lin")) + f" (n={m.sum()})" if m.any() else "-"

        def even(m):                                      # each reading counts the same, however many sentences it has
            by = collections.defaultdict(list)
            for r, x in zip(np.array(gold)[m], done["comb"][m]):
                by[r].append(x)
            return f"comb {100 * np.mean([np.mean(x) for x in by.values()]):.2f} (readings {len(by)})" if by else "-"

        res = {"curated seen": f3((k == 0) & ~h), "curated seen, by reading": even((k == 0) & ~h), "curated seen, reading with under 30 rows": f3((k == 0) & ~h & few),
               "held-out words": f3((k == 0) & h), "held-out, complete glosses": f3((k == 0) & h & cp), "held-out, by reading": even((k == 0) & h),
               "running": f3((k == 1) & ~h), "running, incomplete": f3((k == 1) & ~h & ~cp),
               "running, usual reading or close": f3((k == 1) & ~h & cl), "running, rare label": f3((k == 1) & ~h & ~cl),
               "running, form never labelled in training": f3((k == 1) & ~h & ~sf),
               "written": f3((k == 2) & ~h), "written, by reading": even((k == 2) & ~h), "written, held-out words": f3((k == 2) & h)}
        return res | {"written, " + s: f3((k == 2) & ~h & (source == s)) for s in sorted(set(source) - {""})}

    def checkpoint(self, net: Head) -> dict:
        """what pt_export.py packs"""
        return {"model": net.state_dict(), "dim": net.dim, "n_ident": self.n_ident, "known": self.known, "heldout": sorted(self.hidden),
                "trained_against": {"lex": self.w_lex, "word": float(self.w_ext[0]), "shape": float(self.w_ext[2])}, "args": vars(self.a)}


def options(ap: argparse.ArgumentParser) -> None:
    """what decides which rows are read and how: the same for both trainers"""
    ap.add_argument("--scratch", default=os.environ.get("PVE_SCRATCH", ""))
    ap.add_argument("--part", default="tune", choices=("tune", "held"),
                    help="tune: report a quarter of the development rows and fold 3 of the written sentences, which is then not trained on, "
                         "for choices; held: train on fold 3 too, report the rest and fold 4, once, for the final numbers")
    ap.add_argument("--holdout", type=int, default=0)
    ap.add_argument("--holdout-set", type=int, default=0)
    ap.add_argument("--holdout-own", type=int, default=0, help="hide this many further words of the written sentences")
    ap.add_argument("--mix", default="0.45,0.40,0.15", help="share of running, curated and written rows in a batch")
    ap.add_argument("--prior", type=float, default=0.5, help="prior under the curated and written rows in training: 0 the share of the readings among these rows, 1 the engine's; they are always scored on the engine's")
    ap.add_argument("--rare", type=float, default=0.0, help="a curated or written row weighs (rows of its reading) ** -RARE: 0 every row the same, 1 every reading the same")
    ap.add_argument("--forget", type=float, default=0.3, help="share of the words whose learned identities are hidden in training, so that the descriptions must do")
    ap.add_argument("--noise", type=float, default=1.8, help="a running label this far (nats) behind the usual reading is taken for a slip of the machine that romanised the text and is not trained on")
    ap.add_argument("--confirm", type=int, default=1, help="1: unless the curated rows teach that reading of the word too")
    ap.add_argument("--fixes", type=int, default=1)
    ap.add_argument("--gloss-gate", type=int, default=1, help="0: use the description vectors also of incomplete words")


def main():
    ap = argparse.ArgumentParser()
    options(ap)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.manual_seed(1)
    torch.set_num_threads(a.threads)
    rng = np.random.default_rng(1)
    os.makedirs(a.out, exist_ok=True)
    Z = np.load(a.feats)
    rows = Rows(a, Z["g"])
    GV, SV, sidx = Z["g_vec"], Z["s_vec"], Z["g_sidx"]   # float16; turned into float32 batch by batch
    OV = np.concatenate([Z["o_vec"], Z["o_svec"]], 1)
    RV = torch.from_numpy(Z["d_vec"].astype(np.float32))
    rpos = np.full(len(rows.D["readings"]), -1, np.int64)
    rpos[Z["rids"]] = Z["r_desc"]

    def vector(r):
        return RV[rpos[r]]

    def context(items):
        return torch.from_numpy(np.stack([np.concatenate([GV[i], SV[sidx[i]]]) if p < 2 else OV[i] for p, i in items]).astype(np.float32))

    net = Head(GV.shape[1], rows.n_ident)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    with open(os.path.join(a.out, "train.log"), "a", encoding="utf-8") as log:
        for step in range(1, a.steps + 1):
            items = rows.draw(rng, a.bs)
            loss = rows.loss(net, context(items), rows.batch(items, True, rng, vector))
            opt.zero_grad()
            loss.backward()
            opt.step()
            for g_ in opt.param_groups:
                g_["lr"] = a.lr * min(1, step / 200) * max(0.05, 1 - step / a.steps)
            if step == a.steps or (step % a.eval_every == 0 and a.part == "tune"):
                line = f"EVAL {step} loss {loss.item():.3f} {json.dumps(rows.report(net, context, vector, a.out if step == a.steps else ''))}"
                print(line, flush=True)
                log.write(line + "\n")
                log.flush()
                torch.save(rows.checkpoint(net), os.path.join(a.out, "final.pt"))


if __name__ == "__main__":
    main()
