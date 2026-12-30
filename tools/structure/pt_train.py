"""Run C: a light reading head on frozen pretrained features (tools/structure/pt_feats.py). Experiment code, not shipped.

  python tools/structure/pt_train.py --feats FEATS.npz [--holdout 40] [--steps 3000]

Same task, same development rows, same held-out words and the same report as train.py (comb / net / lin), so the
numbers compare directly with a from-scratch run trained on the same sentences (train.py --subset).
"""
from __future__ import annotations
import argparse, json, os, pickle, sys, zlib
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from pve.structure import features as F
ap = argparse.ArgumentParser()
ap.add_argument("--scratch", default=os.environ.get("PVE_SCRATCH", "/tmp/claude-0/s/287057087961/scratchpad"))
ap.add_argument("--feats", required=True)
ap.add_argument("--holdout", type=int, default=40)
ap.add_argument("--holdout-set", type=int, default=0, help="which set of held-out words (0 = the set of train.py)")
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--no-gloss", type=int, default=0, help="ablation: hide the description vectors of the readings")
ap.add_argument("--save-subset", default="")
a = ap.parse_args(); torch.manual_seed(1); torch.set_num_threads(1); rng = np.random.default_rng(1)
D = pickle.load(open(a.scratch + "/work/structure/data.pkl", "rb")); H = D["hr"]; csets = D["csets"]
Z = np.load(a.feats)
if a.save_subset: np.savez(a.save_subset, hr=Z["train"], ud=np.zeros(0, np.int64))
hw = set(sorted(D["cur_words"], key=lambda w: zlib.crc32((w + (str(a.holdout_set) if a.holdout_set else "")).encode()))[: a.holdout])
held = np.array([w in hw or w.split(F.ZW)[0] in hw for w in D["cset_words"]])
for cs_ in np.unique(H["g_cset"][np.isin(H["g_hg"], [i for i, w in enumerate(D["hg_names"]) if w in hw])]): held[cs_] = True
G = Z["g"]; GV = torch.from_numpy(Z["g_vec"].astype(np.float32)); SV = torch.from_numpy(Z["s_vec"].astype(np.float32))
rpos = {int(r): i for i, r in enumerate(Z["rids"])}; RV = torch.from_numpy(Z["r_vec"].astype(np.float32))
if a.no_gloss: RV = torch.zeros_like(RV)
RF = torch.from_numpy(D["r_feat"]); RPH = torch.from_numpy(D["r_ph"].astype(np.int64)); RID = torch.from_numpy(D["r_ident"].astype(np.int64))
KNOWN = D["r_ident"] > 0
for i, c_ in enumerate(csets):
    if held[i]: KNOWN[c_] = False
KNOWN = torch.from_numpy(KNOWN)
is_dev = H["split"][H["g_sent"][G]] == 1
tr = np.flatnonzero(~is_dev & ~held[H["g_cset"][G]]); dv = np.flatnonzero(is_dev)
dim = GV.shape[1]; d = 256

class Head(nn.Module):
    """generic part: sentence and word vector against the description vector of the reading (and its grammar);
    specific part: the identity of a reading met in training, zero for any other."""
    def __init__(s):
        super().__init__()
        s.c = nn.Sequential(nn.Linear(2 * dim, d), nn.GELU(), nn.Linear(d, d))
        s.g = nn.Sequential(nn.Linear(dim + F.N_RFEAT, d), nn.GELU(), nn.Linear(d, d))
        s.sim = nn.Linear(dim, d, bias=False); s.simq = nn.Linear(dim, d, bias=False)       # learned similarity of word/sentence and description
        s.rsg = nn.Sequential(nn.Linear(3 * d + 3, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, 2))
        s.rid = nn.Embedding(int(D["r_ident"].max()) + 2, d, padding_idx=0); s.wide = nn.Embedding(int(D["r_ident"].max()) + 2, 2 * dim, padding_idx=0); nn.init.zeros_(s.wide.weight)
        s.rs = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, 2)); s.ext = nn.Parameter(torch.tensor([0.7, 0.0, 0.3, 0.0]))
        nn.init.zeros_(s.rs[3].weight); nn.init.zeros_(s.rs[3].bias); nn.init.zeros_(s.rsg[3].weight[1:]); nn.init.zeros_(s.rsg[3].bias); s.wg = nn.Parameter(torch.zeros(1))
    def forward(s, ctx, rv, rf, rph, rid, ext):
        c = s.c(ctx); g = s.g(torch.cat([rv, rf], 1)); cos = torch.nn.functional.cosine_similarity
        sims = torch.stack([cos(ctx[:, :dim], rv, dim=1), cos(ctx[:, dim:], rv, dim=1), (s.sim(ctx[:, :dim]) * s.simq(rv)).sum(1) / d ** 0.5], 1)
        sg = s.rsg(torch.cat([c, g, c * g, sims], 1))
        q = s.rid(rid); ss = s.rs(torch.cat([c, q, c * q], 1)); known = (rid > 0).float()
        w = (s.wide(rid) * ctx).sum(-1) / dim ** 0.5
        net = sg[:, 0] + known * (ss[:, 0] + w)
        return net, sg[:, 1] + known * (ss[:, 1] + s.wg * w) + ext @ s.ext

HAS_SENSE = np.array([any("a" <= ch.lower() <= "z" for ch in r[4]) for r in D["readings"]])
def batch(idx, train):
    ctx, rv, rf, rph, rid, ext, pri, gid, gold, info = [], [], [], [], [], [], [], [], [], []
    for b, i in enumerate(idx):
        g = G[i]; cs = H["g_cset"][g]; r = csets[cs]; n = len(r); kind = H["g_kind"][g]
        ctx.append(torch.cat([GV[i], SV[i]]).expand(n, -1)); rr = torch.from_numpy(r.astype(np.int64))
        rv.append(RV[[rpos[int(x)] for x in r]]); rf.append(RF[rr]); rph.append(RPH[rr])
        ids = torch.where(KNOWN[rr], RID[rr], torch.zeros_like(rr))
        if train and rng.random() < 0.3: ids = torch.zeros_like(ids)
        rid.append(ids)
        lex = D["r_lex"][r]; bal = D["cset_bal"][cs]
        pri.append(torch.from_numpy(lex if kind == 1 else bal if bal is not None and not held[cs] else np.log((np.exp(lex) + 0.3) / (1 + 0.3 * n))))
        o = H["g_off"][g]; hide = held[cs] or (train and rng.random() < 0.15)
        ext.append(torch.from_numpy(np.stack([F.ext_feats(None if hide else H["g_word"][o + j], None if (hide and not held[cs]) else H["g_shape"][o + j]) for j in range(n)])))
        gid += [b] * n; gold += (np.arange(n) == H["g_gold"][g]).tolist(); info.append((kind, held[cs], bool(HAS_SENSE[r].all()), D["cset_words"][cs]))
    return torch.cat(ctx), torch.cat(rv), torch.cat(rf), torch.cat(rph), torch.cat(rid), torch.cat(ext), torch.cat(pri).float(), torch.tensor(gid), torch.tensor(gold), info

def gce(sc, gid, gm, n, w=None):
    m = torch.full((n,), -1e9).scatter_reduce(0, gid, sc, "amax")
    lse = torch.log(torch.zeros(n).index_add_(0, gid, torch.exp(sc - m[gid]))) + m
    nll = lse - sc[gm]
    return nll.mean() if w is None else (nll * w).sum() / w.sum()

net = Head(); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
print("train groups", len(tr), "dev groups", len(dv), "params", sum(p.numel() for p in net.parameters()), flush=True)
def evaluate():
    net.eval(); ok = {"comb": [], "net": [], "lin": []}; info = []
    with torch.no_grad():
        for i in range(0, len(dv), 512):
            ctx, rv, rf, rph, rid, ext, pri, gid, gm, inf = batch(dv[i: i + 512], False)
            sn, sc = net(ctx, rv, rf, rph, rid, ext); lin = ext @ net.ext + pri
            for nm, s_ in (("comb", sc + pri), ("net", sn + pri), ("lin", lin)):
                best = torch.full((len(inf),), -1e9).scatter_reduce(0, gid, s_, "amax"); ok[nm].append((s_[gm] >= best - 1e-6).numpy())
            info += inf
    net.train(); ok = {k: np.concatenate(v) for k, v in ok.items()}; k = np.array([x[0] for x in info]); h = np.array([x[1] for x in info])
    f3 = lambda m: "comb %.2f net %.2f lin %.2f (n=%d)" % (100 * ok["comb"][m].mean(), 100 * ok["net"][m].mean(), 100 * ok["lin"][m].mean(), m.sum())
    sense = np.array([x[2] for x in info]); words = np.array([x[3] for x in info]); m = (k == 0) & h
    per = sorted(float(ok["net"][m & (words == w)].mean()) for w in set(words[m].tolist()) if (m & (words == w)).sum() >= 5)
    return {"read_tgt": f3((k == 0) & ~h), "read_tgt_HELDOUT": f3(m), "HELDOUT every reading has a sense": f3(m & sense), "HELDOUT some reading without": f3(m & ~sense) if (m & ~sense).any() else "-",
            "HELDOUT forms": len(set(words[m].tolist())), "forms with a sense for every reading": len(set(words[m & sense].tolist())),
            "HELDOUT net per form (>=5 rows): median %.0f, quartiles %.0f-%.0f" % (100 * np.median(per), 100 * np.quantile(per, .25), 100 * np.quantile(per, .75)) if per else "": "",
            "read_nat": f3((k == 1) & ~h)}
for step in range(1, a.steps + 1):
    idx = rng.choice(tr, a.bs)
    ctx, rv, rf, rph, rid, ext, pri, gid, gm, inf = batch(idx, True)
    sn, sc = net(ctx, rv, rf, rph, rid, ext); w = torch.tensor([1.0 if k == 0 else 0.3 for k, *_ in inf])
    loss = gce(sc + pri, gid, gm, len(inf), w) + 0.5 * gce(sn + pri, gid, gm, len(inf), w)
    opt.zero_grad(); loss.backward(); opt.step()
    for g_ in opt.param_groups: g_["lr"] = a.lr * min(1, step / 200) * max(0.05, 1 - step / a.steps)
    if step % 500 == 0 or step == a.steps: print("EVAL", step, "loss %.3f" % float(loss), json.dumps(evaluate()), flush=True)
