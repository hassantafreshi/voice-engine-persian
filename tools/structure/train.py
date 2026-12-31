"""Train the structural model (multi-task). CPU friendly; checkpoints and logs; resumable.

  python tools/structure/train.py --out RUN [--ud 1] [--steps N] [--threads 2] ...

Data comes from prep.py. Nothing here reads the challenge set, SentenceBench or the HomoRich test split
(the split field is honoured: train for training, dev for the progress report).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DEFAULT, Net

from pve.structure import features as F

ap = argparse.ArgumentParser()
ap.add_argument("--scratch", default=os.environ["PVE_SCRATCH"])
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=20000)
ap.add_argument("--bs", type=int, default=48)
ap.add_argument("--ud-bs", type=int, default=24)
ap.add_argument("--lr", type=float, default=1.5e-3)
ap.add_argument("--threads", type=int, default=1, help="1 per process: 2 threads thrash on a loaded machine (measured 10x slower)")
ap.add_argument("--ud", type=int, default=1, help="use UD sentences (POS, dependencies, name)")
ap.add_argument("--ud-ez", type=int, default=1, help="use the ezafe labels derived from UD trees")
ap.add_argument("--hr-ez", default="GPT-4o,human,GPTInformal,ManaTTS,CommonVoice", help="HomoRich sources whose ezafe labels (derived from the phones, as tools/passes/prep.py does) are used")
ap.add_argument("--nat-rows", type=float, default=0.4, help="share of rows without a homograph target kept in the pool")
ap.add_argument("--ext-drop", type=float, default=0.15, help="probability of hiding the linear scores of a group (the engine may run without them)")
ap.add_argument("--net-loss", type=float, default=0.5, help="weight of the loss on the network alone (without the linear scores)")
ap.add_argument("--kb", type=float, default=0.3, help="weight of non-target (natural-frequency) reading labels")
ap.add_argument("--cloze", type=float, default=0.0, help="weight of the gloss cloze task")
ap.add_argument("--holdout-set", type=int, default=0, help="which set of held-out words")
ap.add_argument("--holdout", type=int, default=0, help="hold N curated words out of training entirely (zero-shot study)")
ap.add_argument("--no-desc", type=int, default=0, help="ablation: hide POS/flags/gloss of readings (phones only)")
ap.add_argument("--id-drop", type=float, default=0.3, help="probability of hiding the identity of the candidate readings of a group")
ap.add_argument("--extra", default="", help="pickle of extra sentences with reading labels (own written sentences)")
ap.add_argument("--silver", default="", help="npz with teacher labels on HomoRich text (pos, head, rel, ez); replaces UD sentences")
ap.add_argument("--subset", default="", help="npz with hr (and ud) sentence ids: train on these only (data-size studies)")
ap.add_argument("--cfg", default="{}")
ap.add_argument("--init", default="")
ap.add_argument("--eval-every", type=int, default=1000)
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()
torch.set_num_threads(args.threads); torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
S = args.scratch; os.makedirs(args.out, exist_ok=True)
log = open(args.out + "/train.log", "a")  # noqa: SIM115 - open for the whole run
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
P("args", json.dumps(vars(args)))

D = pickle.loads(Path(S + "/work/structure/data.pkl").read_bytes())
TC = torch.from_numpy(D["type_chars"].astype(np.int64)); TW = torch.from_numpy(D["type_wid"].astype(np.int64))
R_PH = torch.from_numpy(D["r_ph"].astype(np.int64)); R_FEAT = torch.from_numpy(D["r_feat"]); R_GLOSS = torch.from_numpy(D["r_gloss"].astype(np.int64))
if args.no_desc:
    R_FEAT = torch.zeros_like(R_FEAT); R_FEAT[:, len(F.UPOS)] = 1.0; R_GLOSS = torch.zeros_like(R_GLOSS)
H = D["hr"]; U = D["ud"]; csets = D["csets"]
cfg = dict(DEFAULT); cfg.update(vocab=len(D["vocab"]), n_rel=len(D["rels"]), n_rid=int(D["r_ident"].max()) + 513); cfg.update(json.loads(args.cfg))
R_IDENT = torch.from_numpy(D["r_ident"].astype(np.int64)); R_LEX = D["r_lex"]
net = Net(cfg)
if args.init:
    sd = torch.load(args.init, map_location="cpu", weights_only=False)["model"]; own = net.state_dict()
    for k_, v_ in list(sd.items()):                  # a table that grew (new identity ids): keep the rows that exist
        if k_ in own and v_.shape != own[k_].shape:
            t_ = own[k_].clone(); n_ = min(len(v_), len(t_)); t_[:n_] = v_[:n_]; sd[k_] = t_
    P("init", net.load_state_dict(sd, strict=False))
P("params", sum(p.numel() for p in net.parameters()))

# ---- HomoRich indices
hsplit = H["split"]; hoff = H["off"]
ez_ok_src = np.isin(H["src"], [D["src"].index(s) for s in args.hr_ez.split(",") if s])
order = np.argsort(H["g_sent"], kind="stable")
gs = {k: H[k][order] for k in ("g_sent", "g_tok", "g_cset", "g_gold", "g_kind", "g_hg")}; gs["a"] = H["g_off"][:-1][order]
gstart = np.searchsorted(gs["g_sent"], np.arange(len(hsplit) + 1))
held = np.zeros(len(csets), bool)
if args.holdout:
    hw = set(sorted(D["cur_words"], key=lambda w: zlib.crc32((w + (str(args.holdout_set) if args.holdout_set else "")).encode()))[: args.holdout])
    # a held-out word is hidden in all its forms: the word itself, forms built on it, and every row where it is the target
    held = np.array([w in hw or w.split(F.ZW)[0] in hw for w in D["cset_words"]])
    for cs_ in np.unique(H["g_cset"][np.isin(H["g_hg"], [i for i, w in enumerate(D["hg_names"]) if w in hw])]): held[cs_] = True
    P("held-out words", " ".join(sorted(hw)), "forms", int(held.sum()))
    Path(args.out + "/heldout_words.json").write_text(json.dumps(sorted(hw), ensure_ascii=False), "utf-8")
KNOWN = D["r_ident"] > 0                             # readings whose identity embedding is trained
for i, c_ in enumerate(csets):
    if held[i]: KNOWN[c_] = False
htrain = np.flatnonzero(hsplit == 0); hdev = np.flatnonzero(hsplit == 1)
hlen = np.diff(hoff)
htrain = htrain[hlen[htrain] <= 64]
if args.subset: htrain = np.intersect1d(htrain, np.load(args.subset)["hr"])
has_tgt = np.zeros(len(hsplit), bool); has_tgt[H["g_sent"][H["g_kind"] == 0]] = True
def prior_of(cs, kind):
    """the offset of a group: the balanced share for a curated row of a known word, else the lexicon prior (smoothed for a curated row)"""
    lex = R_LEX[csets[cs]]
    if kind == 1: return lex
    b = D["cset_bal"][cs]
    return b if b is not None and not held[cs] else np.log((np.exp(lex) + 0.3) / (1 + 0.3 * len(lex)))
htrain = htrain[has_tgt[htrain] | (rng.random(len(htrain)) < args.nat_rows)]       # rows without a curated target are mostly natural text

# ---- gloss cloze pool: readings of dictionary words that have a gloss and a single reading
CLZ = None
if args.cloze > 0:
    DICT = pickle.loads(Path(S + "/work/structure/dict_snapshot.pkl").read_bytes())
    tmap = {}; gl: list = []
    cur = set(D["cset_words"])
    for ti, t in enumerate(D["types"]):
        e = DICT.get(t)
        if e and len(e) == 1 and t not in cur:
            g = next(iter(e.values()))["gloss"]
            if g:
                ids = F.gloss_ids(g)
                if ids[1] > 0 or ids[0] > 0: tmap[ti] = len(gl); gl.append(ids)
    CLZ = (np.array([tmap.get(i, -1) for i in range(len(D["types"]))]), torch.from_numpy(np.stack(gl)))
    P("cloze: types with a gloss", len(gl))

EXTRA = pickle.loads(Path(args.extra).read_bytes()) if args.extra else None   # list of (type ids, tok idx, [rids], gold pos, prior [n], linear scores [n,4])
if EXTRA:
    for e_ in EXTRA: KNOWN[e_[2]] = D["r_ident"][e_[2]] > 0
KNOWN_T = torch.from_numpy(KNOWN)
def rids_of(pr_t, train, ngroups=None, gid=None):
    r = torch.where(KNOWN_T[pr_t], R_IDENT[pr_t], torch.zeros_like(pr_t))
    if train and args.id_drop > 0:
        d = torch.from_numpy((rng.random(ngroups) < args.id_drop)[gid]); r = torch.where(d, torch.zeros_like(r), r)
    return r
SILVER = np.load(args.silver) if args.silver else None


def pad_batch(seqs):
    B = len(seqs); T = max(len(s) for s in seqs)
    ids = np.zeros((B, T), np.int64)
    for b, s in enumerate(seqs): ids[b, : len(s)] = s
    return ids

def encode_batch(ids, train):
    mask = torch.from_numpy(ids > 0)
    uniq, inv = np.unique(ids, return_inverse=True)
    wids = TW[uniq]
    if train:                                        # word dropout: rare-word robustness
        drop = torch.rand(len(uniq)) < 0.12
        wids = torch.where(drop & (wids > 2), torch.ones_like(wids), wids)
    h = net.encode(TC[uniq], wids, torch.from_numpy(inv.reshape(ids.shape)), mask)
    return h, mask

def group_ce(scores, gid, gold_mask, ng, w=None):
    m = torch.full((ng,), -1e9).scatter_reduce(0, gid, scores, "amax")
    lse = torch.log(torch.zeros(ng).index_add_(0, gid, torch.exp(scores - m[gid]))) + m
    nll = lse - scores[gold_mask]
    return (nll * w).sum() / w.sum() if w is not None else nll.mean()

def hr_groups(sents, train):
    """-> pair arrays for the reading head: (batch row, token, rid, group id), gold flags, kinds, group weights, prior, linear scores"""
    pb, pt, pr, pg, gold, kinds, wts, pri, ext = [], [], [], [], [], [], [], [], []
    g = 0
    for b, si in enumerate(sents):
        a, e = gstart[si], gstart[si + 1]
        idx = np.arange(a, e)
        if train and len(idx) > 5:
            tgt = idx[gs["g_kind"][idx] == 0]; oth = idx[gs["g_kind"][idx] == 1]
            idx = np.concatenate([tgt, rng.choice(oth, min(len(oth), 4), replace=False)])
        for k in idx:
            cs = gs["g_cset"][k]
            if train and (held[cs] or (gs["g_kind"][k] == 1 and args.kb <= 0)): continue
            r = csets[cs]
            pb.extend([b] * len(r)); pt.extend([gs["g_tok"][k]] * len(r)); pr.extend(r.tolist()); pg.extend([g] * len(r))
            gold.extend((np.arange(len(r)) == gs["g_gold"][k]).tolist()); kinds.append((gs["g_kind"][k], cs)); wts.append(1.0 if gs["g_kind"][k] == 0 else args.kb); g += 1
            pri.append(prior_of(cs, gs["g_kind"][k]))
            a = gs["a"][k]; hide = held[cs] or (train and rng.random() < args.ext_drop)      # the word scorer saw a held-out word: hide it
            ext.extend(F.ext_feats(None if hide else H["g_word"][a + j], None if (hide and not held[cs]) else H["g_shape"][a + j]) for j in range(len(r)))
    return pb, pt, pr, pg, gold, kinds, wts, pri, ext

def hr_step(sents, train=True):
    seqs = [H["tok"][hoff[s]: hoff[s + 1]] for s in sents]
    ids = pad_batch(seqs)
    clz = None
    if train and CLZ is not None:                    # choose one glossed token per sentence, mask half of them
        cb, ct, cg = [], [], []
        for b, s in enumerate(seqs):
            c = np.flatnonzero(CLZ[0][s] >= 0)
            if len(c):
                t = int(rng.choice(c)); cb.append(b); ct.append(t); cg.append(CLZ[0][s[t]])
                if rng.random() < 0.5: ids[b, t] = 1
        clz = (cb, ct, cg)
    h, mask = encode_batch(ids, train)
    out = {}
    pb, pt, pr, pg, gold, kinds, wts, pri, ext = hr_groups(sents, train)
    if pb:
        RC = net.read_ctx(h, mask); ctx = RC[torch.tensor(pb), torch.tensor(pt)]; pr_t = torch.tensor(pr)
        wide = net.wide_ctx(TW[torch.from_numpy(ids)], mask)[torch.tensor(pb), torch.tensor(pt)]
        feat = R_FEAT[pr_t]; gloss = R_GLOSS[pr_t]; gid_np = np.array(pg)
        if train:                                    # description dropout, per group: learn to work with partial information
            dg = torch.from_numpy((rng.random(len(kinds)) < 0.25)[gid_np]); dp = torch.from_numpy((rng.random(len(kinds)) < 0.15)[gid_np])
            gloss = torch.where(dg[:, None], torch.zeros_like(gloss), gloss)
            nop = torch.zeros_like(feat); nop[:, len(F.UPOS)] = 1.0
            feat = torch.where(dp[:, None], nop, feat)
        sn, sc = net.reading_scores(ctx, R_PH[pr_t], feat, gloss, rids_of(pr_t, train, len(kinds), gid_np), wide, torch.from_numpy(np.stack(ext)))
        pri_t = torch.from_numpy(np.concatenate(pri).astype(np.float32)); sn = sn + pri_t; sc = sc + pri_t
        gid = torch.tensor(pg); gm = torch.tensor(gold)
        out["read"] = group_ce(sc, gid, gm, len(kinds), torch.tensor(wts))
        out["readn"] = group_ce(sn, gid, gm, len(kinds), torch.tensor(wts))
        if not train:
            lin = torch.from_numpy(np.stack(ext)) @ net.ext.detach() + pri_t
            for nm, s_ in (("read_ok", sc), ("net_ok", sn), ("lin_ok", lin)):
                best = torch.full((len(kinds),), -1e9).scatter_reduce(0, gid, s_, "amax")
                out[nm] = (s_[gm] >= best - 1e-6).numpy()
            out["kinds"] = kinds
    if clz and clz[0]:
        cb, ct, cg = clz; n = len(cb); K = 5
        neg = rng.integers(0, len(CLZ[1]), (n, K - 1))
        cand = np.concatenate([np.array(cg)[:, None], neg], 1).reshape(-1)
        ctx = net.read_ctx(h, mask)[torch.tensor(cb), torch.tensor(ct)].repeat_interleave(K, 0)
        gl = CLZ[1][torch.from_numpy(cand)]
        feat = torch.zeros(n * K, F.N_RFEAT); feat[:, len(F.UPOS)] = 1.0; feat[:, -1] = 1.0
        sc = net.reading_scores(ctx, torch.zeros(n * K, F.MAX_PHONES, dtype=torch.long), feat, gl, torch.zeros(n * K, dtype=torch.long))[0].reshape(n, K)
        out["cloze"] = Fn.cross_entropy(sc, torch.zeros(n, dtype=torch.long)); out["cloze_acc"] = float((sc.argmax(1) == 0).float().mean())
    # ezafe on trusted sources
    ezl = np.full(ids.shape, -1, np.int64)
    for b, s in enumerate(sents):
        if ez_ok_src[s]: ezl[b, : len(seqs[b])] = H["ez"][hoff[s]: hoff[s + 1]]
    ez, pos, name = net.token_heads(h)
    m = torch.from_numpy(ezl >= 0)
    if m.any():
        out["ez"] = Fn.binary_cross_entropy_with_logits(ez[m], torch.from_numpy(ezl)[m].float())
        if not train: out["ez_pred"] = (ez[m] > 0).numpy(); out["ez_gold"] = ezl[ezl >= 0]
    if SILVER is not None and train:                 # teacher labels on our own text
        ids.shape[1]
        sp = np.full(ids.shape, -1, np.int64); sh = np.full(ids.shape, -1, np.int64); sr = np.zeros(ids.shape, np.int64); se = np.full(ids.shape, -1.0, np.float32)
        for b, s in enumerate(sents):
            a, e = hoff[s], hoff[s + 1]
            sp[b, : e - a] = SILVER["pos"][a:e]; sh[b, : e - a] = SILVER["head"][a:e]; sr[b, : e - a] = SILVER["rel"][a:e]; se[b, : e - a] = SILVER["ezp"][a:e]
        mm = torch.from_numpy(sp >= 0)
        if mm.any(): out["pos"] = Fn.cross_entropy(pos[mm], torch.from_numpy(sp)[mm])
        if mm.any(): out["name"] = Fn.binary_cross_entropy_with_logits(name[mm], (torch.from_numpy(sp)[mm] == F.UPOS_ID["PROPN"]).float())
        arc = net.arcs(h, mask); hm = torch.from_numpy(sh >= 0); ht = torch.from_numpy(np.maximum(sh, 0))
        if hm.any():
            out["arc"] = Fn.cross_entropy(arc[hm], ht[hm])
            out["rel"] = Fn.cross_entropy(net.rels(h, ht)[hm], torch.from_numpy(sr)[hm])
        em = torch.from_numpy(se >= 0)
        if args.ud_ez and em.any():
            out["ezs"] = Fn.binary_cross_entropy_with_logits(ez[em], torch.from_numpy(se)[em])
    return out

def ud_step(sents, train=True):
    uoff = U["off"]
    seqs = [U["tok"][uoff[s]: uoff[s + 1]] for s in sents]
    ids = pad_batch(seqs); B, T = ids.shape
    pos_l = np.full((B, T), -1, np.int64); head_l = np.zeros((B, T), np.int64); rel_l = np.zeros((B, T), np.int64); ez_l = np.full((B, T), -1, np.int64)
    for b, s in enumerate(sents):
        a, e = uoff[s], uoff[s + 1]; n = e - a
        pos_l[b, :n] = U["pos"][a:e]; head_l[b, :n] = U["head"][a:e]; rel_l[b, :n] = U["rel"][a:e]; ez_l[b, :n] = U["ez"][a:e]
    h, mask = encode_batch(ids, train)
    ez, pos, name = net.token_heads(h)
    pl = torch.from_numpy(pos_l); m = mask
    out = {"pos": Fn.cross_entropy(pos[m], pl[m]), "name": Fn.binary_cross_entropy_with_logits(name[m], (pl[m] == F.UPOS_ID["PROPN"]).float())}
    arc = net.arcs(h, mask); hl = torch.from_numpy(head_l)
    out["arc"] = Fn.cross_entropy(arc[m], hl[m])
    rel = net.rels(h, hl if train else arc.argmax(-1)); rl = torch.from_numpy(rel_l)
    out["rel"] = Fn.cross_entropy(rel[m], rl[m])
    em = torch.from_numpy(ez_l >= 0)
    if em.any(): out["ezu"] = Fn.binary_cross_entropy_with_logits(ez[em], torch.from_numpy(ez_l)[em].float())
    if not train:
        np_ = m & (pl != F.UPOS_ID["PUNCT"])
        ah = arc.argmax(-1)
        out.update(pos_ok=(pos.argmax(-1) == pl)[m].numpy(), uas=(ah == hl)[np_].numpy(), las=((ah == hl) & (rel.argmax(-1) == rl))[np_].numpy(),
                   ezu_pred=(ez[em] > 0).numpy(), ezu_gold=ez_l[ez_l >= 0])
    return out

def prf(pred, gold):
    tp = float((pred & (gold == 1)).sum()); P_ = tp / max(1, pred.sum()); R_ = tp / max(1, (gold == 1).sum())
    return f"{100 * P_:.1f}/{100 * R_:.1f}/{200 * P_ * R_ / max(1e-9, P_ + R_):.1f}"

@torch.no_grad()
def evaluate(nmax=4000):
    net.eval(); res = {}
    sel = hdev[hlen[hdev] <= 64][:nmax]
    ok = {"read_ok": [], "net_ok": [], "lin_ok": []}; kinds = []; ep = []; eg = []; 
    for i in range(0, len(sel), 64):
        o = hr_step(sel[i: i + 64], train=False)
        if "read_ok" in o:
            for nm, v_ in ok.items(): v_.append(o[nm])
            kinds.extend(o["kinds"])
        if "ez_pred" in o: ep.append(o["ez_pred"]); eg.append(o["ez_gold"])
    ok = {nm: np.concatenate(v) for nm, v in ok.items()}; k = np.array([x[0] for x in kinds]); cs = np.array([x[1] for x in kinds])
    f3 = lambda m: f"comb {100 * ok['read_ok'][m].mean():.2f} net {100 * ok['net_ok'][m].mean():.2f} lin {100 * ok['lin_ok'][m].mean():.2f} (n={m.sum()})"
    res["read_tgt"] = f3((k == 0) & ~held[cs])
    if held.any(): res["read_tgt_HELDOUT"] = f3((k == 0) & held[cs])
    res["read_nat"] = f3((k == 1) & ~held[cs]); res["w_lin"] = [round(float(x), 3) for x in net.ext]
    if ep: res["ez_hr P/R/F"] = prf(np.concatenate(ep), np.concatenate(eg))
    if U is not None:
        ud = np.flatnonzero(U["split"] == 1); acc = {k: [] for k in ("pos_ok", "uas", "las", "ezu_pred", "ezu_gold")}
        for i in range(0, len(ud), 32):
            o = ud_step(ud[i: i + 32], train=False)
            for k_, v_ in acc.items(): v_.append(o[k_])
        res["ud_pos"] = "%.2f" % (100 * np.concatenate(acc["pos_ok"]).mean()); res["uas"] = "%.2f" % (100 * np.concatenate(acc["uas"]).mean()); res["las"] = "%.2f" % (100 * np.concatenate(acc["las"]).mean())
        res["ez_ud P/R/F"] = prf(np.concatenate(acc["ezu_pred"]), np.concatenate(acc["ezu_gold"]))
    net.train(); return res

class Opt:                                           # AdamW for the dense weights, SparseAdam for the word table (cheap steps on CPU)
    def __init__(self):
        dense = [p for n, p in net.named_parameters() if n not in ("wemb.weight", "wide_w.weight")]
        self.o = [torch.optim.AdamW(dense, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98)), torch.optim.SparseAdam([net.wemb.weight, net.wide_w.weight], lr=args.lr)]
        f = lambda s: min(1.0, (s + 1) / 400) * max(0.02, 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
        self.s = [torch.optim.lr_scheduler.LambdaLR(o, f) for o in self.o]
    def zero_grad(self): [o.zero_grad() for o in self.o]
    def step(self): [o.step() for o in self.o]; [s.step() for s in self.s]
    def state_dict(self): return [o.state_dict() for o in self.o] + [s.state_dict() for s in self.s]
    def load_state_dict(self, sd): [x.load_state_dict(d) for x, d in zip(self.o + self.s, sd)]
    def lr(self): return self.s[0].get_last_lr()[0]
opt = Opt()
step = 0
ck = args.out + "/last.pt"
if os.path.exists(ck):
    c = torch.load(ck, map_location="cpu", weights_only=False); net.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); step = c["step"]; P("resumed at", step)
ud_train = np.flatnonzero(U["split"] == 0) if (U is not None and args.ud) else None
if args.subset and ud_train is not None: ud_train = np.intersect1d(ud_train, np.load(args.subset)["ud"])
W = {"read": 1.0, "readn": args.net_loss, "ez": 1.0, "ezu": 1.0 if args.ud_ez else 0.0, "ezs": 1.0, "pos": 0.5, "name": 0.2, "arc": 0.5, "rel": 0.3, "cloze": args.cloze}
# length-bucketed HomoRich batches
def hr_batches():
    while True:
        perm = rng.permutation(htrain)
        for i in range(0, len(perm) - args.bs * 50, args.bs * 50):
            chunk = perm[i: i + args.bs * 50]; chunk = chunk[np.argsort(hlen[chunk], kind="stable")]
            bl = [chunk[j: j + args.bs] for j in range(0, len(chunk), args.bs)]
            for j in rng.permutation(len(bl)): yield bl[j]
hb = hr_batches(); t0 = time.time(); run: dict = {}; LOGN = int(os.environ.get("LOGN", "100"))
net.train()
while step < args.steps:
    opt.zero_grad()
    o = hr_step(next(hb)); loss = torch.stack([W[k] * v for k, v in o.items() if k in W]).sum()
    if EXTRA is not None:
        ex = [EXTRA[i] for i in rng.integers(0, len(EXTRA), 16)]
        ids = pad_batch([e[0] for e in ex]); h, mk = encode_batch(ids, True)
        pb, pt, pr, pg, gold = [], [], [], [], []
        for b, e in enumerate(ex):
            pb.extend([b] * len(e[2])); pt.extend([e[1]] * len(e[2])); pr.extend(e[2]); pg.extend([b] * len(e[2])); gold.extend([j == e[3] for j in range(len(e[2]))])
        pr_t = torch.tensor(pr)
        sn, sc = net.reading_scores(net.read_ctx(h, mk)[torch.tensor(pb), torch.tensor(pt)], R_PH[pr_t], R_FEAT[pr_t], R_GLOSS[pr_t], rids_of(pr_t, True, len(ex), np.array(pg)),
                                    net.wide_ctx(TW[torch.from_numpy(ids)], mk)[torch.tensor(pb), torch.tensor(pt)], torch.from_numpy(np.concatenate([e[5] for e in ex])))
        pri_t = torch.from_numpy(np.concatenate([e[4] for e in ex]).astype(np.float32))
        o["extra"] = group_ce(sc + pri_t, torch.tensor(pg), torch.tensor(gold), len(ex)) + args.net_loss * group_ce(sn + pri_t, torch.tensor(pg), torch.tensor(gold), len(ex)); loss = loss + 0.5 * o["extra"]
    if ud_train is not None:
        u = ud_step(rng.choice(ud_train, args.ud_bs, replace=False)); loss = loss + sum(W[k] * v for k, v in u.items() if k in W); o.update(u)
    loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
    for k, v in o.items(): run[k] = 0.98 * run.get(k, float(v)) + 0.02 * float(v)
    if step % LOGN == 0:
        P("step", step, "%.2f it/s" % (LOGN / (time.time() - t0)), f"lr {opt.lr():.5f}", " ".join(f"{k} {v:.3f}" for k, v in run.items())); t0 = time.time()
    if step % args.eval_every == 0 or step == args.steps:
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg, "known": np.flatnonzero(KNOWN).tolist(), "heldout": sorted(hw) if args.holdout else []}, ck)
        P("EVAL", step, json.dumps(evaluate())); t0 = time.time()
torch.save({"model": net.state_dict(), "cfg": cfg, "step": step, "known": np.flatnonzero(KNOWN).tolist(), "heldout": sorted(hw) if args.holdout else []}, args.out + "/final.pt")
P("done")
