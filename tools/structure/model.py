"""Torch definition of the structural model (training and export only; the engine runs the ONNX file).

One encoder over the tokens of a sentence (characters inside a token + identity of frequent tokens),
then heads: ezafe, part of speech, proper name, dependency head and label, and the reading scorer,
which scores (token in context, candidate reading) pairs from the reading's phones, POS, flags and gloss.
"""
from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn.functional as Fn
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from pve.structure import features as F

DEFAULT = {"d": 256, "layers": 4, "heads": 4, "ff": 768, "dc": 48, "cw": 96, "dw": 160, "vocab": 40003, "n_rel": 41, "arc": 192, "rel": 96,
               "dq": 128, "dg": 64, "drop": 0.1, "max_rel_pos": 16, "n_rid": 4096, "dwide": 64}


class CharCNN(nn.Module):
    def __init__(self, n, dc, cw, ks=(2, 3, 4)):
        super().__init__()
        self.emb = nn.Embedding(n, dc, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(dc, cw, k, padding=k - 1) for k in ks)
        self.out = cw * len(ks)

    def forward(self, ids):                       # [N, L] -> [N, out]
        x = self.emb(ids).transpose(1, 2)
        return torch.cat([torch.relu(c(x)).amax(dim=2) for c in self.convs], dim=1)


class Layer(nn.Module):
    def __init__(self, d, heads, ff, drop, max_rel):
        super().__init__()
        self.h = heads; self.dk = d // heads; self.max_rel = max_rel
        self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)
        self.rel = nn.Parameter(torch.zeros(heads, 2 * max_rel + 1))
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.f1 = nn.Linear(d, ff); self.f2 = nn.Linear(ff, d); self.drop = nn.Dropout(drop)

    def forward(self, x, relidx, addmask):       # x [B,T,d]; relidx [T,T] long; addmask [B,1,1,T] or None
        B, T, d = x.shape
        y = self.ln1(x)
        q, k, v = self.qkv(y).reshape(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        a = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.dk) + self.rel[:, relidx].unsqueeze(0)
        if addmask is not None:
            a = a + addmask
        a = self.drop(torch.softmax(a, dim=-1))
        y = torch.matmul(a, v).transpose(1, 2).reshape(B, T, d)
        x = x + self.drop(self.o(y))
        return x + self.drop(self.f2(Fn.gelu(self.f1(self.ln2(x)))))


class Net(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        c = dict(DEFAULT); c.update(cfg or {}); self.cfg = c
        d = c["d"]
        self.chars = CharCNN(F.N_CHARS, c["dc"], c["cw"])
        self.wemb = nn.Embedding(c["vocab"], c["dw"], padding_idx=0, sparse=True)
        self.inp = nn.Linear(self.chars.out + c["dw"], d)
        self.layers = nn.ModuleList(Layer(d, c["heads"], c["ff"], c["drop"], c["max_rel_pos"]) for _ in range(c["layers"]))
        self.ln = nn.LayerNorm(d); self.drop = nn.Dropout(c["drop"])
        self.ez = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.pos = nn.Linear(d, len(F.UPOS)); self.name = nn.Linear(d, 1)
        self.arc_dep = nn.Linear(d, c["arc"]); self.arc_head = nn.Linear(d, c["arc"]); self.root = nn.Parameter(torch.zeros(d))
        self.arc_w = nn.Linear(c["arc"], c["arc"], bias=False); self.arc_b = nn.Linear(c["arc"], 1)
        self.rel_dep = nn.Linear(d, c["rel"]); self.rel_head = nn.Linear(d, c["rel"])
        self.rel_out = nn.Sequential(nn.Linear(2 * c["rel"], c["rel"]), nn.GELU(), nn.Linear(c["rel"], c["n_rel"]))
        # reading encoder
        dq = c["dq"]
        self.ph = CharCNN(F.N_PHONES, 32, dq // 2, ks=(2, 3))
        self.rfeat = nn.Linear(F.N_RFEAT, c["dg"])
        self.gemb = nn.Embedding(F.GLOSS_BUCKETS, c["dg"], padding_idx=0)
        self.rq = nn.Sequential(nn.Linear(self.ph.out + 2 * c["dg"], d), nn.GELU(), nn.Linear(d, d))
        self.rid = nn.Embedding(c["n_rid"], d, padding_idx=0)     # identity of a reading seen in training; 0 = not seen (description only)
        self.rc = nn.Sequential(nn.Linear(5 * d, d), nn.GELU(), nn.Linear(d, d))
        self.rs = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 2))      # specific part: (alone, correction)
        # generic part: does the grammar of the reading (class, person, tense, clitic ...) fit this place in the sentence?
        # It is all the model has for a reading it never met, and it is trained in exactly that situation.
        self.rg = nn.Sequential(nn.Linear(F.N_RFEAT, d), nn.GELU(), nn.Linear(d, d))
        self.rsg = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 2))
        nn.init.zeros_(self.rs[2].weight); nn.init.zeros_(self.rs[2].bias); nn.init.zeros_(self.rsg[2].weight[1:]); nn.init.zeros_(self.rsg[2].bias)
        self.wide_gain = nn.Parameter(torch.zeros(1))
        # wide part: a bilinear (reading identity x context words) term. It learns from few examples, as a linear
        # per-word scorer does, and is zero for a reading the model never met.
        self.wide_w = nn.Embedding(c["vocab"], c["dwide"], padding_idx=0, sparse=True)
        self.wide_r = nn.Embedding(c["n_rid"], 5 * c["dwide"], padding_idx=0)
        nn.init.zeros_(self.wide_r.weight)
        # what the linear scorers say (features.ext_feats): added to the score with learned weights, so the network
        # learns the correction and not the whole decision
        self.ext = nn.Parameter(torch.tensor([0.7, 0.0, 0.3, 0.0]))

    # ---- encoder
    def encode(self, chars, wids, index=None, mask=None):
        """chars [N,L], wids [N] describe N token types; index [B,T] picks them (None: one sentence, N=T)."""
        e = self.inp(torch.cat([self.chars(chars), self.wemb(wids)], dim=1))
        x = e.unsqueeze(0) if index is None else e[index]
        x = self.drop(x)
        T = x.shape[1]
        r = torch.arange(T, device=x.device)
        m = self.cfg["max_rel_pos"]
        relidx = (r.unsqueeze(0) - r.unsqueeze(1)).clamp(-m, m) + m
        addmask = None if mask is None else ((~mask).float() * -1e9)[:, None, None, :]
        for l in self.layers:
            x = l(x, relidx, addmask)
        return self.ln(x)

    # ---- heads
    def token_heads(self, h):
        nxt = torch.cat([h[:, 1:], torch.zeros_like(h[:, :1])], dim=1)
        ez = self.ez(torch.cat([h, nxt], dim=-1)).squeeze(-1)
        return ez, self.pos(h), self.name(h).squeeze(-1)

    def arcs(self, h, mask=None):                 # [B,T,T+1]; column 0 is the root
        B = h.shape[0]
        hh = torch.cat([self.root.expand(B, 1, -1), h], dim=1)
        dep = Fn.gelu(self.arc_dep(h)); head = Fn.gelu(self.arc_head(hh))
        s = torch.matmul(self.arc_w(dep), head.transpose(1, 2)) + self.arc_b(head).transpose(1, 2)
        if mask is not None:
            m = torch.cat([torch.ones_like(mask[:, :1]), mask], dim=1)
            s = s + ((~m).float() * -1e9)[:, None, :]
        return s

    def rels(self, h, heads):                     # heads [B,T] in 0..T (0 = root)
        B = h.shape[0]
        hh = torch.cat([self.root.expand(B, 1, -1), h], dim=1)
        hd = torch.gather(hh, 1, heads.unsqueeze(-1).expand(-1, -1, hh.shape[-1]))
        return self.rel_out(torch.cat([Fn.gelu(self.rel_dep(h)), Fn.gelu(self.rel_head(hd))], dim=-1))

    def reading_vec(self, ph, feat, gloss, rid):  # [R,Lp], [R,NF], [R,G], [R]
        g = self.gemb(gloss)
        n = (gloss > 0).sum(1, keepdim=True).clamp(min=1).to(g.dtype)
        return self.rq(torch.cat([self.ph(ph), self.rfeat(feat), g.sum(1) / n], dim=1)) + self.rid(rid)

    def read_ctx(self, h, mask=None):             # [B,T,d] -> [B,T,d]: what the reading scorer knows about each token
        """The token, its two neighbours, and the sentence as a bag (mean and max): the bag gives the topical cue
        directly (sea, sport, law ...), the encoder state gives the structure."""
        z = torch.zeros_like(h[:, :1])
        prev = torch.cat([z, h[:, :-1]], dim=1); nxt = torch.cat([h[:, 1:], z], dim=1)
        if mask is None:
            mean = h.mean(1, keepdim=True); mx = h.amax(1, keepdim=True)
        else:
            m = mask.unsqueeze(-1).to(h.dtype)
            mean = (h * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1); mx = (h - (1 - m) * 1e4).amax(1, keepdim=True)
        return self.rc(torch.cat([h, prev, nxt, mean.expand_as(h), mx.expand_as(h)], dim=-1))

    def wide_ctx(self, wseq, mask=None):          # word ids [B,T] -> [B,T,5*dwide]: bag of the sentence, neighbours -2..+2
        e = self.wide_w(wseq)
        if mask is None:
            mean = e.mean(1, keepdim=True)
        else:
            m = mask.unsqueeze(-1).to(e.dtype); mean = (e * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
        z = torch.zeros_like(e[:, :1]); z2 = torch.zeros_like(e[:, :2])
        return torch.cat([mean.expand_as(e), torch.cat([z, e[:, :-1]], 1), torch.cat([e[:, 1:], z], 1),
                          torch.cat([z2, e[:, :-2]], 1)[:, : e.shape[1]], torch.cat([e[:, 2:], z2], 1)[:, : e.shape[1]]], dim=-1)

    def reading_scores(self, c, ph, feat, gloss, rid, wide=None, ext=None):   # c [R,d]: read_ctx of the token each reading belongs to
        """-> (the network alone, the linear scorers + the network's correction); context evidence only, the prior is
        added outside. A reading without identity (rid 0) is scored by the generic part alone."""
        g = self.rg(feat)
        sg = self.rsg(torch.cat([c, g, c * g], dim=1))
        q = self.reading_vec(ph, feat, gloss, rid)
        ss = self.rs(torch.cat([c, q, c * q], dim=1))
        known = (rid > 0).to(sg.dtype)
        w = (self.wide_r(rid) * wide).sum(-1) if wide is not None else 0.0
        net = sg[:, 0] + known * (ss[:, 0] + w)
        res = sg[:, 1] + known * (ss[:, 1] + self.wide_gain * w)
        return net, (res if ext is None else res + ext @ self.ext)


class Export(nn.Module):
    """One sentence, no padding. Inputs: chars [T,L] int64, wids [T] int64, r_tok [R] int64 (token index of each
    candidate reading), r_ph [R,Lp] int64, r_feat [R,NF] float32, r_gloss [R,G] int64, r_id [R] int64 (0 = reading not seen in training), r_ext [R,4] float32 (features.ext_feats).
    Outputs: ezafe logits [T], pos logits [T,17], name logits [T], arc scores [T,T+1], rel logits [T,n_rel] for
    the best head, reading scores [R] (network + linear scorers, no prior), the encoder states [T,d], and the reading
    scores of the network alone [R]."""
    def __init__(self, net):
        super().__init__(); self.net = net

    def forward(self, chars, wids, r_tok, r_ph, r_feat, r_gloss, r_id, r_ext):
        n = self.net
        h = n.encode(chars, wids)
        ez, pos, name = n.token_heads(h)
        arc = n.arcs(h)
        rel = n.rels(h, arc.argmax(-1))
        net, rs = n.reading_scores(n.read_ctx(h)[0][r_tok], r_ph, r_feat, r_gloss, r_id, n.wide_ctx(wids.unsqueeze(0))[0][r_tok], r_ext)
        return ez[0], pos[0], name[0], arc[0], rel[0], rs, h[0], net
