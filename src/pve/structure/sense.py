"""The sense model at run time: a pretrained encoder (pve.structure.encoder) and two light heads.

    sm = StructuralModel("/path/to/weights")     # meta.json says "kind": "sense"; this class is returned
    sm.annotate(sentence, view)

Files of the weights directory: encoder.onnx (int8), sentencepiece.bpe.model, optionally pieces.npy;
structure.onnx (reading head), ezafe.onnx (ezafe head), the encoder file that meta.json names under "ezafe_encoder"
when the ezafe head has an encoder of its own (fine-tuned for it, same word pieces), glosses.npz (the vectors of the candidate descriptions
met when the model was packed; any other description is embedded when it is first met), meta.json; optionally tree/ (a from-scratch StructuralModel that
fills Word.pos, Word.head and Word.deprel; without it they stay empty and the ezafe "tree" evidence is off).

It writes the same slots as the from-scratch model and nothing else:
    Reading.scores["structure"]    the learned correction only (no prior, no linear scorer inside), a
                                   log-probability over the sounds of the word, scaled by the gate of meta.json;
                                   all equal where the model has nothing to add
    Word.ezafe_logit["structure"]  calibrated log-odds of an ezafe
The description vectors are compared with the sentence only when every sound of the word has a gloss
(features.sense_flags, the test of pve.lexicon.all_glossed); for any other word that part is zero and only the
grammar of the readings and learned identities speak.
A change of the lexicon needs no new training: descriptions and identities are looked up by their text, a new
reading is described by its gloss, and tools/structure/pt_glosses.py refreshes the stored vectors.
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import features as F
from .encoder import Encoder
from .model import Annotation, Candidate, StructuralModel, _logsumexp


class SenseModel:
    def __init__(self, path: str, threads: int = 1, totals: bool = False):
        import onnxruntime as ort  # type: ignore[import-untyped]

        with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        self.meta = meta
        self.totals = totals
        self.known: dict[str, int] = meta.get("known_readings", {})
        self.gate: dict[str, float] = meta.get("gate", {})
        self.ez_T = float(meta.get("ezafe_temperature", 1.0))
        self.ez_b = float(meta.get("ezafe_bias", 0.0))
        self.corr_T = float(meta.get("correction_temperature", 1.0))
        ta = meta.get("trained_against", {})          # the engine's weights the correction was trained on top of
        self.base_w = np.array([ta.get("lex", 1.0), ta.get("word", 1.0), ta.get("shape", 1.0)])
        self.enc = Encoder(path, threads)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.head = ort.InferenceSession(os.path.join(path, "structure.onnx"), so, providers=["CPUExecutionProvider"])
        ez = os.path.join(path, "ezafe.onnx")
        self.ezafe = ort.InferenceSession(ez, so, providers=["CPUExecutionProvider"]) if os.path.exists(ez) else None
        own = meta.get("ezafe_encoder")
        self.ez_enc = Encoder(path, threads, own) if own else None
        z = np.load(os.path.join(path, "glosses.npz"))
        self.g_vec = z["vec"]
        self.g_row = {k: i for i, k in enumerate(meta["gloss_keys"])}
        self.g_new: dict[str, np.ndarray] = {}        # descriptions met after packing
        tree = os.path.join(path, "tree")
        self.tree = StructuralModel(tree, threads) if os.path.exists(os.path.join(tree, "structure.onnx")) else None

    candidates = staticmethod(StructuralModel.candidates)

    # ------------------------------------------------------------------ low level
    def gloss_side(self, token: str, cs) -> tuple[np.ndarray, np.ndarray, bool]:
        """description vectors [n, dim], flags [n, 2] (word complete, sound glossed), and whether the word is complete"""
        has = np.array([bool(c.sense) for c in cs])
        complete = bool(has.all())
        rv = np.zeros((len(cs), self.enc.dim), np.float32)
        if complete:
            for i, c in enumerate(cs):
                rv[i] = self.description_vector(F.description(getattr(c, "form", "") or token, c.pos, c.gloss))
        flags = np.stack([np.full(len(cs), float(complete)), has.astype(np.float64)], 1).astype(np.float32)
        return rv, flags, complete

    def description_vector(self, text: str) -> np.ndarray:
        r = self.g_row.get(text)
        if r is not None:
            return self.g_vec[r].astype(np.float32)
        v = self.g_new.get(text)
        if v is None:
            v = self.enc.text(text).astype(np.float16).astype(np.float32)
            if len(self.g_new) < 50000:
                self.g_new[text] = v
        return v

    def identity(self, token: str, c) -> int:
        return self.known.get((getattr(c, "form", "") or token) + "|" + c.phones, 0)

    def bucket(self, token: str, cs) -> str:
        """The kind of decision, the key of the gate: W the linear word scorer knows the word, C every live sound
        has a gloss, P how far the prior already decides (0: under 1.5 nats, 1: under 4, 2: more)."""
        w = any(c.word is not None for c in cs)
        lex = sorted((c.lex for c in cs), reverse=True)
        p = 0 if lex[0] - lex[1] < 1.5 else 1 if lex[0] - lex[1] < 4.0 else 2
        return f"W{int(w)}C{int(self.gloss_side(token, cs)[2])}P{p}"

    @staticmethod
    def gate_key(bucket: str) -> str:
        return bucket

    def run(self, tokens: list[str], cands: list[Candidate], states=None):
        """-> (network alone [R], correction [R], word vectors [T, dim], sentence vector [dim])"""
        wv, sv = states if states is not None else self.enc.states(tokens)
        if not cands:
            return np.zeros(0, np.float32), np.zeros(0, np.float32), wv, sv
        rv, fl = [], []
        k = 0
        while k < len(cands):
            m = k
            while m < len(cands) and cands[m].tok == cands[k].tok:
                m += 1
            v, f, _ = self.gloss_side(tokens[cands[k].tok], cands[k:m])
            rv.append(v)
            fl.append(f)
            k = m
        feed = {
            "ctx": np.stack([np.concatenate([wv[c.tok], sv]) for c in cands]).astype(np.float32),
            "rv": np.concatenate(rv),
            "rf": np.stack([F.reading_feats(list(c.pos), c.register, bool(c.gloss), c.feats) for c in cands]),
            "flags": np.concatenate(fl),
            "rid": np.array([self.identity(tokens[c.tok], c) if getattr(c, "seen", True) else 0 for c in cands], np.int64),
        }
        net, corr = self.head.run(None, feed)
        return net, corr, wv, sv

    def ezafe_logits(self, wv: np.ndarray, sv: np.ndarray) -> np.ndarray:
        if self.ezafe is None or not len(wv):
            return np.zeros(len(wv), np.float32)
        nxt = np.concatenate([wv[1:], np.zeros((1, wv.shape[1]), np.float32)])
        x = np.concatenate([wv, nxt, np.repeat(sv[None], len(wv), 0)], 1).astype(np.float32)
        return self.ezafe.run(None, {"x": x})[0]

    # ------------------------------------------------------------------ IR
    def annotate(self, sentence, view=None) -> Annotation:
        words = sentence.words
        n = len(words)
        if n == 0:
            return Annotation([], np.zeros(0), [], np.zeros((0, len(F.UPOS))), np.zeros(0), np.zeros(0, np.int64), [], np.zeros((0, 0)), {})
        ann = self.tree.annotate(sentence, view) if self.tree is not None else None
        tokens = F.stream(sentence)
        cands, owners = self.candidates(sentence, view)
        net, corr, wv, sv = self.run(tokens, cands)
        ezl = (self.ezafe_logits(*(self.ez_enc.states(tokens) if self.ez_enc else (wv, sv))) + self.ez_b) / self.ez_T
        k = 0
        rl: dict[int, np.ndarray] = {}
        for at, sounds in owners:
            m = len(sounds)
            cs = cands[k : k + m]
            lex = np.array([c.lex for c in cs])
            raw = corr[k : k + m].astype(np.float64)
            raw = raw - _logsumexp(raw)
            b = self.bucket(tokens[at], cs)
            g = raw * float(self.gate.get(b, 0.0 if self.gate else 1.0)) / self.corr_T
            g = g - _logsumexp(g)
            ln = net[k : k + m].astype(np.float64) + lex
            ln = ln - _logsumexp(ln)
            base = self.base_w[0] * lex + np.stack([F.ext_feats(c.word, c.shape) for c in cs])[:, [0, 2]] @ self.base_w[1:]
            lp = base + raw
            lp = lp - _logsumexp(lp)
            k += m
            rl[at] = lp
            for ids, v, vt, vn, vr in zip(sounds, g, lp, ln, raw):
                for j in ids:
                    sc = words[at].readings[j].scores
                    sc["structure"] = float(v)
                    if self.totals:
                        sc["structure_total"], sc["structure_net"], sc["structure_raw"] = float(vt), float(vn), float(vr)
        for i, w in enumerate(words):
            if getattr(w.kind, "value", w.kind) != "punct" and self.ezafe is not None:
                w.ezafe_logit["structure"] = float(ezl[i])
        if ann is not None:
            ann.ezafe_logit, ann.reading_logp, ann.states = ezl[: len(ann.ezafe_logit)], rl, wv
            return ann
        return Annotation(tokens, ezl, [""] * len(tokens), np.zeros((len(tokens), len(F.UPOS))), np.zeros(len(tokens)),
                          np.full(len(tokens), -1, np.int64), [""] * len(tokens), wv, rl)
