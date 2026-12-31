"""The structural model at run time: ONNX through onnxruntime, numpy features, no torch.

    sm = StructuralModel("/path/to/weights")       # structure.onnx + meta.json
    sm.annotate(sentence)                          # an ir.Sentence whose words carry their candidate readings

Call it after the lexicon and, when they are used, after the linear scorers (pve.passes.linear): their scores
(`Reading.scores["word"]`, `["shape"]`) are an input, and the network adds what the whole sentence says. Without
them it still works, from the sentence alone. The candidates of a word are its sounds as pve.passes.view groups them.

`annotate` writes, and only adds evidence (it never prunes or decides):
    Reading.scores["structure"]   the learned CORRECTION for the sound of the reading: what the network adds to the
                                  prior and the linear scorers, as a log-probability over the sounds of the word
                                  (all equal when it has nothing to add). It contains neither `lex` nor `word` nor
                                  `shape`, so weight 0 gives the engine without the model and nothing is counted
                                  twice. Readings that sound the same get the same value. The correction is
                                  scaled by a gate fitted on the development split (meta["gate"]): it is 0 for
                                  the kinds of word where it did not help there.
    With StructuralModel(path, totals=True), for evaluation only (do not fuse them):
    Reading.scores["structure_total"]  prior + linear scorers + correction, calibrated log-probability
    Reading.scores["structure_net"]    prior + the network alone (no linear scorer inside)
    Reading.scores["structure_raw"]    the correction before the gate
    Word.ezafe_logit["structure"] calibrated log-odds that the word carries an ezafe
    Word.pos, Word.head, Word.deprel   UD tag, index of the head word in `sentence.words` (-1: root or unknown),
                                  UD relation
and returns an `Annotation` with the raw per-token outputs (name probability, POS distribution, encoder states).
"""
from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass

import numpy as np

from . import features as F


@dataclass(slots=True)
class Annotation:
    tokens: list[str]              # what the model read, one per word (+ the sentence terminal when it was added)
    ezafe_logit: np.ndarray        # [T] calibrated
    pos: list[str]
    pos_logits: np.ndarray         # [T, 17]
    name_p: np.ndarray             # [T] probability that the token is (part of) a proper name
    head: np.ndarray               # [T] token index of the head, -1 for the root
    deprel: list[str]
    states: np.ndarray             # [T, d]
    reading_logp: dict[int, np.ndarray]   # word index -> total log-probabilities of its sounds (prior + linear + correction), in the order of View


def _logsumexp(a: np.ndarray) -> float:
    m = float(a.max())
    return m + float(np.log(np.exp(a - m).sum()))


@dataclass(slots=True)
class Candidate:
    """One sound of one word, as the model is asked about it."""
    tok: int                       # index of the token
    phones: str
    pos: tuple | list = ()
    register: str = ""
    gloss: str = ""
    feats: dict | None = None
    lex: float = 0.0               # log share of the sound among the uses of the spelling (the prior)
    word: float | None = None      # log-probability by the linear `word` scorer, None when it has nothing to say
    shape: float | None = None     # the same for the `shape` scorer
    seen: bool = True              # False: treat the reading as one never met in training (evaluation switch)
    sense: bool = True             # the sound has a gloss of its own or through a variant (features.sense_flags)
    form: str = ""                 # the word form as the lexicon looked it up


class StructuralModel:
    def __new__(cls, path: str, threads: int = 1, totals: bool = False):
        with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
            kind = json.load(f).get("kind", "scratch")
        if kind == "sense" and cls is StructuralModel:      # the pretrained-encoder model lives in sense.py
            try:
                from .sense import SenseModel

                return SenseModel(path, threads, totals)
            except Exception as e:  # noqa: BLE001 - the errors of onnxruntime share no narrower class
                # the model is optional: without its package, or with a missing or damaged file, the engine runs as without it
                hint = ' (install it with: pip install "pve[structure]")' if isinstance(e, ImportError) else ""
                warnings.warn(f"structural model in {path} not loaded, the engine runs without it: {e}{hint}", RuntimeWarning, stacklevel=2)
                return None
        return super().__new__(cls)

    def __init__(self, path: str, threads: int = 1, totals: bool = False):
        import onnxruntime as ort  # type: ignore[import-untyped]

        with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        self.meta = meta
        self.rels: list[str] = meta["rels"]
        self.wid = {w: i for i, w in enumerate(meta["vocab"])}
        self.known: dict[str, int] = meta.get("known_readings", {})   # "word|sound" -> identity id
        self.T = float(meta.get("reading_temperature", 1.0))
        self.prior_w = float(meta.get("prior_weight", 1.0))
        self.net_T = float(meta.get("net_temperature", 1.0))
        self.net_prior_w = float(meta.get("net_prior_weight", 1.0))
        self.ez_T = float(meta.get("ezafe_temperature", 1.0))
        self.ez_b = float(meta.get("ezafe_bias", 0.0))
        self.totals = totals
        self.corr_T = float(meta.get("correction_temperature", 1.0))
        self.lin_w = np.array(meta.get("linear_weights", [0.0] * F.N_EXT), np.float64)
        self.gate: dict[str, float] = meta.get("gate", {})
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(os.path.join(path, "structure.onnx"), so, providers=["CPUExecutionProvider"])

    # ------------------------------------------------------------------ low level
    def run(self, tokens: list[str], cands: list[Candidate]):
        """tokens: model tokens (features.stream). Returns the raw outputs: ezafe [T], pos [T,17], name [T],
        arc [T,T+1], rel [T,n_rel], reading [R] (network + linear scorers, no prior), states [T,d], reading_net [R]."""
        chars = np.stack([F.char_ids(t) for t in tokens])
        wids = np.array([self.wid.get(t, 1) for t in tokens], np.int64)
        dummy = not cands
        if dummy:
            cands = [Candidate(0, "a")]
        feed = {
            "chars": chars, "wids": wids,
            "r_tok": np.array([c.tok for c in cands], np.int64),
            "r_ph": np.stack([F.phone_ids(c.phones) for c in cands]),
            "r_feat": np.stack([F.reading_feats(list(c.pos), c.register, bool(c.gloss), c.feats) for c in cands]),
            "r_gloss": np.stack([F.gloss_ids(c.gloss) for c in cands]),
            "r_id": np.array([self.known.get(tokens[c.tok] + "|" + c.phones, 0) if c.seen else 0 for c in cands], np.int64),
            "r_ext": np.stack([F.ext_feats(c.word, c.shape) for c in cands]),
        }
        out = self.sess.run(None, feed)
        if dummy:
            out[5], out[7] = out[5][:0], out[7][:0]
        return out

    def bucket(self, token: str, cs: list[Candidate]) -> str:
        """The kind of decision. The gate is looked up by K and P; W, S and G are kept for analysis.
        K every sound was met in training, W the word scorer knows the word,
        S every sound has a sense in the lexicon, G the sounds differ in grammar, P how far the prior already decides
        (0: under 1.5 nats between the two most usual sounds, 1: under 4, 2: more)."""
        k = all(self.known.get(token + "|" + c.phones, 0) > 0 for c in cs)
        w = any(c.word is not None for c in cs)
        s = all(any("a" <= ch.lower() <= "z" for ch in c.gloss) for c in cs)
        g = len({(tuple(sorted(c.pos)), tuple(sorted((c.feats or {}).items()))) for c in cs}) > 1
        lex = sorted((c.lex for c in cs), reverse=True)
        p = 0 if lex[0] - lex[1] < 1.5 else 1 if lex[0] - lex[1] < 4.0 else 2
        return f"K{int(k)}W{int(w)}S{int(s)}G{int(g)}P{p}"

    @staticmethod
    def gate_key(bucket: str) -> str:
        return bucket[:2] + bucket[-2:]

    def logprobs(self, score: np.ndarray, lex: np.ndarray, net: bool = False, prior: bool = True) -> np.ndarray:  # totals, for evaluation
        """Raw scores of the sounds of one word -> calibrated log-probabilities."""
        t, w = (self.net_T, self.net_prior_w) if net else (self.T, self.prior_w)
        z = np.asarray(score, np.float64) / t + (w * np.asarray(lex, np.float64) if prior else 0.0)
        return z - _logsumexp(z)

    @staticmethod
    def candidates(sentence, view=None) -> tuple[list[Candidate], list[tuple[int, list[list[int]]]]]:
        """The sounds of the ambiguous words of a sentence, and for each such word (index, reading indices per sound)."""
        from ..passes.view import View

        view = view or View(sentence)
        cands: list[Candidate] = []
        owners: list[tuple[int, list[list[int]]]] = []
        for t in view.tokens:
            if len(t.sounds) < 2:
                continue
            rs = t.word.readings
            flags = F.sense_flags(rs, [s.readings for s in t.sounds])
            for s, has in zip(t.sounds, flags):
                pos, reg, gloss, feats = F.describe([rs[j] for j in s.readings])
                word = rs[s.readings[0]].scores.get("word")
                shp = [rs[j].scores["shape"] for j in s.readings if "shape" in rs[j].scores]
                cands.append(Candidate(t.at, s.key, pos, reg, gloss, feats, s.lex, word, _logsumexp(np.array(shp)) if shp else None, True, has, t.form))
            owners.append((t.at, [list(s.readings) for s in t.sounds]))
        return cands, owners

    # ------------------------------------------------------------------ IR
    def annotate(self, sentence, view=None) -> Annotation:
        words = sentence.words
        n = len(words)
        if n == 0:
            return Annotation([], np.zeros(0), [], np.zeros((0, len(F.UPOS))), np.zeros(0), np.zeros(0, np.int64), [], np.zeros((0, 0)), {})
        tokens = F.stream(sentence)
        cands, owners = self.candidates(sentence, view)
        ez, pos, name, arc, rel, rs, h, rn = self.run(tokens, cands)
        ezl = (ez + self.ez_b) / self.ez_T
        heads = arc.argmax(-1) - 1
        heads = np.where(heads >= n, -1, heads)                # the added terminal is not a word of the sentence
        k = 0
        rl: dict[int, np.ndarray] = {}
        for at, sounds in owners:
            m = len(sounds)
            cs = cands[k : k + m]
            lex = np.array([c.lex for c in cs])
            corr = rs[k : k + m] - np.stack([F.ext_feats(c.word, c.shape) for c in cs]) @ self.lin_w
            raw = corr - _logsumexp(corr)
            b = self.bucket(tokens[at], cs)
            corr = corr * float(self.gate.get(self.gate_key(b), 0.0 if self.gate else 1.0)) / self.corr_T
            corr = corr - _logsumexp(corr)
            lp = self.logprobs(rs[k : k + m], lex)
            ln = self.logprobs(rn[k : k + m], lex, net=True)
            k += m
            rl[at] = lp
            for ids, v, vt, vn, vr in zip(sounds, corr, lp, ln, raw):
                for j in ids:
                    sc = words[at].readings[j].scores
                    sc["structure"] = float(v)
                    if self.totals:
                        sc["structure_total"], sc["structure_net"], sc["structure_raw"] = float(vt), float(vn), float(vr)
        for i, w in enumerate(words):
            kind = getattr(w.kind, "value", w.kind)
            w.pos = "PUNCT" if kind == "punct" else F.UPOS[int(pos[i].argmax())]
            w.head = int(heads[i])
            w.deprel = self.rels[int(rel[i].argmax())] if heads[i] >= 0 else "root"
            if kind != "punct":
                w.ezafe_logit["structure"] = float(ezl[i])
        return Annotation(tokens, ezl, [F.UPOS[int(p.argmax())] for p in pos], pos, 1.0 / (1.0 + np.exp(-name)), heads,
                          [self.rels[int(r.argmax())] for r in rel], h, rl)
