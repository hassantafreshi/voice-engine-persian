"""Which sense do the other words of the sentence ask for? Selectional evidence for true homographs.

Every content word has a vector learned from which words share a sentence with which («بندر», «ناخدا», «لنگر» lie
close together). Every sound of a homograph has a sense vector in the same space, made in one of two ways:

    trained   a classifier on the sentences of the training corpus in which the word was labelled
              (the forms of two verbs that share spellings, «می‌کشد» keSidan / koStan, learn together)
    gloss     for a word without labelled sentences: the words that the dictionaries explain with the same
              terms as this sense. The gloss "musk, perfume" reaches عطر and بو, "water skin" reaches آب

The context vector has three parts: the whole sentence, the two words before, the two words after. A gloss speaks to
the first part only.

A neighbour that was never seen beside the word thus still counts when it means something similar, and a homograph
that no corpus has labelled still gets evidence. Built by tools/passes/senses.py; nothing here is written by hand.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .tables import StaleTable, open_table
from .view import Sound, Token, View, person_of

REACH = 12                                       # words on each side that count
NEAR, NEAR_SHARE = 2, 0.7                        # the close neighbours and their share beside the sentence


def context(stems: list[str], at: int, own: set[str], index: dict[str, int], vectors: np.ndarray, weight: np.ndarray) -> np.ndarray | None:
    """[sentence, words before, words after], each part of unit length; None when no word around is known."""
    d = vectors.shape[1]
    found = [(j, k) for j in range(max(0, at - REACH), min(len(stems), at + REACH + 1)) if (k := index.get(stems[j])) is not None and stems[j] not in own]
    if not found:
        return None
    vs = vectors[[k for _, k in found]].astype(np.float32)
    ws = weight[[k for _, k in found]]
    away = np.array([j - at for j, _ in found])
    out = np.zeros(3 * d, np.float32)
    for part, share, pick in ((0, 1.0, away != 0), (1, NEAR_SHARE, (away < 0) & (away >= -NEAR)), (2, NEAR_SHARE, (away > 0) & (away <= NEAR))):
        if pick.any():
            x = (ws[pick] / (1.0 + 0.1 * np.abs(away[pick]))) @ vs[pick]
            out[part * d : (part + 1) * d] = x * (share / (float(np.sqrt(x @ x)) or 1.0))
    return out


def verb_of(t: Token, s: Sound) -> str:
    """The infinitive when the sound is a finite verb («می‌کشد» mikoSad: کشتن)."""
    return next((r.lemma for r in (t.word.readings[k] for k in s.readings) if person_of(r)), "")


def rivals(verbs: list[str], lex: list[float]) -> tuple[str, str] | None:
    """The two most frequent verbs among the sounds of a word, in alphabetical order."""
    best: dict[str, float] = {}
    for v, p in zip(verbs, lex):
        if v and p > -7:
            best[v] = max(best.get(v, -99.0), p)
    top = sorted(best, key=lambda v: (-best[v], v))[:2]
    return (min(top), max(top)) if len(top) == 2 else None


class Collocation:
    def __init__(self, path: Path | str):
        z = open_table(path, ("words", "vectors", "weight", "senses", "sense_vectors", "sense_scale", "sense_bias", "sense_kind", "gloss_scale"), "tools/passes/senses.py")
        self.index = {w: i for i, w in enumerate(str(z["words"]).split("\n"))}
        self.vectors = z["vectors"]                                              # int8 [words, d]
        self.weight = z["weight"].astype(np.float32)                             # informativeness of a word
        self.senses: dict[str, dict[str, int]] = {}
        for i, key in enumerate(str(z["senses"]).split("\n")):
            word, _, sound = key.partition("|")
            self.senses.setdefault(word, {})[sound] = i
        self.sense_vectors = z["sense_vectors"]                                  # int8 [senses, 3 d]
        self.scale = z["sense_scale"].astype(np.float32)
        self.bias = z["sense_bias"].astype(np.float32)
        self.kind = z["sense_kind"]                                              # 1 trained, 0 gloss
        self.gloss_scale = float(z["gloss_scale"])
        if self.vectors.shape != (len(self.index), self.vectors.shape[1]) or self.sense_vectors.shape[1] != 3 * self.vectors.shape[1]:
            raise StaleTable(f"{path}: word vectors {self.vectors.shape} and sense vectors {self.sense_vectors.shape} do not belong together. Rebuild it with tools/passes/senses.py.")

    def annotate(self, view: View) -> None:
        """Reading.scores["collocation"]: log-probabilities over the live readings, prior left out."""
        stems = [t.stem for t in view.tokens]
        for i, t in enumerate(view.tokens):
            if not t.ambiguous:
                continue
            ids = self.sense_ids(t)
            have = [k for k in ids if k is not None]
            if len(set(have)) < 2:
                continue
            x = context(stems, i, {t.stem, t.form}, self.index, self.vectors, self.weight)
            if x is None:
                continue
            z = self.sense_vectors[have].astype(np.float32) @ x * self.scale[have] + self.bias[have]
            if not self.kind[have].all():
                z = self.gloss_scale * z
            top = float(z.max())
            by = dict(zip(have, z - top - math.log(float(np.exp(z - top).sum()))))
            low = min(by.values()) if t.form in self.senses else sum(by.values()) / len(by)
            for s, k in zip(t.sounds, ids):
                for r in s.readings:
                    t.word.readings[r].scores["collocation"] = float(by[k]) if k is not None else float(low)

    def sense_ids(self, t: Token) -> list[int | None]:
        """The sense vector of each sound of the word, or of the stem the sound is a form of."""
        own = self.senses.get(t.form)
        if own:
            return [own.get(s.key) for s in t.sounds]
        verbs = [verb_of(t, s) for s in t.sounds]
        if pair := rivals(verbs, [s.lex for s in t.sounds]):                     # all forms of two verbs learn together
            own = self.senses.get("/".join(pair), {})
            if own:
                return [own.get(v) for v in verbs]
        out: list[int | None] = []
        for s in t.sounds:
            lemma = t.word.readings[s.readings[0]].lemma
            parent = self.senses.get(lemma) or self.senses.get(t.stem) or {}
            fit = max((k for k in parent if s.key.startswith(k)), key=len, default="")
            out.append(parent[fit] if fit else None)
        return out
