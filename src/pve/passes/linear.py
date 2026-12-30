"""Light statistical scorers: hashed log-linear models, one table look-up per feature, no learned library.

    word     evidence of the context for each sound of a word that was seen in training («کشتی»), shared by all
             inflected forms of a stem or of a verb lemma
    shape    evidence for a reading from its grammar alone (word class, person, tense, clitic) against the classes
             of the neighbours; it works for words that were never seen
    ezafe    log-odds that a word carries an ezafe

All three hold CONTEXT evidence only: the natural frequency of a reading was an offset in training and enters
the decision once, as `scores["lex"]`. Weights are int8 tables of 2**bits cells addressed by a fixed hash
(CRC-32 of the feature, mixed with the class), so a model gives the same result on every machine and run.
Trained by tools/passes/train.py on the training split of HomoRich (CC0).
"""
from __future__ import annotations

import math
from pathlib import Path
from zlib import crc32

import numpy as np

from .tables import open_table
from .view import ZWNJ, Token, View, person_of, tag_of

_K1, _K2, _K3 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F), np.uint64(0x165667B19E3779F9)
_CLOSED = frozenset("PKSDRCOI")
_PRONOUN = {"من": "1s", "تو": "2s", "او": "3s", "وی": "3s", "ما": "1p", "شما": "2p", "آنها": "3p", "آن‌ها": "3p", "ایشان": "3p",
            "آنان": "3p", "اینها": "3p", "این‌ها": "3p", "اونا": "3p"}
_OPEN = Token.__new__(Token)
_CLOSE = Token.__new__(Token)
for _t, _n in ((_OPEN, "<s>"), (_CLOSE, "</s>")):
    _t.form = _t.stem = _n
    _t.cls, _t.person, _t.gap, _t.before, _t.sounds = _n, "", "", "", []


def hashes(features: list[str]) -> np.ndarray:
    return np.fromiter((crc32(f.encode()) for f in features), np.uint64, len(features))


def class_hash(name: str) -> np.uint64:
    return np.uint64((crc32(name.encode()) * int(_K3)) & 0xFFFFFFFFFFFFFFFF)


def cells(features: np.ndarray, classes: np.ndarray, bits: int) -> np.ndarray:
    """The table cells of every (class, feature) pair; shape classes x features."""
    with np.errstate(over="ignore"):
        x = (features * _K1)[None, :] ^ classes[:, None]
        x ^= x >> np.uint64(29)
        return ((x * _K2) >> np.uint64(64 - bits)).astype(np.int64)


# ---------------------------------------------------------------------------------------------- features
def _fine(t: Token) -> str:
    """A closed-class word stands for itself, any other word for its class."""
    return t.form if t.cls[:1] in _CLOSED else t.cls


def _at(ts: list[Token], j: int) -> Token:
    return ts[j] if 0 <= j < len(ts) else _OPEN if j < 0 else _CLOSE


def grammar_context(view: View, i: int) -> list[str]:
    """What the neighbourhood of word i looks like, in classes and function words."""
    ts = view.tokens
    t, a, b, a2, b2 = ts[i], _at(ts, i - 1), _at(ts, i + 1), _at(ts, i - 2), _at(ts, i + 2)
    fa, fb, fa2, fb2 = _fine(a), _fine(b), _fine(a2), _fine(b2)
    n = len(ts)
    gap = t.gap
    others = sorted({x.person for j, x in enumerate(ts) if x.person and j != i})
    pron = next((_PRONOUN[x.form] for x in reversed(ts[:i]) if x.form in _PRONOUN), "")
    later = next((x for x in ts[i + 1 :] if x.person or x.cls == "C"), None)
    near = later if later is not None and later in ts[i + 1 : i + 3] else None
    left_verb = any(x.person or x.cls == "C" for x in ts[:i])
    out = [
        "*", "a=" + fa, "b=" + fb, "a2=" + fa2, "b2=" + fb2, "ab=" + fa + "|" + fb, "bb=" + fb + "|" + fb2, "aa=" + fa2 + "|" + fa,
        "aA=" + a.cls, "bB=" + b.cls, "g=" + gap, "h=" + t.before, "gb=" + gap + "|" + fb, "ha=" + t.before + "|" + fa,
        "l=" + str(min(n - 1 - i, 3)), "f=" + str(min(i, 3)), "e=" + view.sentence.terminal,
        "p=" + pron, "o=" + "+".join(others), "v=" + ("near" if near else "far" if later else "none") + ("|L" if left_verb else ""),
        "va=" + ("1" if later else "0") + "|" + fa, "vb=" + ("1" if later else "0") + "|" + fb, "s=" + t.form[-2:], "ac=" + a.form[-2:],
        "bc=" + b.form[-1:] + b.cls, "abg=" + a.cls + "|" + gap + b.cls,
    ]
    if near:
        out.append("nv=" + near.stem)
    return out


def word_context(view: View, i: int) -> list[str]:
    """The words around word i: positions, stems, and the whole sentence as a bag."""
    ts = view.tokens
    t = ts[i]
    n = len(ts)
    out = ["w=" + t.form, "sfx=" + t.form[len(t.stem):] if t.form.startswith(t.stem) else "sfx=*"]
    for d in (-3, -2, -1, 1, 2, 3):
        x = _at(ts, i + d)
        out.append(f"w{d}=" + x.form)
        if x.stem != x.form:
            out.append(f"t{d}=" + x.stem)
        if -3 < d < 3:
            out += (f"S{d}=" + x.form[-3:], f"P{d}=" + x.form[:3])
    a, b, a2, b2 = _at(ts, i - 1), _at(ts, i + 1), _at(ts, i - 2), _at(ts, i + 2)
    out += ("ab=" + a.stem + "|" + b.stem, "aa=" + a2.stem + "|" + a.stem, "bb=" + b.stem + "|" + b2.stem, "bg=" + t.gap + b.stem)
    verb = next((x.stem for x in ts[i + 1 :] if x.person or x.cls == "C"), "")
    out.append("verb=" + verb)
    seen = {t.stem}
    for j in range(max(0, i - 12), min(n, i + 13)):
        x = ts[j]
        if j == i or x.stem in seen:
            continue
        seen.add(x.stem)
        out.append("bow=" + x.stem)
        if abs(j - i) <= 4:
            out.append("near=" + x.stem)
        if len(x.stem) > 4 and x.cls[:1] not in _CLOSED:
            out.append("stem=" + x.stem[:4])
    return out


def ezafe_context(view: View, i: int) -> list[str]:
    ts = view.tokens
    t, a, b, a2, b2 = ts[i], _at(ts, i - 1), _at(ts, i + 1), _at(ts, i - 2), _at(ts, i + 2)
    w, x, x2, p, p2 = t.form, b.form, b2.form, a.form, a2.form
    c, cb, cb2, ca, ca2 = t.cls, _fine(b), _fine(b2), _fine(a), _fine(a2)
    g, g2, s2, sx = t.gap, b.gap, w[-2:], x[-2:]
    left = len(ts) - 1 - i
    verb = next((k for k, y in enumerate(ts[i + 1 :]) if y.person or y.cls == "C"), 9)
    vb = _at(ts, i + 1 + verb).stem if verb < 3 else ""
    ra = next((k for k, y in enumerate(ts[i + 1 :]) if y.form in ("را", "رو")), 9)
    d, dr = str(min(verb, 4)), str(min(ra, 4))
    # the clause as a whole: is there a verb to come and which, is there somebody before who may be its subject
    head = _at(ts, i + 1 + verb).stem if verb < 9 else "-"
    start = next((k + 1 for k in range(i - 1, -1, -1) if ts[k].person or ts[k].cls == "C" or ts[k].gap and ts[k].gap not in "«»()" or ts[k].form == "که"), 0)
    actor = str(min(sum(ts[k].cls[:1] in "NER" and (k == start or ts[k - 1].cls[:1] != "P") for k in range(start, i)), 2)) + ("s" if i == start else "")
    end = min(verb, left)
    rest = str(min(sum(y.cls[:1] in "NER" for y in ts[i + 1 : i + 1 + end]), 3))
    b3 = _at(ts, i + 3)
    now = c + "|" + cb
    return [
        "*", "w=" + w, "s1=" + w[-1:], "s2=" + s2, "s3=" + w[-3:], "t=" + t.stem, "c=" + c, "p=" + p, "x=" + x, "x2=" + x2, "p2=" + p2,
        "wx=" + w + "|" + x, "tx=" + t.stem + "|" + b.stem, "pw=" + p + "|" + w, "xs=" + sx, "xs3=" + x[-3:], "xp=" + x[:2], "xp3=" + x[:3],
        "ps=" + p[-2:], "sx=" + s2 + "|" + x, "wxs=" + w + "|" + sx, "ss=" + s2 + "|" + sx, "xx2=" + x + "|" + x2, "g=" + g, "gx=" + g + "|" + cb,
        "l=" + str(min(left, 4)), "cb=" + cb, "ccb=" + c + "|" + cb, "ccb2=" + c + "|" + cb + "|" + g2 + cb2, "wcb=" + w + "|" + cb, "wcb2=" + w + "|" + cb + "|" + cb2,
        "cx=" + c + "|" + x, "acb=" + ca + "|" + c + "|" + cb, "ac=" + ca + "|" + c, "aacb=" + ca2 + "|" + ca + "|" + c + "|" + cb, "scb=" + s2 + "|" + cb,
        "b2=" + g2 + cb2, "g2=" + g + "|" + g2, "d=" + d, "dc=" + d + "|" + c + "|" + cb, "r=" + dr, "rc=" + dr + "|" + c + "|" + cb,
        "vb=" + vb, "vbx=" + vb + "|" + x, "vbw=" + vb + "|" + w, "pcb=" + p + "|" + cb, "e=" + str(i == 0) + c + "|" + cb, "cbs=" + c + "|" + cb + "|" + sx,
        "ccbx2=" + c + "|" + cb + "|" + x2, "h=" + t.before + c + "|" + cb,
        "hd=" + head, "hdc=" + head + "|" + now, "hdx=" + head + "|" + b.stem, "ar=" + actor + rest + "|" + now, "ard=" + actor + rest + "|" + d + dr + "|" + now,
        "arh=" + actor + rest + "|" + head + "|" + cb, "seq=" + now + "|" + g2 + cb2 + "|" + b2.gap + _fine(b3), "pseq=" + ca + "|" + now + "|" + cb2,
        "x2s=" + x2[-2:] + "|" + sx, "xg=" + x + "|" + g2 + cb2, "tr=" + t.stem + "|" + rest + actor,
    ]


# ----------------------------------------------------------------------------------------------- classes
UNTAGGED = "pos=X"


def level(z: np.ndarray, tagged: np.ndarray, lex: np.ndarray) -> np.ndarray:
    """A reading without a part of speech (a guess, a romanised corpus) gets what the tagged ones get on average.

    Its grammar is not known, so its context says nothing for it or against it."""
    if tagged.all():
        return z
    if not tagged.any():
        return np.zeros_like(z)
    return np.where(tagged, z, _logsumexp(z[tagged] + lex[tagged]) - _logsumexp(lex[tagged]))


def attributes(r) -> list[str]:
    """The grammar of a reading as classes of the `shape` model, from coarse to fine."""
    tag, f = tag_of(r), r.feats
    out = ["pos=" + tag]
    if tag in "VC":
        who = person_of(r)
        out += ("per=" + who, "form=" + f.get("Mood", "") + f.get("Tense", "") + f.get("Aspect", ""),
                "verb=" + who + f.get("Mood", "") + f.get("Tense", ""))
    if "Clitic" in f:
        out.append("clitic=" + f["Clitic"] + tag)
    if "Ye" in f:
        out.append("ye=" + tag)
    if f.get("Number") == "Plur" and tag not in "VC":
        out.append("plural")
    if r.register:
        out.append("reg=" + r.register + tag)
    return out


class Table:
    """A hashed weight table; the sum of the cells of a class is its score."""

    __slots__ = ("bits", "scale", "w")

    def __init__(self, w: np.ndarray, scale: float):
        self.w, self.scale, self.bits = w, scale, int(math.log2(len(w)))

    def score(self, features: np.ndarray, classes: np.ndarray) -> np.ndarray:
        return self.w[cells(features, classes, self.bits)].sum(axis=1, dtype=np.int32) * self.scale


class Linear:
    """The three scorers, loaded from one npz file."""

    def __init__(self, path: Path | str):
        z = open_table(path, ("word", "word_scale", "shape", "shape_scale", "ezafe", "ezafe_scale", "ezafe_bias", "ezafe_t", "stems"), "tools/passes/train.py")
        self.word = Table(z["word"], float(z["word_scale"]))
        self.shape = Table(z["shape"], float(z["shape_scale"]))
        self.ezafe = Table(z["ezafe"], float(z["ezafe_scale"]))
        self.ezafe_bias = float(z["ezafe_bias"])
        self.ezafe_t = float(z["ezafe_t"])
        keys = str(z["stems"]).split("\n")
        # stem or verb lemma -> the sounds it was seen with in training
        self.stems: dict[str, tuple[str, ...]] = {k: tuple(v.split(",")) for k, _, v in (x.partition("\t") for x in keys) if v}
        self._ezafe_class = np.array([class_hash("ezafe")], np.uint64)

    # ------------------------------------------------------------------------------------- homographs
    def score_words(self, view: View, word: bool = True, shape: bool = True) -> None:
        """Reading.scores["word"] and ["shape"]: log-probabilities over the live readings, prior left out."""
        for i, t in enumerate(view.tokens):
            if not t.ambiguous:
                continue
            grammar = hashes(grammar_context(view, i))
            classes = word_classes(t, self.stems) if word else []
            readings = t.word.readings
            if any(classes):
                words = np.concatenate([grammar, hashes(word_context(view, i))])
                ids = np.array([class_hash(c) for cs in classes for c in cs], np.uint64)
                by = np.repeat(np.arange(len(classes)), [len(c) for c in classes])
                z = np.bincount(by, self.word.score(words, ids), len(classes))
                z -= _logsumexp(z)
                for s, v in zip(t.sounds, z):
                    for k in s.readings:
                        readings[k].scores["word"] = float(v)
            if not shape:
                continue
            who = [k for s in t.sounds for k in s.readings]
            names = [attributes(readings[k]) for k in who]
            ids = np.array([class_hash(c) for cs in names for c in cs], np.uint64)
            by = np.repeat(np.arange(len(who)), [len(c) for c in names])
            z = np.bincount(by, self.shape.score(grammar, ids), len(who))
            z = level(z, np.array([n[0] != UNTAGGED for n in names]), np.array([readings[k].scores.get("lex", 0.0) for k in who]))
            z -= _logsumexp(z)
            for k, v in zip(who, z):
                readings[k].scores["shape"] = float(v)

    # ------------------------------------------------------------------------------------------ ezafe
    def score_ezafe(self, view: View) -> None:
        for i, t in enumerate(view.tokens):
            z = self.ezafe.score(hashes(ezafe_context(view, i)), self._ezafe_class)[0] + self.ezafe_bias
            t.word.ezafe_logit["linear"] = float(z) / self.ezafe_t


def word_classes(t: Token, stems: dict[str, tuple[str, ...]]) -> list[list[str]]:
    """For each sound of the word the classes that carry its evidence: the word itself, its stem, its verb.

    An inflected form borrows from its stem («کرم‌ها» kermhA counts as kerm) and a verb form from its lemma
    («ببرم» bebaram counts as بردن), so what was learned from one form holds for all. Sounds without a class
    get an empty list; when no sound has one the scorer has nothing to say about the word.
    """
    known = stems.get(t.form, ())
    readings = t.word.readings
    out: list[list[str]] = []
    for s in t.sounds:
        cs = [t.form + "|" + s.key] if s.key in known else []
        r = readings[s.readings[0]]
        verb = next((readings[k].lemma for k in s.readings if person_of(readings[k])), "")
        if verb:
            if verb in stems:
                cs.append("verb|" + verb)
        else:
            parent = r.lemma if r.lemma != t.form and r.lemma in stems else t.stem
            if parent != t.form and (sounds := stems.get(parent)):
                fit = max((k for k in sounds if s.key.startswith(k)), key=len, default="")
                if fit:
                    cs.append(parent + "|" + fit)
        out.append(cs)
    return out


def _logsumexp(z: np.ndarray) -> float:
    m = float(z.max())
    return m + math.log(float(np.exp(z - m).sum()))


__all__ = [
    "ZWNJ",
    "Linear",
    "Table",
    "View",
    "attributes",
    "cells",
    "class_hash",
    "ezafe_context",
    "grammar_context",
    "hashes",
    "word_classes",
    "word_context",
]
