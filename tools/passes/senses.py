"""Build data/senses.npz for `pve.passes.collocation`: word vectors and one sense vector per homograph reading.

    python tools/passes/senses.py --prep DIR --out src/pve/data/senses.npz [--dim 96]

Word vectors: positive pointwise mutual information of words that share a sentence, reduced by a singular value
decomposition; training split of HomoRich only (CC0).
Trained senses: multinomial logistic regression on the context vectors of the labelled homographs. It starts from the
gloss sense, so that a word with a few of this project's own sentences keeps what its glosses say.
Gloss senses: the lexicon explains both the sense and other words in English; the sense vector is the mean of the
vectors of the words whose explanation shares rare terms with it (glosses: this project's own and Wiktionary,
CC BY-SA 4.0). With --definitions (tools/passes/definitions.py) the words of the Persian definitions count too.
Its one parameter, the scale, is fitted by treating the trained words as if they had no sentences.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.sparse.linalg import svds

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from own_sentences import folds
from prep import SRC
from public import public_lexicon

from pve.ir import Word
from pve.lexicon import all_glossed
from pve.passes.collocation import context, rivals
from pve.passes.grammar import Grammar
from pve.passes.tables import FEATURES
from pve.passes.view import group_sounds, loose

FREE = 1.0                                       # how freely a sense may be more likely than its share, whatever the context
STOP = {"the", "and", "for", "with", "from", "that", "this", "of", "to", "in", "a", "an", "or", "by", "as", "on", "at", "is", "are", "be", "it", "its", "one", "who", "which", "what", "not", "no", "any", "some", "used", "using", "use", "see", "also", "form", "forms", "alternative", "plural", "singular", "present", "past", "stem", "person", "etc", "very", "more", "most", "other", "another", "such", "than", "into", "out", "up", "down", "name", "male", "female", "given", "surname", "common", "proper", "noun", "verb", "adjective", "adverb", "literary", "colloquial", "formal", "archaic", "obsolete", "dated", "figuratively", "especially", "usually", "often", "something", "someone", "being", "having", "have", "has", "make", "made", "do", "does", "esp", "kind", "type", "sort", "act", "state", "quality"}


def terms(gloss: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z]+", gloss.lower().replace("_", " ")):
        if len(w) < 3 or w in STOP:
            continue
        out.append(w[:-1] if w.endswith("s") and len(w) > 4 and not w.endswith("ss") else w)
    return list(dict.fromkeys(out))


def vectors(bows: list[list[str]], closed: frozenset[str], dim: int, least: int):
    df: Counter = Counter()
    for b in bows:
        df.update(set(b))
    vocab = [w for w, n in df.most_common() if n >= least and w not in closed and len(w) > 1 and not w.isdigit()]
    index = {w: i for i, w in enumerate(vocab)}
    rows, cols = [], []
    for r, b in enumerate(bows):
        for w in {x for x in b if x in index}:
            rows.append(r)
            cols.append(index[w])
    x = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(bows), len(vocab)))
    c = (x.T @ x).tocoo()
    keep = c.row != c.col
    i, j, n = c.row[keep], c.col[keep], c.data[keep]
    total = n.sum()
    m = np.asarray(x.sum(0)).ravel()
    row = np.bincount(i, n, len(vocab)) + 1e-9
    smooth = row ** 0.75
    pmi = np.log(n * smooth.sum() / (row[i] * smooth[j]))
    del total
    ok = pmi > 0
    ppmi = sp.csr_matrix((pmi[ok], (i[ok], j[ok])), shape=(len(vocab),) * 2)
    u, s, _ = svds(ppmi, k=dim, random_state=0)
    v = u * np.sqrt(s)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    weight = np.log(len(bows) / m)
    return vocab, index, v.astype(np.float32), (weight / weight.max()).astype(np.float32)


def define(path: Path, index, vec, weight) -> dict[tuple[str, str], np.ndarray]:
    """(word, phones) -> mean vector of the words its Persian definitions use, the rare ones first."""
    df: Counter = Counter()
    texts = []
    for line in path.read_text("utf-8").splitlines():
        d = json.loads(line)
        ws = [w for w in dict.fromkeys(re.findall(r"[آ-ی]+", d["text"].replace("ي", "ی").replace("ك", "ک"))) if w in index and w != d["word"]][:25]
        df.update(ws)
        texts.append((d["word"], loose(d["phones"]), ws, 0.4 if d["source"] == "dehkhoda" else 1.0))
    out: dict[tuple[str, str], np.ndarray] = defaultdict(lambda: np.zeros(vec.shape[1], np.float32))
    unit = vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9)
    for word, phones, ws, share in texts:
        for n, w in enumerate(ws):
            if df[w] < 0.02 * len(texts):                                # «رجوع», «معنی»: the language of dictionaries
                out[word, phones] += share * weight[index[w]] * math.log(len(texts) / df[w]) / (1 + 0.1 * n) * unit[index[w]]
    return out


def fit_senses(x: np.ndarray, y: np.ndarray, w: np.ndarray, start: np.ndarray, prior: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    """Multinomial logistic regression that is pulled towards `start`, the sense vectors of the glosses, instead of
    towards nothing: with a few sentences the gloss still counts, with many it does not matter. `prior`: the shares
    of the senses among the sentences; what is returned is the evidence without them."""
    k, d = start.shape
    hot = np.eye(k)[y]

    def loss(v):
        m, b = v[: k * d].reshape(k, d), v[k * d :]
        z = x @ m.T + b + prior
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        total = p.sum(1, keepdims=True)
        p /= total
        g = w[:, None] * (p - hot)
        away = m - start
        value = -(w * (z[np.arange(len(y)), y] - np.log(total[:, 0]))).sum() + (away * away).sum() / (2 * c) + (b * b).sum() / (2 * FREE)
        return value, np.concatenate([(g.T @ x + away / c).ravel(), g.sum(0) + b / FREE])

    r = minimize(loss, np.concatenate([start.ravel(), np.zeros(k)]), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    return r.x[: k * d].reshape(k, d).astype(np.float32), r.x[k * d :].astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--least", type=int, default=5)
    ap.add_argument("--definitions", type=Path)
    ap.add_argument("--verbs", type=int, default=1200, help="sentences for each verb of a pair that shares spellings")
    ap.add_argument("--own-out", type=folds, default=[4], metavar="FOLDS", help="folds of the own sentences that are not trained on, see own.py")
    ap.add_argument("--own-weight", type=float, default=10.0, help="weight of an own sentence, against 1 for a row of the corpus")
    ap.add_argument("--own-least", type=int, default=3, help="own sentences a sense needs to be trained")
    ap.add_argument("--anchor", type=float, default=1.0, help="how much of the gloss vector a trained sense starts from")
    ap.add_argument("--c", type=float, default=2.0)
    a = ap.parse_args()
    grammar, lex = Grammar(), public_lexicon()
    closed = frozenset().union(*(v for k, v in grammar.sets.items() if k in ("no_ezafe", "no_ezafe_before", "clause", "question") or k.startswith("pronoun")))
    bow = {}
    for p in sorted(a.prep.glob("bow_*.pkl")):
        for row, split, stems in pickle.loads(p.read_bytes()):
            bow[row] = (split, stems)
    train = [s for sp_, s in bow.values() if sp_ == 0]
    vocab, index, vec, weight = vectors(train, closed, a.dim, a.least)
    print("sentences", len(train), "vectors", vec.shape, flush=True)
    q = np.clip(np.rint(vec * 127 / np.abs(vec).max()), -127, 127).astype(np.int8)
    vec = q.astype(np.float32)
    for w in ("کشتی", "دریا", "پزشک", "گندم", "پادشاه"):
        if w in index:
            print("  near", w, [vocab[k] for k in np.argsort(-(vec @ vec[index[w]]) / np.linalg.norm(vec, axis=1))[1:9]])

    # ------------------------------------------------------------------ labelled contexts
    X: dict[str, list] = defaultdict(list)
    tally: Counter = Counter()
    ours: dict[str, list[bool]] = defaultdict(list)                      # which of them are own sentences
    OWN = SRC.index("own")
    for p in sorted(a.prep.glob("ho_*.npz")):
        d = np.load(p)
        sigs = pickle.loads(p.with_name(p.name.replace("ho_", "sig_").replace(".npz", ".pkl")).read_bytes())
        for sig, g, kind, row, tok, split, src in zip(d["sig"], d["gold"], d["kind"], d["row"], d["tok"], d["split"], d["src"]):
            form, stem, sounds = sigs[sig]
            if src == OWN and row % 10 in a.own_out:
                if row % 10 != a.own_out[0]:
                    continue
                split = 1                                               # held out: reported below, never learned
            if split > 1:
                continue
            verbs = [next((lemma for _, lemma, person, _ in rs if person), "") for _, _, rs in sounds]
            pair = rivals(verbs, [lx for _, lx, _ in sounds])
            if pair and verbs[g] in pair and tally[pair, verbs[g], split] < a.verbs:
                tally[pair, verbs[g], split] += 1
                x = context(bow[int(row)][1], int(tok), {form, stem}, index, vec, weight)
                if x is not None:
                    X["/".join(pair)].append((int(split), verbs[g], x))
                    ours["/".join(pair)].append(src == OWN)
            if not kind:
                continue
            x = context(bow[int(row)][1], int(tok), {form, stem}, index, vec, weight)
            if x is not None:
                X[form].append((int(split), sounds[g][0], x))
                ours[form].append(src == OWN)
    # ------------------------------------------------------------------ glosses
    gloss: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    listed = set(lex.curated)
    for shard in lex.shards:
        if shard.info.name in ("wiktionary", "own"):
            listed.update(line.split("\t", 1)[0] for line in shard.path.read_text("utf-8").splitlines())
    for w in sorted(listed):
        word = Word(w, w, 0, len(w), readings=lex.readings(w))
        fair = all_glossed(r for r in word.readings if r.scores["lex"] > -6)        # else the reading without a gloss would always lose
        for sound in group_sounds(word) if fair else ():
            for r in (word.readings[k] for k in sound.readings):
                if r.sense and "guess" not in r.sources:
                    gloss[w][sound.key].update(terms(r.sense))
    say: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for w, by in gloss.items():
        if w in index and len(by) == 1:                                  # an unambiguous word stands for its meaning
            t = next(iter(by.values()))
            for x in t:
                say[x].append((w, 1.0 / len(t)))
    print("words with a gloss", len(gloss), "terms", len(say), flush=True)

    def sense(word: str, ts: set[str]) -> np.ndarray | None:
        v, hits = np.zeros(vec.shape[1], np.float32), 0
        for t in ts:
            ws = [(w, p) for w, p in say.get(t, ()) if w != word]
            if t in _own(word, ts):
                continue
            if not ws or len(ws) > 150:
                continue
            u = sum(p * vec[index[w]] / np.linalg.norm(vec[index[w]]) for w, p in ws)
            v += u / np.linalg.norm(u) * math.log(400 / len(ws))
            hits += 1
        return np.concatenate([v / np.linalg.norm(v), np.zeros(2 * len(v), np.float32)]) if hits else None

    def _own(word, ts):
        shared = [t for k, x in gloss[word].items() for t in x]
        return {t for t in ts if shared.count(t) > 1}                      # a term both senses share tells nothing

    glossed: dict[str, dict[str, np.ndarray]] = {}
    for w, by in gloss.items():
        if len(by) > 1:
            vs = {k: v for k, ts in by.items() if (v := sense(w, ts)) is not None}
            if len(vs) > 1:
                glossed[w] = vs
    if a.definitions:
        defined = define(a.definitions, index, vec, weight)
        by_word: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
        for (w, phones), v in defined.items():
            if np.linalg.norm(v) > 0 and " " not in w:
                by_word[w][phones] = v / np.linalg.norm(v)
        for w, by in by_word.items():
            word = Word(w, w, 0, len(w), readings=lex.readings(w))
            vs: dict[str, np.ndarray] = {}
            for sound in group_sounds(word):
                parts = [x for x in (glossed.get(w, {}).get(sound.key), ) if x is not None]
                mine = by.get(loose(sound.key))
                if mine is not None:
                    parts.append(np.concatenate([mine, np.zeros(2 * len(mine), np.float32)]))
                if parts and sound.lex > -7:
                    v = sum(parts)
                    vs[sound.key] = v / np.linalg.norm(v)
            if len(vs) > 1:
                middle = sum(vs.values()) / len(vs)                      # what the senses share tells nothing
                glossed[w] = {k: (v - middle) / (np.linalg.norm(v - middle) + 1e-9) for k, v in vs.items()}
    # pretend the trained words have no sentences: accuracy and scale of the gloss route
    Z, G = [], []
    for form, items in X.items():
        vs = glossed.get(form)
        if not vs:
            continue
        ks = list(vs)
        for s, k, x in items:
            if s == 1 and k in vs:
                Z.append(np.array([vs[j] @ x for j in ks])); G.append(ks.index(k))
    acc = np.mean([z.argmax() == g for z, g in zip(Z, G)])
    chance = np.mean([1 / len(z) for z in Z])
    nll = lambda t: float(np.mean([np.log(np.exp(t * z - (t * z).max()).sum()) + (t * z).max() - t * z[g] for z, g in zip(Z, G)]))
    scale = min(np.linspace(0, 12, 49), key=nll)
    print(f"gloss route on the {len(set(X) & set(glossed))} trained words it covers: dev accuracy {acc:.4f} (chance {chance:.4f}, n={len(Z)}), scale {scale:.2f}", flush=True)
    names, sv, bias, kinds = [], [], [], []
    score: dict[str, Counter] = defaultdict(Counter)
    for form, items in sorted(X.items()):
        tr = [(k, x, a.own_weight if o else 1.0) for (s, k, x), o in zip(items, ours[form]) if s == 0]
        n = Counter(k for k, _, _ in tr)
        few = Counter(k for (s, k, _), o in zip(items, ours[form]) if s == 0 and o)
        c: Counter = Counter()
        for k, _, w in tr:
            c[k] += w
        keep = [k for k, m in n.items() if m >= 12 or few[k] >= a.own_least]
        if len(keep) < 2:
            continue
        tr = [e for e in tr if e[0] in keep]
        keep.sort()
        start = [scale * a.anchor * glossed.get(form, {}).get(k, np.zeros(tr[0][1].shape, np.float32)) for k in keep]
        prior = np.log(np.array([c[k] for k in keep]) / sum(c[k] for k in keep))
        coef, b = fit_senses(np.stack([x for _, x, _ in tr]), np.array([keep.index(k) for k, _, _ in tr]), np.array([w for _, _, w in tr]), np.stack(start), prior, a.c)
        for (s, k, x), o in zip(items, ours[form]):
            if s == 1 and k in keep:
                kind = "pairs of verbs" if "/" in form else "words, own sentences held out" if o else "words, corpus"
                score[kind].update(ok=int(keep[(coef @ x + b + prior * (not o)).argmax()] == k), base=int(c.most_common(1)[0][0] == k), n=1)
        for j, k in enumerate(keep):
            names.append(f"{form}|{k}"); sv.append(coef[j]); bias.append(b[j]); kinds.append(1)
    print("trained senses of", len({x.split("|")[0] for x in names}), "words and pairs of verbs")
    for kind, r in sorted(score.items()):
        print(f"  dev accuracy, {kind}: {r['ok'] / max(1, r['n']):.4f} (most frequent sense {r['base'] / max(1, r['n']):.4f}, n={r['n']})", flush=True)

    have = {x.split("|")[0] for x in names}
    extra = 0
    for w, vs in sorted(glossed.items()):
        if w not in have:
            extra += 1
            for k, v in vs.items():
                names.append(f"{w}|{k}"); sv.append(v); bias.append(0.0); kinds.append(0)
    print("words served by glosses alone:", extra)
    sv = np.stack(sv)
    sc = np.maximum(np.abs(sv).max(1), 1e-6) / 127
    np.savez_compressed(a.out, words="\n".join(vocab), vectors=q, weight=(weight * 255).round().clip(1, 255).astype(np.uint8), senses="\n".join(names),
                        sense_vectors=np.rint(sv / sc[:, None]).astype(np.int8), sense_scale=sc.astype(np.float32), sense_bias=np.array(bias, np.float32),
                        sense_kind=np.array(kinds, np.int8), gloss_scale=float(scale), features=FEATURES)
    print("wrote", a.out, a.out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
