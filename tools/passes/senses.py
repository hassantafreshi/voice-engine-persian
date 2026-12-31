"""Build data/senses.npz for `pve.passes.collocation`: word vectors and one sense vector per homograph reading.

    python tools/passes/senses.py --prep DIR --out src/pve/data/senses.npz [--dim 96]

Word vectors: positive pointwise mutual information of words that share a sentence, reduced by a singular value
decomposition; training split of HomoRich only (CC0).
Trained senses: multinomial logistic regression on the context vectors of the labelled homographs.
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
from scipy.sparse.linalg import svds

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from public import public_lexicon

from pve.ir import Word
from pve.lexicon import all_glossed
from pve.passes.collocation import context, rivals
from pve.passes.grammar import Grammar
from pve.passes.tables import FEATURES
from pve.passes.view import group_sounds, loose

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--least", type=int, default=5)
    ap.add_argument("--definitions", type=Path)
    ap.add_argument("--verbs", type=int, default=1200, help="sentences for each verb of a pair that shares spellings")
    ap.add_argument("--c", type=float, default=2.0)
    a = ap.parse_args()
    from sklearn.linear_model import LogisticRegression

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
    for p in sorted(a.prep.glob("ho_*.npz")):
        d = np.load(p)
        sigs = pickle.loads(p.with_name(p.name.replace("ho_", "sig_").replace(".npz", ".pkl")).read_bytes())
        for sig, g, kind, row, tok, split in zip(d["sig"], d["gold"], d["kind"], d["row"], d["tok"], d["split"]):
            form, stem, sounds = sigs[sig]
            if split > 1:
                continue
            verbs = [next((lemma for _, lemma, person, _ in rs if person), "") for _, _, rs in sounds]
            pair = rivals(verbs, [lx for _, lx, _ in sounds])
            if pair and verbs[g] in pair and tally[pair, verbs[g], split] < a.verbs:
                tally[pair, verbs[g], split] += 1
                x = context(bow[int(row)][1], int(tok), {form, stem}, index, vec, weight)
                if x is not None:
                    X["/".join(pair)].append((int(split), verbs[g], x))
            if not kind:
                continue
            x = context(bow[int(row)][1], int(tok), {form, stem}, index, vec, weight)
            if x is not None:
                X[form].append((int(split), sounds[g][0], x))
    names, sv, bias, kinds = [], [], [], []
    score: dict[bool, Counter] = {True: Counter(), False: Counter()}
    for form, items in sorted(X.items()):
        tr = [(k, x) for s, k, x in items if s == 0]
        c = Counter(k for k, _ in tr)
        keep = [k for k, m in c.items() if m >= 12]
        if len(keep) < 2:
            continue
        tr = [(k, x) for k, x in tr if k in keep]
        m = LogisticRegression(alpha=1 / a.c, max_iter=300).fit(np.stack([x for _, x in tr]), [k for k, _ in tr])
        coef, b = m.coef_, m.intercept_
        if len(keep) == 2:
            coef, b = np.concatenate([-coef / 2, coef / 2]), np.concatenate([-b / 2, b / 2])
        prior = np.log(np.array([c[k] for k in m.classes_]) / len(tr))
        b = b - prior                                                   # evidence only: the natural prior is `lex`
        dev = [(k, x) for s, k, x in items if s == 1 and k in keep]
        for k, x in dev:
            z = coef @ x + b + prior
            score["/" in form].update(ok=int(m.classes_[z.argmax()] == k), base=int(c.most_common(1)[0][0] == k), n=1)
        for j, k in enumerate(m.classes_):
            names.append(f"{form}|{k}"); sv.append(coef[j]); bias.append(b[j]); kinds.append(1)
    for verbs, r in score.items():
        print(f"trained senses of {len({x.split('|')[0] for x in names if ('/' in x) == verbs})} {'pairs of verbs' if verbs else 'words'}; "
              f"dev accuracy {r['ok'] / max(1, r['n']):.4f} (most frequent sense {r['base'] / max(1, r['n']):.4f}, n={r['n']})", flush=True)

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
