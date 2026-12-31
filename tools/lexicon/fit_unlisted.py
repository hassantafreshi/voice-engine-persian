"""The weights `_UNLISTED` of pve/lexicon/lexicon.py: what a joined word that nobody lists is most likely to be.

    python tools/lexicon/fit_unlisted.py --work DIR [--data src/pve/data] [--spoken FILE]

DIR is what `train_letters.py --check` left: a guesser that has not seen an eighth of the words. Each of these words is hidden in
turn, in all its spellings, from the published shards and the hand-written file, and read. Kinds of words, each with its say:

    parts   its letters fall into listed parts, and it is said as they are («کمرشکن», «غیررسمی», «مقصودمان»)
    other   its letters fall into listed parts by chance («کامران»)
    own     the words of own.tsv: names and loan words, frequent today
    old     the words that only wiktionary.tsv has: Arabic and literary words
    spoken  FILE: word TAB phones/phones, spoken forms that no list has and somebody has judged («برسونم»). Not in this repository

For each word that has to be weighed the candidates compete in one softmax. One half of the words is fitted, on the other half
the accuracy is measured. Prints the weights; paste them.
"""
from __future__ import annotations

import argparse
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools" / "lexicon")]
from train_guess import words
from train_letters import HeldOut

from pve.lexicon import SHARDS, Lexicon, compounds, nouns
from pve.lexicon import lexicon as module
from pve.lexicon.guess import RuleGuesser
from pve.lexicon.letters import LetterGuesser
from pve.lexicon.pool import NAMES, loose
from pve.lexicon.spelling import ZWNJ, fold
from pve.lexicon.store import Shard

FEATURES = list(module._UNLISTED)
LOCAL = ("moein", "dehkhoda", "names")                 # published weights are made from published data
SAY = {"parts": 2.5, "other": 0.4, "own": 0.8, "old": 0.5, "spoken": 1.0}


def key(phones: str) -> str:
    return loose(phones).replace("ow", "o").replace("?", "")


def bare(word: str) -> str:
    return word.replace(ZWNJ, "").replace("آ", "ا").replace("ئ", "ی")


class Veil:
    """A shard in which one word cannot be found. The gazetteer is left open: it is no list of words but evidence to be weighed."""

    def __init__(self, shard, lex: Hiding) -> None:
        self.shard, self.lex, self.info = shard, lex, shard.info

    def get(self, word: str):
        return [] if bare(word) == self.lex.hidden and self.info.name not in NAMES else self.shard.get(word)

    def __contains__(self, word: str) -> bool:
        return bool(self.get(word))


class Hiding(Lexicon):
    hidden = ""
    seen = None

    def __init__(self, *a, **kw) -> None:
        super().__init__(*a, **kw)
        self.shards = [Veil(s, self) for s in self.shards]                 # type: ignore[misc]

    def _signs(self, *a):
        self.seen = super()._signs(*a)
        return self.seen

    def ask(self, word: str):
        self.hidden, self.seen = bare(word), None
        spellings = {word, word.replace(ZWNJ, "")}
        tables: tuple[dict[str, Any], ...] = (self.curated, self.glosses, self.related)
        gone = [(t, w, t.pop(w)) for t in tables for w in spellings if w in t]
        closed = spellings & self.closed
        self.closed -= closed
        try:
            return self._known_uncached(word)
        finally:
            self.closed |= closed
            self.hidden = ""
            for t, w, x in gone:
                t[w] = x


def golds(data: Path, lex: Lexicon) -> dict[str, dict[str, set[str]]]:
    """kind -> word -> the sounds that count as right."""
    own, wiki, cc0 = ({w: [e for e in es if e.weight > 0] for w, es in words(data / f"{n}.tsv")} for n in ("own", "wiktionary", "cc0"))
    out: dict[str, dict[str, set[str]]] = {k: {} for k in SAY}
    for w, es in own.items():
        real = [e for e in es if e.weight >= 3 and "Part" not in e.feats]
        if real:
            best = max(real, key=lambda e: e.weight).phones
            out["own"][w] = {key(e.phones) for e in es if e.phones == best or e.feats.get("VariantOf") == best}
    out["old"] = {w: {key(e.phones) for e in es} for w, es in wiki.items() if es and w not in own and w not in cc0 and w not in lex.curated}
    frequent = dict(out["own"])
    for w, es in cc0.items():
        best_entry = max(es, key=lambda e: e.weight, default=None)
        if w not in frequent and best_entry and best_entry.weight >= max(3, 0.7 * sum(e.weight for e in es)):
            frequent[w] = {key(e.phones) for e in wiki[w]} if wiki.get(w) else {key(best_entry.phones)}
    listed = own.keys() | wiki.keys() | cc0.keys() | lex.curated.keys()
    for w, right in frequent.items():
        if len(w) > 4 and w not in lex.curated and not lex.verbs.analyse(w):
            sums = _sums(w, lex, listed)
            if sums:
                out["parts" if right & sums else "other"][w] = right
    return out


def _sums(word: str, lex: Lexicon, listed: set[str]) -> set[str]:
    """What the word would sound like as the sum of two listed parts; empty if it cannot be cut into such parts."""
    out: set[str] = set()

    def said(part: str) -> set[str]:
        return {a.phones for a in lex._base(part)} if part in listed else set()

    for k in range(2, len(word)):
        a, b = word[:k].rstrip(ZWNJ), word[k:].lstrip(ZWNJ)
        if word[k - 1] == ZWNJ or len(a) < 2 or not b:
            continue
        if a in listed:
            out |= {key(x.phones) for x in nouns.analyse(word, lambda s, a=a: lex._base(s) if s == a else ())}      # type: ignore[misc]
        first = {p for let, p, _ in compounds.PREFIXES if let == a} | (said(a) if len(a) > 2 else set())
        last = {x.phones for x in lex._suffixoids.get(b, ())} | {p for let, p, _ in compounds.SUFFIXES if let == b and len(b) > 2}
        last |= said(b) if len(b) > 2 else set()
        out |= {key(x + link + y) for x in first for y in last for link in ("", "e", "o")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "src" / "pve" / "data")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--spoken", type=Path)
    a = ap.parse_args()
    shards = [n for n, s in SHARDS.items() if s.default and n not in LOCAL]
    gold, held = golds(a.data, Lexicon(a.data, shards=shards)), HeldOut(a.data)
    gold = {kind: {w: right for w, right in wanted.items() if w in held} for kind, wanted in gold.items()}
    if a.spoken:
        rows = [x.split("\t") for x in a.spoken.read_text("utf-8").splitlines()]
        gold["spoken"] = {fold(w): {key(p) for p in ph.split("/")} for w, ph in rows}
    guesser = LetterGuesser(a.work / "letters.onnx", RuleGuesser(a.work / "guess.tsv"), Shard(a.work / "titles.tsv", SHARDS["titles"]))
    lex = Hiding(a.data, shards=shards, guesser=guesser)
    data: dict[str, list] = defaultdict(list)
    weighed: Counter[str] = Counter()
    tried: Counter[str] = Counter()
    first: Counter[str] = Counter()
    flagged: Counter[str] = Counter()
    sure: Counter[str] = Counter()
    for kind, wanted in gold.items():
        for w, right in wanted.items():
            known = lex.ask(w)
            if zlib.crc32(w.encode()) % 2 == 0:
                good, doubt = key(known.readings[0].phones) in right, "W-GUESS" in known.flags
                tried[kind] += 1
                first[kind] += good
                flagged[kind] += not good and doubt
                sure[kind] += good and doubt
            elif lex.seen:
                weighed[kind] += 1
                y = np.array([key(c.best_phones) in right for c, _ in lex.seen])
                if y.any():
                    data[kind].append((np.array([[f.get(n, 0.0) for n in FEATURES] for _, f in lex.seen]), y))

    def loss(t: np.ndarray) -> tuple[float, np.ndarray]:
        total, grad = 0.0, np.zeros(len(t))
        for kind, rows in data.items():
            say = SAY[kind] / weighed[kind]
            for x, y in rows:
                s = x @ t
                p = np.exp(s - s.max())
                p /= p.sum()
                q = p * y
                total -= say * np.log(q.sum())
                grad -= say * (q / q.sum() - p) @ x
        return total + 0.0005 * t @ t, grad + 0.001 * t

    now = np.array([module._UNLISTED[n] for n in FEATURES])
    fit = minimize(loss, now, jac=True, method="L-BFGS-B", options={"maxiter": 400})
    for kind, rows in data.items():
        a0, a1 = (sum(bool(y[(x @ t).argmax()]) for x, y in rows) / weighed[kind] for t in (now, fit.x))
        n = tried[kind]
        print(f"{kind:6} fitted on {weighed[kind]:5} words, first of the weighed {a0:.1%} -> {a1:.1%}; other half, with the weights in "
              f"the file: {n:5} words, first {first[kind] / n:.1%}, flagged {flagged[kind] / max(1, n - first[kind]):.0%} of the wrong ones "
              f"and {sure[kind] / max(1, first[kind]):.0%} of the right ones")
    print({n: round(float(v), 2) for n, v in zip(FEATURES, fit.x, strict=True)})


if __name__ == "__main__":
    main()
