"""The weights `_UNLISTED` of pve/lexicon/lexicon.py: what a joined word that nobody lists is most likely to be.

    python tools/lexicon/fit_unlisted.py [--data src/pve/data]

Gold, two kinds that count the same: the words of own.tsv (names and loan words, frequent today), read by a lexicon without
own.tsv and with a guesser that has not seen the word (five folds); and the words that only wiktionary.tsv has (Arabic and
literary words), read by a lexicon without it. For every word that has to be weighed the candidates compete in one softmax.
Prints the weights; paste them.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import minimize  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools" / "lexicon")]
from train_guess import OWN_WEIGHT, fold_of, train, words

from pve.lexicon import SHARDS, Lexicon
from pve.lexicon import lexicon as module
from pve.lexicon.guess import RuleGuesser
from pve.lexicon.pool import loose

NAMES = list(module._UNLISTED)
LOCAL = ("own", "moein", "dehkhoda", "names")          # published weights are made from published data
FOLDS = 5


def key(phones: str) -> str:
    return loose(phones).replace("ow", "o")


class Recorder(Lexicon):
    seen = None

    def _signs(self, *a):
        self.seen = super()._signs(*a)
        return self.seen


def collect(lex: Recorder, golds: list[tuple[str, set[str]]], data: list, weighed: list[int]) -> None:
    for word, gold in golds:
        lex.seen = None
        lex._known_uncached(word)
        if lex.seen:
            weighed[0] += 1
            y = np.array([key(c.best_phones) in gold for c, _ in lex.seen])
            if y.any():
                data.append((np.array([[f.get(n, 0.0) for n in NAMES] for _, f in lex.seen]), y))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "src" / "pve" / "data")
    ap.add_argument("--own-weight", type=int, default=OWN_WEIGHT, help="how often the guesser sees the own words")
    a = ap.parse_args()
    cc0, own = list(words(a.data / "cc0.tsv")), list(words(a.data / "own.tsv"))
    shards = [n for n, s in SHARDS.items() if s.default and n not in LOCAL]
    golds: dict[int, list] = {k: [] for k in range(FOLDS)}
    for word, entries in own:
        real = [e for e in entries if e.weight >= 3 and "Part" not in e.feats]
        if real:
            best = max(real, key=lambda e: e.weight).phones
            golds[fold_of(word, FOLDS)].append((word, {key(e.phones) for e in entries if e.phones == best or e.feats.get("VariantOf") == best}))
    modern: list = []
    literary: list = []
    n_modern, n_literary = [0], [0]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "guess.tsv"
        for k in range(FOLDS):
            train(cc0 + [r for r in own if fold_of(r[0], FOLDS) != k] * a.own_weight, path)
            collect(Recorder(a.data, shards=shards, guesser=RuleGuesser(path)), golds[k], modern, n_modern)
        train(cc0 + own * a.own_weight, path)
        lex = Recorder(a.data, shards=[n for n in SHARDS if n in ("own", "cc0", "geonames")], guesser=RuleGuesser(path))
        known = {w for w, _ in cc0} | {w for w, _ in own} | set(lex.curated)
        rest = [(w, {key(e.phones) for e in es}) for w, es in words(a.data / "wiktionary.tsv") if w not in known]
        collect(lex, rest, literary, n_literary)
    kinds = [(modern, n_modern[0]), (literary, n_literary[0])]

    def loss(t: np.ndarray) -> tuple[float, np.ndarray]:
        total, grad = 0.0, np.zeros(len(t))
        for data, _ in kinds:
            for x, y in data:
                s = x @ t
                p = np.exp(s - s.max())
                p /= p.sum()
                q = p * y
                total -= np.log(q.sum()) / len(data)
                grad -= (q / q.sum() - p) @ x / len(data)
        return total + 0.004 * t @ t, grad + 0.008 * t

    def first(t: np.ndarray) -> str:
        return " / ".join(f"{sum(bool(y[(x @ t).argmax()]) for x, y in data) / n:.1%}" for data, n in kinds)

    now = np.array([module._UNLISTED[n] for n in NAMES])
    fit = minimize(loss, now, jac=True, method="L-BFGS-B")
    print(f"own / Wiktionary: {n_modern[0]} / {n_literary[0]} words weighed; right one among the candidates "
          f"{len(modern) / n_modern[0]:.1%} / {len(literary) / n_literary[0]:.1%}; first {first(now)} -> {first(fit.x)}")
    print({n: round(float(v), 2) for n, v in zip(NAMES, fit.x)})


if __name__ == "__main__":
    main()
