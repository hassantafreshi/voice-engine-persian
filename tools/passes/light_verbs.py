"""Learn which words make a compound with a light verb («رخ داد», «شکست خورد») from running text.

    python tools/passes/light_verbs.py --prep DIR --out src/pve/data/light_verbs.tsv

A pair counts as a compound when the word stands directly before the verb more often than chance allows and a
fair share of its uses do so. Only the training split of HomoRich (CC0) is read.
"""
from __future__ import annotations

import argparse
import math
import pickle
import sys
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pve.passes.grammar import Grammar


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--least", type=int, default=6)
    ap.add_argument("--share", type=float, default=0.06)
    a = ap.parse_args()
    g = Grammar()
    light, closed = g.sets["light_verb"] - {"بودن"}, g.sets["no_ezafe"] | g.sets["no_ezafe_before"] | frozenset(g.pronouns)
    word: Counter = Counter()
    verb: Counter = Counter()
    pair: Counter = Counter()
    total = 0
    for p in sorted(a.prep.glob("bow_*.pkl")):
        for _, split, stems in pickle.loads(p.read_bytes()):
            if split:
                continue
            total += len(stems)
            word.update(stems)
            for x, y in pairwise(stems):
                if y in light and x not in closed and len(x) > 1 and not x.endswith("ن" if x in light else "\0"):
                    pair[x, y] += 1
            verb.update(s for s in stems if s in light)
    out: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for (x, v), n in pair.items():
        share = n / word[x]
        pmi = math.log(n * total / (word[x] * verb[v]))
        # a homograph shares its uses with its other sense («کشتی» ship), so many and unexpected pairs count too
        if n >= a.least and pmi > 0.8 and (share >= a.share or n >= 12) and not x.isdigit():
            out[x].append((n, v))
    with a.out.open("w", encoding="utf-8") as f:
        f.write("# word <TAB> light verbs it makes a compound with. Learned from HomoRich (CC0) by tools/passes/light_verbs.py\n")
        for x in sorted(out):
            f.write(x + "\t" + " ".join(v for _, v in sorted(out[x], reverse=True)) + "\n")
    print(len(out), "words,", sum(map(len, out.values())), "compounds")


if __name__ == "__main__":
    main()
