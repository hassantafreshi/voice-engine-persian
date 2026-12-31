"""Is the gain of the sense model understanding or memory? Reads RUN_DIR/dev_rows.npz of pt_train.py.

  python tools/structure/pt_memory.py RUN_DIR [RUN_DIR ...]

Rows of the development split, under the training protocol, split by how often the word form was labelled in the
training rows and by whether every sound has a gloss. Columns: the linear base, the base with the full correction,
and the correction without the identities of trained readings (noid), without the glosses (nogloss), without both
(neither: the grammar of the readings against the sentence). Intervals are 95 %, from resampling word forms, since
the rows of one word are not independent.
"""
from __future__ import annotations

import argparse
import collections
import os

import numpy as np

COLS = ("lin", "comb", "noid", "nogloss", "neither")


def interval(gain, word, rounds=2000):
    """95 % interval of the mean of `gain`, by resampling words"""
    names, inv = np.unique(word, return_inverse=True)
    s, n = np.bincount(inv, gain), np.bincount(inv)
    pick = np.random.default_rng(0).integers(0, len(names), (rounds, len(names)))
    return np.percentile(100 * s[pick].sum(1) / n[pick].sum(1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    for run in a.runs:
        z = np.load(os.path.join(run, "dev_rows.npz"))
        d = {k: z[k] for k in z.files}
        run_ok = (d["kind"] == 1) & ~d["held"]
        c, cp = d["count"], d["complete"]
        groups = {"running text, all": run_ok}
        for name, m in (("form never labelled in training", c == 0), ("1 to 9 times", (c > 0) & (c < 10)), ("10 to 99 times", (c >= 10) & (c < 100)),
                        ("100 times or more", c >= 100)):
            groups[f"  {name}"] = run_ok & m
            groups[f"    {name}, complete glosses"] = run_ok & m & cp
            groups[f"    {name}, incomplete"] = run_ok & m & ~cp
        for name, m in (("prior open (under 1.5 nats)", d["gap"] < 1.5), ("prior fairly clear (1.5 to 4)", (d["gap"] >= 1.5) & (d["gap"] < 4)), ("prior clear (4 or more)", d["gap"] >= 4)):
            groups[f"  {name}"] = run_ok & m
        groups["written development sentences"] = (d["kind"] == 2) & ~d["held"]
        groups["  complete glosses"] = groups["written development sentences"] & cp
        groups["  incomplete"] = groups["written development sentences"] & ~cp
        groups["curated homograph rows, seen words"] = (d["kind"] == 0) & ~d["held"]
        if d["held"].any():
            groups["held-out words"] = d["held"]
            groups["  held-out words, written sentences"] = d["held"] & (d["kind"] == 2)
            groups["  held-out words, complete glosses"] = d["held"] & cp
            groups["  held-out words, incomplete"] = d["held"] & ~cp
        print(f"== {run}\n{'':52s}{'n':>7s}{'words':>7s}" + "".join(f"{x:>9s}" for x in COLS) + "   gain of comb over lin")
        for name, m in groups.items():
            if m.sum() < 20:
                continue
            gain = d["comb"][m].astype(float) - d["lin"][m]
            lo, hi = interval(gain, d["word"][m])
            print(f"{name:52s}{m.sum():7d}{len(set(d['word'][m])):7d}" + "".join(f"{100 * d[x][m].mean():9.2f}" for x in COLS) + f"   {100 * gain.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")
        up, down, n = (collections.Counter(d["word"][run_ok & m]) for m in (d["comb"] & ~d["lin"], ~d["comb"] & d["lin"], np.ones(len(c), bool)))
        net = {w: up[w] - down[w] for w in up | down}
        total = sum(net.values())
        top = sorted(net, key=net.get, reverse=True)
        print(f"net gain on running text {total} rows; the 20 words that gain most carry {sum(net[w] for w in top[:20])}")
        print("  gain:", ", ".join(f"{w} +{up[w]}/-{down[w]} of {n[w]}" for w in top[:20]))
        print("  loss:", ", ".join(f"{w} +{up[w]}/-{down[w]} of {n[w]}" for w in top[::-1][:15] if net[w] < 0))


if __name__ == "__main__":
    main()
