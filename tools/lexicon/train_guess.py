"""Letter statistics for `pve.lexicon.guess.RuleGuesser`, from the CC0 shard and the project's own words.

    python tools/lexicon/train_guess.py [--data src/pve/data] [--check]

The own words count three times: they are names and loan words, the kind that has to be guessed.
--check leaves every tenth word out (of the own words every fifth, with everything that begins like it), prints the
accuracy on them and on the Wiktionary words that neither file contains, and writes nothing.
"""
from __future__ import annotations

import argparse
import collections
import math
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pve.lexicon.guess import RuleGuesser, contexts
from pve.lexicon.spelling import alignments
from pve.lexicon.store import parse_entry
from pve.phonemes import canonical


def words(path: Path):
    for line in path.read_text("utf-8").splitlines():
        f = line.split("\t")
        yield f[0], [e for e in map(parse_entry, f[1:]) if not e.ezafe]


def train(rows, out: Path, least: tuple[int, ...] = (1, 1, 1, 2, 2, 3)) -> None:
    table: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for word, entries in rows:
        entries = [e for e in entries if e.weight >= 0.5]
        if not entries:
            continue
        total = sum(e.weight for e in entries)
        for e in entries:
            if e.weight < 0.25 * total:
                continue
            for al in alignments(word, e.phones, 1):
                prev, n = "", 1 + max(0, int(math.log10(e.weight)))
                for i, chunk in enumerate(al):
                    for key in contexts(word, i, prev):
                        table[key][chunk] += n
                    prev = chunk or prev
    lines = []
    for key, c in table.items():
        if sum(c.values()) < least[5 - (5 - int(key[0]))] and key[0] in "345":
            continue
        lines.append((key.encode() + b"\t", " ".join(f"{k}:{v}" for k, v in c.most_common(12)).encode()))
    lines.sort()
    out.write_bytes(b"".join(a + b + b"\n" for a, b in lines))


def score(g: RuleGuesser, rows, limit: int) -> str:
    rows = list(rows)
    rows = rows[:: max(1, len(rows) // limit)]
    n = hit = in3 = in5 = 0
    for word, entries in rows:
        gold = {canonical(e.phones).replace("?", "").replace("ow", "o") for e in entries}
        got = [canonical(p).replace("?", "").replace("ow", "o") for p, _ in g.guess(word)]
        n += 1
        hit += bool(got and got[0] in gold)
        in3 += bool(gold & set(got[:3]))
        in5 += bool(gold & set(got))
    return f"top1 {hit / n:.1%}  top3 {in3 / n:.1%}  top5 {in5 / n:.1%}  N={n}"


OWN_WEIGHT = 3


def fold_of(word: str, folds: int = 5) -> int:
    """Words that begin alike go into the same fold, so that no inflected form gives its stem away."""
    return zlib.crc32(word[:4].encode()) % folds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "src" / "pve" / "data")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    rows = list(words(a.data / "cc0.tsv"))
    own = list(words(a.data / "own.tsv")) if (a.data / "own.tsv").exists() else []
    if not a.check:
        train(rows + own * OWN_WEIGHT, a.data / "guess.tsv")
        print("guess.tsv", (a.data / "guess.tsv").stat().st_size / 1e6, "MB")
        return
    held = [r for i, r in enumerate(rows) if i % 10 == 0 and sum(e.weight for e in r[1]) >= 2]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "guess.tsv"
        out = {w for w, _ in held}
        train([r for i, r in enumerate(rows) if i % 10] + [r for r in own if fold_of(r[0]) and r[0] not in out] * OWN_WEIGHT, path)
        g = RuleGuesser(path)
        known = {w for w, _ in rows}
        print("held-out CC0 words     ", score(g, held, 1500))
        print("held-out own words     ", score(g, [r for r in own if not fold_of(r[0]) and r[0] not in known], 1500))
        known |= {w for w, _ in own}
        new = [(w, m) for w, es in words(a.data / "wiktionary.tsv") if w not in known and len(w) > 2
               for m in [[e for e in es if e.weight >= 2]] if m]
        print("Wiktionary, in neither ", score(g, new, 1500))
        g.BONUS = 0.0
        print("   without the patterns", score(g, new, 1500))


if __name__ == "__main__":
    main()
