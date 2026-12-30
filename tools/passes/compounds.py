"""The compounds that people also write with a space: src/pve/data/compounds.tsv.

    python tools/passes/compounds.py --rows homorich.pkl --out src/pve/data/compounds.tsv

«کتاب‌فروش», «روان‌شناس», «تصمیم‌گیری»: two words joined by a half-space in the training rows of HomoRich (CC0), in the
hand-written lexicon or in Wiktionary. Between their parts there is no ezafe, also when the half-space is a space.
A pair whose annotated phones show an ezafe inside is left out, and so is one that is said with an ezafe where it is
written with a space («قابل توجه», «محیط زیست»). One line per second part:
second part TAB first parts.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from prep import between, vocabulary
from public import public_lexicon

from pve.passes.view import View
from pve.text import parse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = [r for r in pickle.loads(a.rows.read_bytes()) if r["split"] == "train" and r["al"]]
    words, lex = vocabulary(rows), public_lexicon()
    said: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for r in rows:
        for w, p in zip(r["t"], r["pw"]):
            parts = w.split("\u200c")
            if words.is_compound(parts):
                said[parts[0], parts[1]][p] += len(parts) == 2
    known: set[str] = set(lex.curated)
    for shard in lex.shards:
        if shard.info.name == "wiktionary":
            known.update(line.split("\t", 1)[0] for line in shard.path.read_text("utf-8").splitlines())
    for w in known:
        parts = w.split("\u200c")
        if words.is_compound(parts):
            said[parts[0], parts[1]].update(x.phones for x in lex.readings(w)[:1] if len(parts) == 2)
    out: dict[str, set[str]] = defaultdict(set)
    linked = 0
    for (x, y), phones in said.items():
        v = [v for s in lex.annotate(parse(x + " " + y)).sentences for v in View(s).tokens]
        votes = Counter({0: 0.5})
        for p, n in phones.items():
            if len(v) == 2 and n:
                votes[between(v[0], v[1], p)] += n
        if votes[1] > votes[0]:
            linked += 1
        else:
            out[y].add(x)
    lines = ["# Two words that form a compound and are also written with a space; no ezafe between them. Made by tools/passes/compounds.py."]
    lines += [f"{y}\t{' '.join(sorted(xs))}" for y, xs in sorted(out.items())]
    a.out.write_text("\n".join(lines) + "\n", "utf-8")
    print(sum(map(len, out.values())), "compounds,", linked, "left out because an ezafe is heard inside")


if __name__ == "__main__":
    main()
