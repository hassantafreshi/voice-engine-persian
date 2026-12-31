"""The compounds that people also write with a space: src/pve/data/compounds.tsv.

    python tools/passes/compounds.py --rows homorich.pkl --out src/pve/data/compounds.tsv

«کتاب‌فروش», «روان‌شناس», «تصمیم‌گیری»: two words joined by a half-space in the training rows of HomoRich (CC0), in the
hand-written lexicon or in Wiktionary. Between their parts there is no ezafe, also when the half-space is a space.
A pair whose annotated phones show an ezafe inside is left out, and so is one that is said with an ezafe where it is
written with a space («قابل توجه», «محیط زیست»). One line per second part:
second part TAB first parts TAB sounds. The third field is there when a part is a homograph and the compound settles
which: «کار TAB کشتی ... TAB کشتی:koSti:» is koStikAr, not keSti kAr; the first part, its sound, the sound of the second.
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

from pve.passes.grammar import Grammar
from pve.passes.view import View, loose
from pve.text import parse

OFTEN = 3                                        # rows that must have a compound no dictionary lists, before it settles a sound
SETTLED = 0.9                                    # share of the uses of a compound that must agree on the sounds of its parts


def sounds(a, b, phones: Counter, doubt: bool) -> tuple[str, str]:
    """The sounds of the parts a and b in a compound said like this; "" for a part that has one sound, or when it is not
    settled. With `doubt` the usual sound of a part tells nothing («تله‌کابین» is labelled tale, trap, for tele)."""
    votes: Counter = Counter()
    for p, n in phones.items():
        fit = {(i, j) for i, s in enumerate(a.sounds) for j, t in enumerate(b.sounds)
               if any(loose(a.word.readings[x].phones + b.word.readings[y].phones) == loose(p) for x in s.readings for y in t.readings)}
        votes[fit.pop() if len(fit) == 1 else None] += n
    best, n = votes.most_common(1)[0]
    if best is None or n < SETTLED * votes.total():
        return "", ""
    return tuple(t.sounds[k].key if t.ambiguous and not (doubt and k == 0) else "" for t, k in ((a, best[0]), (b, best[1])))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = [r for r in pickle.loads(a.rows.read_bytes()) if r["split"] == "train" and r["al"]]
    words, lex = vocabulary(rows), public_lexicon()
    sets = Grammar().sets
    closed = sets["no_ezafe"] | sets["no_ezafe_before"]        # «گل رو» is also a flower and را: such a pair settles nothing
    said: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for r in rows:
        for w, p in zip(r["t"], r["pw"]):
            parts = w.split("\u200c")
            if words.is_compound(parts):
                said[parts[0], parts[1]][p] += len(parts) == 2
    listed: dict[tuple[str, str], Counter] = defaultdict(Counter)
    known: set[str] = set(lex.curated)
    for shard in lex.shards:
        if shard.info.name == "wiktionary":
            known.update(line.split("\t", 1)[0] for line in shard.path.read_text("utf-8").splitlines())
    for w in known:
        parts = w.split("\u200c")
        if words.is_compound(parts):
            said[parts[0], parts[1]].update(x.phones for x in lex.readings(w)[:1] if len(parts) == 2)
            if len(parts) == 2:
                listed[parts[0], parts[1]].update(x.phones for x in lex.readings(w)[:1])
    out: dict[str, set[str]] = defaultdict(set)
    settled: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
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
            heard = listed.get((x, y)) or (phones if phones.total() >= OFTEN else Counter())       # a dictionary, else several rows
            usual = (x, y) not in listed                         # a corpus labelled by machine errs towards the usual reading
            if len(v) == 2 and heard and not {x, y} & closed and v[0].cls[:1] != "M" and any(found := sounds(v[0], v[1], heard, usual)):
                settled[y][x] = found
    lines = ["# Two words that form a compound and are also written with a space; no ezafe between them. Made by tools/passes/compounds.py."]
    lines += [f"{y}\t{' '.join(sorted(xs))}" + "".join("\t" + " ".join(":".join((x, *settled[y][x])) for x in sorted(settled[y])) for _ in "1" if y in settled)
              for y, xs in sorted(out.items())]
    a.out.write_text("\n".join(lines) + "\n", "utf-8")
    print(sum(map(len, out.values())), "compounds,", linked, "left out because an ezafe is heard inside;", sum(map(len, settled.values())), "settle the sound of a homograph")


if __name__ == "__main__":
    main()
