"""Fixed pairs with «و»: src/pve/data/pairs.tsv.

    python tools/passes/pairs.py --rows homorich.pkl --out src/pve/data/pairs.tsv

«رفت و آمد», «گفت و گو», «خلق و خوی» are one word said with -o-: raft-o-Amad, not raft va Amad. A pair is taken from
  * a joined spelling that a dictionary lists, or several rows of HomoRich (CC0) write: «گفت‌وگو», «رفت‌و‌آمد», «زدوخورد»,
    when its phones are those of the first part, -o-, and those of the second;
  * two words that HomoRich writes apart, when its labels link them more often than not.
Numbers are not listed, the verbaliser writes them. An inflected second part («هوای») is left to its base.
One line per pair: first TAB second TAB phones of each; no phones when only running text shows the pair.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from public import public_lexicon

from pve.passes.grammar import Grammar
from pve.passes.pairs import bases
from pve.passes.view import is_finite, loose, tag_of

OFTEN = 3                                        # rows that must show a pair no dictionary lists
ZWNJ = "\u200c"
DICTIONARIES = ("wiktionary", "own")


def splits(word: str) -> list[tuple[str, str]]:
    """The places where «و» can join two parts of at least two letters."""
    out = []
    for i, letter in enumerate(word):
        if letter == "و":
            a, b = word[:i].rstrip(ZWNJ), word[i + 1 :].lstrip(ZWNJ)
            if len(a) > 1 and len(b) > 1 and ZWNJ not in a + b:
                out.append((a, b))
    return out


class Parts:
    def __init__(self, lexicon):
        self.lexicon, self.known = lexicon, {}

    def readings(self, word: str) -> list:
        if word not in self.known:
            self.known[word] = [r for r in self.lexicon.readings(word) if any(s.startswith("lex:") for s in r.sources) or word in self.lexicon.curated or r.pos == "VERB"]
        return self.known[word]

    def fit(self, a: str, b: str, phones: str) -> tuple[str, str] | None:
        """The readings of a and b that make up the phones with -o- between them."""
        for x in self.readings(a):
            for y in self.readings(b):
                if loose(phones) == loose(x.phones + "o" + y.phones):
                    return x.phones, y.phones
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = [r for r in pickle.loads(a.rows.read_bytes()) if r["split"] == "train" and r["al"]]
    lex = public_lexicon()
    parts, sets = Parts(lex), Grammar().sets
    closed = sets["no_ezafe"] | sets["no_ezafe_before"]
    written: Counter = Counter()
    apart: dict[tuple[str, str], Counter] = defaultdict(Counter)
    linked: Counter = Counter()
    for r in rows:
        t, p = r["t"], r["pw"]
        for w in t:
            if "و" in w[1:-1]:
                written[w] += 1
        for i in range(1, len(t) - 1):
            if t[i] == "و" and p[i] in ("va", "o", "?o"):
                linked[t[i - 1], t[i + 1]] += p[i] != "va"
                apart[t[i - 1], t[i + 1]][p[i - 1], p[i + 1]] += 1
    listed = set(lex.curated)
    for shard in lex.shards:
        if shard.info.name in DICTIONARIES:
            listed.update(line.split("\t", 1)[0] for line in shard.path.read_text("utf-8").splitlines())
    out: dict[tuple[str, str], tuple[str, str]] = {}
    joined = 0
    for w in sorted(listed | {w for w, n in written.items() if n >= OFTEN and ZWNJ in w}):
        for x, y in splits(w):
            said = next((f for r in lex.readings(w)[:2] if (f := parts.fit(x, y, r.phones))), None)
            if said and w not in listed:                         # «جنب‌وجوش» is labelled janb as often as jonb: ask the rows with a space too
                votes = Counter({f: n for (p, q), n in apart[x, y].items() if (f := parts.fit(x, y, p + "o" + q))})
                said = votes.most_common(1)[0][0] if votes else said
            names = ZWNJ not in w and (x, y) not in apart and not all(any(is_finite(r) for r in parts.readings(p)) for p in (x, y))
            if said and not names and not {x, y} & closed and tag_of(parts.readings(x)[0]) != "M":       # «کیلومتر» is no کیل و متر
                joined += (x, y) not in out
                out.setdefault((x, y), said)
    for (x, y), phones in apart.items():
        n = phones.total()
        if n < OFTEN or linked[x, y] * 2 <= n or {x, y} & closed or (x, y) in out:
            continue
        tags = [tag_of(rs[0]) if (rs := parts.readings(w)) else "" for w in (x, y)]
        if any(t in ("", "M", "P", "K", "S", "D") for t in tags):
            continue
        out[x, y] = "", ""
    out = {(x, y): v for (x, y), v in out.items() if not any((x, b) in out for b in bases(y)[1:])}
    lines = ["# Fixed pairs with «و», said with -o-. first <TAB> second <TAB> their phones. Made by tools/passes/pairs.py from this project's dictionary, Wiktionary and HomoRich (CC0)."]
    lines += ["\t".join((*k, *out[k])) for k in sorted(out)]
    a.out.write_text("\n".join(lines) + "\n", "utf-8")
    print(len(out), "pairs,", joined, "of them from a joined spelling")


if __name__ == "__main__":
    main()
