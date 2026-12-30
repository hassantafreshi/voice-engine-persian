"""Collect the Persian definitions of the words that have several pronunciations, for tools/passes/senses.py.

    python -I tools/passes/definitions.py --dicts $S/data/dicts --out definitions.jsonl [--sources wiktionary_fa]

Reads the dictionaries as the dictionary tools left them and writes one line per entry: {"word", "phones", "text",
"source"}. The output stays outside the repository; only averages of word vectors are made from it (see senses.py).
The published table uses the Persian Wiktionary alone (CC BY-SA 4.0). Moein and Dehkhoda can be added with
--sources moein,dehkhoda,wiktionary_fa for a table that stays local, like their shards of the lexicon.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

LONGEST = 400                            # characters of a definition: the head of an entry gives the sense, then come verses


def rows(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dicts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sources", default="wiktionary_fa")
    a = ap.parse_args()
    entries = {name: list(rows(a.dicts / "src" / f"{name}.jsonl")) if name in a.sources.split(",") else [] for name in ("moein", "dehkhoda", "wiktionary_fa")}
    sounds: dict[str, set[str]] = defaultdict(set)
    for es in entries.values():
        for e in es:
            sounds[e["word"]].add(e["ph"])
    wanted = {w for w, s in sounds.items() if len(s) > 1}                 # of the big dictionaries only what is ambiguous
    out = []
    # Moein: "word (vowels) [origin] (class) definition"; an entry is found by its word and its vowels
    raw: dict[tuple[str, str], str] = {}
    for e in rows(a.dicts / "raw" / "moein-maani.jsonl") if entries["moein"] else ():
        m = re.match(r"([^(]+?)\s*\(([^)]*)\)\s*(.*)", e["line"])
        if m and m[1] in wanted:
            raw.setdefault((m[1], re.sub(r"\s", "", m[2])), m[3])
    for e in entries["moein"]:
        text = raw.get((e["word"], re.sub(r"\s", "", e["rom"] or "")))
        if text:
            out.append((e, text))
    ids = {e["group"].split(":")[1]: e for e in entries["dehkhoda"] if e["word"] in wanted}
    with (a.dicts / "raw" / "farnet-dehkhoda.csv").open(encoding="utf-8") as f:
        for line in f if ids else ():
            i, _, rest = line.partition("\t")
            if i in ids and rest.startswith(ids[i]["word"] + "\t"):
                text = re.sub(r"^[^)]*?\](\(\d\))?", "", rest.split("\t", 2)[2])
                if "(اِخ)" not in text[:40]:                                 # persons and places say little about a sense
                    out.append((ids[i], text))
    out += [(e, e["gloss"]) for e in entries["wiktionary_fa"] if e["gloss"]]
    seen = set()
    with a.out.open("w", encoding="utf-8") as f:
        for e, text in out:
            key = (e["word"], e["ph"], text[:60])
            if key not in seen:
                seen.add(key)
                f.write(json.dumps({"word": e["word"], "phones": e["ph"], "text": text[:LONGEST], "source": e["source"]}, ensure_ascii=False) + "\n")
    print(len(seen), "definitions of", len({w for w, _, _ in seen}), "words")


if __name__ == "__main__":
    main()
