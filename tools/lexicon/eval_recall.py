"""Candidate recall: is the right reading among those the lexicon returns, and how high does its prior put it?

    python tools/lexicon/eval_recall.py --challenge handwritten_homographs.tsv [--sentencebench SentenceBench.csv]
                                        [--kaamel KaamelDict.csv] [--homorich homorich.pkl] [--ablate] [--misses]

Measuring only. SentenceBench and KaamelDict are GPL: nothing they contain is written anywhere or used to build.
A gold reading may be the stem of the inflected word (برم: bar), so it is compared as a prefix, and the longest
of the listed variants that fits is the one the reading counts for.
"""
from __future__ import annotations

import argparse
import ast
import csv
import math
import pickle
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).resolve().parent)]
from convert import corpus_reading

from pve.lexicon import SHARDS, Lexicon
from pve.lexicon.pool import loose, strict
from pve.lexicon.spelling import ZWNJ, fold

Item = tuple[str, str, str, tuple[str, ...]]          # sentence, word in it, gold, variants
_PUNCT = re.compile(rf"[^\w{ZWNJ}\s]|_")


def key(phones: str) -> str:
    return loose(phones).replace("ow", "o")


def find(sentence: str, target: str) -> str | None:
    """The word of the sentence that the item is about: the target itself, or a form of it."""
    words = [fold(w) for w in _PUNCT.sub(" ", sentence).split()]
    t = fold(target)
    bare = t.replace(ZWNJ, "")
    for test in (lambda w: w == t, lambda w: w.replace(ZWNJ, "") == bare, lambda w: w.replace(ZWNJ, "").startswith(bare),
                 lambda w: bare in w.replace(ZWNJ, "")):
        for w in words:
            if test(w):
                return w
    return None


def challenge(path: Path) -> list[Item]:
    out = []
    for line in path.read_text("utf-8").splitlines():
        if line and line[0] != "#":
            sentence, target, gold, variants = line.split("\t")[:4]
            out.append((sentence, target, gold, tuple(v.strip() for v in variants.split(","))))
    return out


def sentencebench(path: Path) -> list[Item]:
    rows = [r for r in csv.DictReader(path.open(encoding="utf-8")) if r["dataset"] == "homograph"]
    clean = lambda p: re.sub(r"[^A-Za-z?]", "", p)
    known: dict[str, set[str]] = {}
    for r in rows:
        known.setdefault(r["homograph word"], set()).update(clean(g) for g in r["pronunciation"].split(","))
    return [(r["grapheme"], r["homograph word"], r["pronunciation"], tuple(known[r["homograph word"]])) for r in rows]


def variant(phones: str, variants: tuple[str, ...], form) -> str:
    """The key of the longest listed variant that `phones` is a form of."""
    k = form(phones)
    keys = {form(v) for v in variants} - {""}
    fits = [v for v in keys if k.startswith(v)] or [v for v in keys if len(v) >= 3 and v in k]
    return max(fits, key=len, default="")


def measure(lex: Lexicon, items: list[Item], show: bool) -> dict[str, float]:
    exact = lambda p: strict(p).replace("ow", "o")
    n, hit, hit_strict, first, candidates, mass = len(items), 0, 0, 0, 0, 0.0
    for sentence, target, gold, variants in items:
        word = find(sentence, target)
        readings = lex.readings(word or target)
        golds = [re.sub(r"[^A-Za-z?]", "", g) for g in gold.split(",")]
        good = [r for r in readings if variant(r.phones, variants, key) in map(key, golds)]
        hit_strict += any(variant(r.phones, variants, exact) in map(exact, golds) for r in readings)
        candidates += len({strict(r.phones) for r in readings})
        if good:
            hit += 1
            first += good[0] is readings[0]
            mass += sum(math.exp(r.scores["lex"]) for r in good)
        elif show:
            print("   missing", target, word, gold, "has", [r.phones for r in readings][:6], "|", sentence)
    return {"hit": hit, "strict": hit_strict, "first": first, "mass": mass / n, "per": candidates / n, "n": n}


def kaamel(lex: Lexicon, path: Path, every: int, show: bool) -> None:
    """Words the hand-written file does NOT contain, so this measures dictionaries, morphology and guesser."""
    rows = []
    for r in csv.DictReader(path.open(encoding="utf-8")):
        word = fold(r["grapheme"])
        if " " not in word and word not in lex.curated:
            rows.append((word, [key("".join(p)) for p in ast.literal_eval(r["phoneme"])]))
    n = known = listed = top = 0
    for word, golds in rows[::every]:
        readings = lex.readings(word)
        if not readings:
            continue
        got = [key(r.phones) for r in readings]
        n += 1
        known += "W-GUESS" not in lex._known(word).flags
        listed += bool(set(golds) & set(got))
        top += got[0] in golds
        if show and not set(golds) & set(got) and n % 25 == 0:
            print("   ", word, golds, got[:4], readings[0].sources)
    several = [(w, g) for w, g in rows if len(set(g)) > 1][:: max(1, every // 12)]
    each = sum(k in {key(r.phones) for r in lex.readings(w)} for w, g in several for k in set(g))
    total = sum(len(set(g)) for _, g in several)
    print(f"    KaamelDict, words not written by hand (N={n}): known without guessing {known / n:.1%}, its reading listed "
          f"{listed / n:.1%}, listed first {top / n:.1%}; its words with several readings: {each}/{total} = {each / total:.1%}", flush=True)


def corpus(lex: Lexicon, path: Path, every: int, show: bool) -> None:
    """Running text of the corpus (sentences of people, not those written for a homograph). Only honest for a
    lexicon WITHOUT the cc0 shard, which was made from it. The labels are silver: a part of the misses is theirs."""
    rows = [r for r in pickle.load(path.open("rb")) if r["al"] and not r["hg"]]
    n = hit = top = guess = 0
    for r in rows[::every]:
        for w, p in zip(r["t"], r["pw"]):
            word = fold(w)
            gold = corpus_reading(word, p, None) if word else None
            if not gold:
                continue
            readings = lex.readings(word)
            got = [key(x.phones) for x in readings]
            k = key(gold.replace("+ye", ""))
            n += 1
            hit += k in got
            top += bool(got) and got[0] == k
            guess += "W-GUESS" in lex._known(word).flags
            if show and k not in got and n % 40 == 0:
                print("   ", word, gold, got[:4])
    print(f"    running text (N={n} words): reading listed {hit / n:.1%}, listed first {top / n:.1%}, guessed {guess / n:.1%}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--challenge", type=Path, required=True)
    ap.add_argument("--sentencebench", type=Path)
    ap.add_argument("--kaamel", type=Path)
    ap.add_argument("--homorich", type=Path)
    ap.add_argument("--every", type=int, default=40)
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--misses", action="store_true")
    a = ap.parse_args()
    sets = {"challenge": challenge(a.challenge)}
    if a.sentencebench:
        sets["SentenceBench homographs"] = sentencebench(a.sentencebench)
    on = [n for n, s in SHARDS.items() if s.default and (ROOT / "src/pve/data" / f"{n}.tsv").exists()]
    runs = {"all shards": on}
    if a.ablate:
        runs |= {f"without {n}": [x for x in on if x != n] for n in on}
        runs["without moein, dehkhoda"] = [x for x in on if x not in ("moein", "dehkhoda")]
        runs["CC0 and own data only"] = [x for x in on if x in ("cc0", "names")]
        runs["wiktionary only"] = ["wiktionary"]
        runs["no shard at all"] = []
    for name, shards in runs.items():
        lex = Lexicon(shards=shards)
        for title, items in sets.items():
            m = measure(lex, items, a.misses and name == "all shards")
            print(f"{name:24} {title:25} recall {m['hit']}/{m['n']} = {m['hit'] / m['n']:.1%}  (doubled consonants compared too: "
                  f"{m['strict']})  prior alone {m['first'] / m['n']:.1%}  readings/word {m['per']:.1f}", flush=True)
        if a.kaamel:
            kaamel(lex, a.kaamel, a.every, a.misses and name == "all shards")
        if a.homorich and "cc0" not in shards:
            corpus(lex, a.homorich, a.every, a.misses)


if __name__ == "__main__":
    main()
