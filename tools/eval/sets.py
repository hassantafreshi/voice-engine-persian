"""The frozen test sets and the development sets, and how an answer is judged. Read-only; nothing is copied.

challenge        $S/data/challenge/handwritten_homographs.tsv      234 sentences, one target word each
sentencebench    $S/data/sentencebench/SentenceBench.csv           400 sentences (GPL: read here, never stored in the repo)
homorich test    $S/data/work/homorich.pkl, split "test"           human-written homograph sentences, and running text
golden           tests/golden/*.tsv                                development set of this project, whole sentences
"""
from __future__ import annotations

import csv
import json
import math
import os
import pickle
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ZW = "\u200c"
_MARKS = re.compile("[\u064b-\u0652\u0670\u0640]")
_PUNCT = re.compile(r"[^\w\u200c\s]|_")
CONTROL = {"دولت", "شیر", "نکرد", "نم", "پسرم", "بخش", "ببخش", "شکست", "سطح", "چرم", "پل", "اهل", "شرجی", "رشد", "عضو", "تقدم", "برد", "کنم"}
VERBS = {"مردم", "برم", "بکنم", "ببر", "کند", "کشت", "مرد"}
NAMES = {"عمر", "معین", "قطر", "ملک", "کرد", "ترک", "محرم"}


def scratch() -> Path:
    """The directory with the data sets, which are not in the repository: $PVE_SCRATCH."""
    where = os.environ.get("PVE_SCRATCH", "")
    if not (Path(where) / "data").is_dir() or not where:
        raise SystemExit("Set PVE_SCRATCH to the directory that holds data/work, data/challenge and data/sentencebench "
                         f"(now: {where or 'not set'}).")
    return Path(where)


# ------------------------------------------------------------------------------ text and phones, as the baselines did it
def norm(t: str) -> str:
    t = str(t).translate(str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه", "أ": "ا", "إ": "ا", "ؤ": "و", "\u200f": "", "\u200e": "", "\u00ad": ""}))
    t = _PUNCT.sub(" ", _MARKS.sub("", t))
    t = re.sub(ZW + "+", ZW, t)
    return " ".join(re.sub(r"\s*\u200c\s+|\s+\u200c\s*", " ", t).split())


def flat(p: str) -> str:
    return " ".join(re.sub(r"[^A-Za-z? ]", " ", str(p).replace("-", "")).split())


def canon(p: str) -> str:
    """Free variation folded: glottal stop, doubling, ow/o, ei/ey, iy before a vowel."""
    p = re.sub(r"(.)\1", r"\1", p.replace("?", "").replace("ow", "o").replace("ei", "ey"))
    return re.sub(r"iy(?=[aAeiou])", "i", p)


def edit(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


Said = list[tuple[str, bool]]                    # (phones with ezafe, has an ezafe) per word of norm(text)


def parse_repr1(o: str) -> Said:
    """"qadr-e to rA" as written by SentenceBench and by the baseline systems."""
    out = []
    for w in o.split():
        f = flat(w).replace(" ", "")
        if f:
            out.append((f, bool(re.search(r"-y?e$", w))))
    return out


def same_length(tokens: list[str], ws: Said) -> Said | None:
    """The baselines' alignment: equal counts, or «و» merged into the word before it."""
    if len(tokens) == len(ws):
        return ws
    out: Said = []
    j = 0
    for i, w in enumerate(tokens):
        if w == "و" and out and out[-1][0].endswith("o") and len(tokens) - i > len(ws) - j:
            out.append(("o", False))
            continue
        if j == len(ws):
            return None
        out.append(ws[j])
        j += 1
    return out if j == len(ws) else None


def variant(word: str, vs: list[str], form=lambda p: p) -> str | None:
    keys = {form(v): v for v in vs if form(v)}
    w = form(word)
    fit = [k for k in keys if w.startswith(k)] or [k for k in keys if len(k) >= 4 and k in w]
    return keys[max(fit, key=len)] if fit else None


def judge(word: str, vs: list[str], golds: list[str], doubling: bool = True) -> bool:
    """Is the spoken word one of the gold readings? Doubling counts only when the variants differ in it, and not at all
    where it makes no other word (`doubling`: «حل» hal, hall). An ezafe inside the label («فن» fanne) does not count."""
    if any(canon(g) == canon(word) + "e" for g in golds):
        return True
    fold = lambda p: p.replace("?", "").replace("ow", "o")
    v = variant(word, vs, fold) if doubling and len({canon(x) for x in vs}) < len({fold(x) for x in vs}) else None
    if v is not None:
        return fold(v) in {fold(g) for g in golds}
    v = variant(word, vs, canon)
    return v is not None and canon(v) in {canon(g) for g in golds}


def find(tokens: list[str], target: str) -> int | None:
    k = norm(target).replace(ZW, "")
    forms = [w.replace(ZW, "") for w in tokens]
    for test in (lambda w: w == k, lambda w: w.startswith(k), lambda w: k in w):
        for i, w in enumerate(forms):
            if test(w):
                return i
    return None


# ------------------------------------------------------------------------------ sets
@dataclass(slots=True)
class Item:
    text: str
    target: str
    golds: list[str]
    variants: list[str]
    kind: str = ""


def homorich_rows(split: str) -> list[dict]:
    mid = scratch() / "work" / "mid"
    cache = mid / f"rows_{split}.pkl"
    if not cache.exists():
        rows = pickle.loads((scratch() / "data/work/homorich.pkl").read_bytes())
        mid.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps([r for r in rows if r["split"] == split]))
        (mid / "hr_words.json").write_text(json.dumps(_variants(rows), ensure_ascii=False), "utf-8")
    return pickle.loads(cache.read_bytes())


@lru_cache(maxsize=1)
def vocabulary():
    """The compounds of the training rows (tools/passes/prep.py)."""
    import prep
    return prep.vocabulary(pickle.loads((scratch() / "data/work/homorich.pkl").read_bytes()))


def _variants(rows: list[dict]) -> dict[str, list[str]]:
    n: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r["hg"] and r["hp"] and r["split"] == "train":
            n[r["hg"]][r["hp"]] += 1
    return {w: [v for v, k in sorted(c.items(), key=lambda x: -x[1]) if k >= 8] for w, c in n.items()}


def known_words() -> dict[str, list[str]]:
    p = scratch() / "work/mid/hr_words.json"
    if not p.exists():
        homorich_rows("test")
    return json.loads(p.read_text("utf-8"))


def challenge() -> list[Item]:
    seen = known_words()
    out = []
    for line in (scratch() / "data/challenge/handwritten_homographs.tsv").read_text("utf-8").splitlines():
        if not line or line[0] == "#":
            continue
        s, target, gold, vs = line.split("\t")[:4]
        v = [x.strip() for x in vs.split(",")]
        kind = "control" if len(v) < 2 or (len(v) == 2 and target in CONTROL) else "seen" if norm(target) in seen else "unseen"
        out.append(Item(s, target, [gold], v, kind))
    return out


def sentencebench() -> tuple[list[dict], list[Item]]:
    rows = list(csv.DictReader((scratch() / "data/sentencebench/SentenceBench.csv").open(encoding="utf-8")))
    seen = known_words()
    vs: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r["dataset"] == "homograph":
            vs[norm(r["homograph word"])].update(flat(g) for g in r["pronunciation"].split(","))
    items = [Item(r["grapheme"], r["homograph word"], [flat(g) for g in r["pronunciation"].split(",")],
                  sorted(vs[norm(r["homograph word"])] | set(seen.get(norm(r["homograph word"]), []))), "sb") for r in rows if r["dataset"] == "homograph"]
    return rows, items


@lru_cache(maxsize=1)
def corrections() -> dict[tuple[str, str], str | None]:
    """(sentence, spelling) -> the right phones, None where the sentence cannot decide: the wrong labels of the training
    and development rows that were found by rule (data/work/label_fixes.jsonl). The test rows are as they were."""
    path = scratch() / "data/work/label_fixes.jsonl"
    lines = path.read_text("utf-8").splitlines() if path.exists() else []
    return {(e["text"].strip(), norm(e["spelling"])): e["new"] for e in map(json.loads, lines)}


def corrected(text: str, target: str, label: str) -> str | None:
    """The label of the word after the corrections; None: nobody can say from this sentence."""
    return corrections().get((text.strip(), norm(target)), label)


def homorich_items(split: str, src: str = "human") -> list[Item]:
    seen = known_words()
    out = []
    for r in homorich_rows(split):
        if r["src"] == src and r["hg"] and r["hp"] and len(seen.get(r["hg"], [])) > 1 and r["hp"] in seen[r["hg"]]:
            label = corrected(r["g"], r["hg"], r["hp"])
            if label is not None:
                out.append(Item(r["g"], r["hg"], [label], sorted({*seen[r["hg"]], label}), src))
    return out


@dataclass(slots=True)
class Golden:
    text: str
    phones: list[str]                 # one per spoken word, without ezafe; "a|b": both are right
    ezafe: list[bool | None]          # None: both are right, written «maryam-e?»
    topic: str
    where: str


def golden(pattern: str = "*.tsv") -> list[Golden]:
    out = []
    for p in sorted((ROOT / "tests/golden").glob(pattern)):
        for n, line in enumerate(p.read_text("utf-8").splitlines(), 1):
            if not line or line[0] == "#":
                continue
            f = line.split("\t")
            ws = f[1].split()
            ez = [None if w.endswith("?") else bool(re.search(r"-y?e$", w)) for w in ws]
            out.append(Golden(f[0], [re.sub(r"-y?e\??$", "", w) for w in ws], ez, f[2] if len(f) > 2 else "", f"{p.name}:{n}"))
    return out


# ------------------------------------------------------------------------------ statistics
def interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval, 95%."""
    if not n:
        return 0.0, 1.0
    p = k / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / (1 + z * z / n), (c + h) / (1 + z * z / n)


def rate(k: int, n: int) -> str:
    lo, hi = interval(k, n)
    return f"{100 * k / max(1, n):.1f}% ({k}/{n}) [{100 * lo:.1f}, {100 * hi:.1f}]"
