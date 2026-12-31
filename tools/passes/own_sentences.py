"""This project's own labelled sentences: a few for each reading of the words that HomoRich does not cover.

    $PVE_SCRATCH/data/own/senses/sentences_w*.jsonl     {"word", "phones", "text", "ezafe", maybe "occurrence"}
    $PVE_SCRATCH/data/own/train2/sentences_t*.jsonl     the same
    $PVE_SCRATCH/data/own/train3/final_*.jsonl          the same; the first two files are the verbs with two tenses
    $PVE_SCRATCH/data/own/train4/final_*.jsonl          the same: small words of speech, most of them «تو» and «رو»
    $PVE_SCRATCH/data/own/own_homographs_[12].tsv       sentence, word, phones; the last one of a reading is a test item

A sentence is left out when it shares five words in a row (a shorter one: all its words) with a sentence of a
development, test or golden set, and when two labels for the same place contradict each other.

Every sentence belongs to one of five folds. Fold 4 is held out: `run.py` reports it, and nothing is trained on it,
neither these scorers nor the structural model that reads their output. Settings are chosen on fold 3. The fold comes
from a hash of the text, and a near copy goes where the first of its kind went, so new files move no sentence. For the
verbs with two tenses a sentence of the same pattern (`frame`) counts as a near copy: the tense is learned from it. The
folds are written to data/own/folds.json as {text: fold}; once a sentence stands there it keeps its fold. A sentence
that is not listed was left out and is not to be used.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/eval")]
import numpy as np
import scipy.sparse as sp
import sets as T

FOLDS = 5
ROW = 30_000_000                                 # row numbers of these sentences in the samples: ROW + 10 n + fold
RUN = 5
TENSES = ("train3/final_0", "train3/final_1")
ALIKE = 0.6                                      # share of common words that makes two sentences near copies


def runs(text: str) -> set[str]:
    ws = T.norm(text).replace(T.ZW, " ").split()
    return {" ".join(ws[k : k + RUN]) for k in range(max(1, len(ws) - RUN + 1))}


def _tsv(path: Path) -> list[dict]:
    out = [line.split("\t") for line in path.read_text("utf-8").splitlines() if line.strip() and not line.startswith("#")]
    return [{"text": x[0], "word": x[1], "phones": x[2]} for x in out]


def _split_tsv(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """(training sentences, test items: the last of each reading)."""
    last = {(r["word"], r["phones"]): k for k, r in enumerate(rows)}
    held = set(last.values())
    return [r for k, r in enumerate(rows) if k not in held], [rows[k] for k in sorted(held)]


def closed(folder: Path) -> set[str]:
    """The runs of words of every sentence that something is measured on."""
    texts = [r["g"] for split in ("dev", "test") for r in T.homorich_rows(split)]
    texts += [g.text for g in T.golden()] + [i.text for i in T.challenge()] + [i.text for i in T.sentencebench()[1]]
    for name in ("own_homographs_1.tsv", "own_homographs_2.tsv"):
        if (folder / name).exists():
            texts += [r["text"] for r in _split_tsv(_tsv(folder / name))[1]]
    if (folder / "own_homographs_z.tsv").exists():
        texts += [r["text"] for r in _tsv(folder / "own_homographs_z.tsv")]
    return set().union(*map(runs, texts))


def near_copies(texts: list[str]) -> list[list[int]]:
    """For each text the ones before it that are nearly the same: most words in common, or five in a row."""
    bags = [set(T.norm(t).replace(T.ZW, " ").split()) for t in texts]
    column = {w: k for k, w in enumerate(sorted(set().union(*bags)))} if bags else {}
    cells = [(n, column[w]) for n, bag in enumerate(bags) for w in bag]
    x = sp.csr_matrix((np.ones(len(cells), np.int32), tuple(zip(*cells)) if cells else ((), ())), shape=(len(texts), max(1, len(column))))
    pairs = sp.tril(x @ x.T, -1).tocoo()
    size = np.array([len(b) for b in bags])
    same = pairs.data >= ALIKE * (size[pairs.row] + size[pairs.col] - pairs.data)
    out: list[set[int]] = [set() for _ in texts]
    for i, j in zip(pairs.row[same].tolist(), pairs.col[same].tolist()):
        out[i].add(j)
    first: dict[str, list[int]] = defaultdict(list)
    for n, t in enumerate(texts):
        for r in runs(t):
            if r.count(" ") == RUN - 1:
                out[n].update(first[r])
                first[r].append(n)
    return [sorted(o) for o in out]


@lru_cache(maxsize=1)
def _time_words() -> frozenset[str]:
    names = ("clause", "time", "then", "when", "modal", "past_time", "present_time", "occasion", "daypart")
    lines = (ROOT / "src/pve/data/grammar.tsv").read_text("utf-8").splitlines()
    words = {w for line in lines if line.partition("\t")[0] in names for w in line.partition("\t")[2].split()}
    return frozenset(words | {"آن", "این", "هر", "و", "داشت", "دارد", "داشتم", "دارم", "داشتند", "دارند", "بود", "است"})


def frame(text: str, word: str) -> str:
    """The pattern of a sentence about a verb with two tenses: the words in it that tell the time or join clauses, and
    where among them the verb stands (_)."""
    return " ".join("_" if w == T.norm(word) else w for w in T.norm(text).split() if w == T.norm(word) or w in _time_words())


def deal(texts: list[str], known: dict[str, int], frames: dict[str, str] | None = None) -> list[int]:
    """The fold of each text, -1 for one that is a near copy of sentences in two different folds. `frames`: the pattern of
    some texts; those of one pattern stay together."""
    fold: list[int] = []
    order = sorted(range(len(texts)), key=lambda n: texts[n] not in known)       # those with a fold first
    copies = near_copies([texts[n] for n in order])
    first: dict[str, int] = {}
    for at, n in enumerate(order):
        pattern = (frames or {}).get(texts[n])
        if pattern is not None and first.setdefault(pattern, at) != at:
            copies[at].append(first[pattern])
    for n, near in zip(order, copies):
        t = texts[n]
        theirs = {fold[j] for j in near} - {-1}
        if t in known:
            fold.append(known[t])
        elif len(theirs) > 1:
            fold.append(-1)
        else:
            fold.append(theirs.pop() if theirs else int(hashlib.sha1(T.norm(t).encode()).hexdigest(), 16) % FOLDS)
    out = [0] * len(texts)
    for n, f in zip(order, fold):
        out[n] = f
    return out


def choose(rows: list[dict], shut: set[str], known: dict[str, int]) -> tuple[list[dict], Counter]:
    """The usable sentences, each with its "fold"."""
    stat: Counter = Counter(read=len(rows))
    said: dict[tuple, set[str]] = defaultdict(set)
    place = lambda r: (T.norm(r["text"]), T.norm(r["word"]), int(r.get("occurrence") or 1))
    for r in rows:
        said[place(r)].add(r["phones"])
    seen: set[tuple] = set()
    good = []
    for r in rows:
        p = place(r)
        why = "twice" if p in seen else "contradiction" if len(said[p]) > 1 else "in a closed set" if runs(r["text"]) & shut else ""
        seen.add(p)
        if why:
            stat[why] += 1
        else:
            good.append(r | {"occurrence": p[2]})
    texts = list(dict.fromkeys(r["text"] for r in good))
    fold = dict(zip(texts, deal(texts, known, {r["text"]: r["frame"] for r in good if "frame" in r})))
    out = [r | {"fold": fold[r["text"]]} for r in good if fold[r["text"]] >= 0]
    stat["near copy of two folds"] = len(good) - len(out)
    stat["used"] = len(out)
    return out, stat


@lru_cache(maxsize=1)
def load() -> tuple[list[dict], Counter]:
    folder = T.scratch() / "data/own"
    rows: list[dict] = []
    for name in ("own_homographs_1.tsv", "own_homographs_2.tsv"):
        if (folder / name).exists():
            rows += _split_tsv(_tsv(folder / name))[0]
    for path in [*sorted(folder.glob("senses/sentences_w*.jsonl")), *sorted(folder.glob("train2/sentences_t*.jsonl")), *sorted(folder.glob("train3/final_*.jsonl")), *sorted(folder.glob("train4/final_*.jsonl"))]:
        for n, line in enumerate(path.read_text("utf-8").splitlines(), 1):
            if line.strip():
                try:
                    r = json.loads(line)
                    rows.append({k: r[k] for k in ("text", "word", "phones")} | {k: r[k] for k in ("ezafe", "occurrence") if k in r} | {"file": f"{path.parent.name}/{path.stem}"})
                    if rows[-1]["file"] in TENSES:
                        rows[-1]["frame"] = frame(r["text"], r["word"])
                except (ValueError, KeyError) as e:
                    raise SystemExit(f"{path}, line {n}: {e!r}") from e
    path = folder / "folds.json"
    known = json.loads(path.read_text("utf-8")) if path.exists() else {}
    out, stat = choose(rows, closed(folder), known)
    listed = {r["text"]: r["fold"] for r in out}
    if listed != known:
        new = path.with_suffix(".tmp")
        new.write_text(json.dumps(listed, ensure_ascii=False, indent=0), "utf-8")
        new.replace(path)
    return out, stat


def folds(names: str) -> list[int]:
    return [int(x) for x in names.split(",") if x]


def locate(tokens: list, r: dict) -> int:
    """Which of the tokens is the labelled word; -1 when the front end cuts the sentence differently."""
    want = T.norm(r["word"]).replace(T.ZW, "")
    hits = [k for k, t in enumerate(tokens) if want in (T.norm(t.form).replace(T.ZW, ""), T.norm(t.word.text).replace(T.ZW, ""))]
    n = r["occurrence"]
    return hits[n - 1] if len(hits) >= n else -1


if __name__ == "__main__":
    rows, stat = load()
    print(dict(stat), len({r["word"] for r in rows}), "words", Counter(r["fold"] for r in rows))
