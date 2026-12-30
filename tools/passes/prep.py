"""Turn HomoRich (CC0) into training samples for the scorers of `pve.passes.linear` and `pve.passes.collocation`.

    python tools/passes/prep.py --rows homorich.pkl --out DIR [--jobs 2]
    python tools/passes/prep.py --examples corrections/examples.jsonl --out DIR      # adds corrections to it

homorich.pkl: the rows of the data set with a fixed train/dev/test split, duplicates and everything that overlaps
SentenceBench removed (notes/tools-g2p/prep.py). The sentence is read by the engine's own front end and lexicon,
so the scorers see in training exactly what they see at run time.

The ezafe label is NOT the flag of the data set, which misses about a third of them («محیط‌های حمایتی» mohithAye is
unflagged in every part). It is derived: the phones of a word are one of its readings (no ezafe) or a reading plus
"e"/"ye" (ezafe); where flag and phones contradict each other, or both analyses fit, the token gets no label.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pickle
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

SRC = ["human", "GPT-4o", "GPTInformal", "ManaTTS", "CommonVoice"]
SPLIT = ["train", "dev", "test"]
EZAFE_ROWS = {"GPT-4o": 90_000}                 # rows of the training split used for the ezafe tagger; others: all
CAP = 900                                       # samples of one form from running text, per job


def clean(phones: str) -> str:
    """A few rows are written in another transcription."""
    return phones.replace("sh", "S").replace("gh", "q").replace("kh", "x") if "sh" in phones or "gh" in phones or "kh" in phones else phones


def gold(token, phones: str) -> tuple[int, int]:
    """(index of the sound, ezafe 1/0/-1) that the annotated phones stand for; (-1, -1) when none fits."""
    found = _gold(token, phones)
    return found if found[0] >= 0 or clean(phones) == phones else _gold(token, clean(phones))


def _gold(token, phones: str) -> tuple[int, int]:
    from pve.passes.view import sound_of
    plain = sound_of(token.sounds, phones)
    linked = next((k for tail in ("ye", "e") if phones.endswith(tail) and len(phones) > len(tail) and (k := sound_of(token.sounds, phones.removesuffix(tail))) >= 0), -1)
    if plain >= 0 and linked >= 0:
        lead = token.sounds[plain].lex - token.sounds[linked].lex
        return (plain, 0) if lead > 5 else (linked, 1) if lead < -5 else (-1, -1)
    return (plain, 0) if plain >= 0 else (linked, 1) if linked >= 0 else (-1, -1)


class Samples:
    """What one job writes. `w` is the weight of an example; a row of the corpus weighs 1."""

    def __init__(self):
        self.sigs: dict[tuple, int] = {}
        self.E: dict[str, list] = {k: [] for k in ("feat", "y", "src", "split", "w")}
        self.H: dict[str, list] = {k: [] for k in ("gram", "ng", "word", "nw", "sig", "gold", "kind", "src", "split", "row", "tok", "w")}

    def reading(self, v, i: int, gold: int, kind: int, src: int, split: int, row: int, tok: int, w: float = 1.0) -> None:
        from pve.passes import linear as L
        from pve.passes.view import person_of
        t, H = v.tokens[i], self.H
        gram, word = L.hashes(L.grammar_context(v, i)), L.hashes(L.word_context(v, i))
        rs = t.word.readings
        key = (t.form, t.stem, tuple((s.key, round(s.lex, 2), tuple(
            (tuple(L.attributes(rs[j])), rs[j].lemma, person_of(rs[j]), round(rs[j].scores.get("lex", 0.0), 2)) for j in s.readings)) for s in t.sounds))
        H["gram"].append(gram.astype(np.uint32)); H["ng"].append(len(gram))
        H["word"].append(word.astype(np.uint32)); H["nw"].append(len(word))
        for k, x in (("sig", self.sigs.setdefault(key, len(self.sigs))), ("gold", gold), ("kind", kind), ("src", src), ("split", split), ("row", row), ("tok", tok), ("w", w)):
            H[k].append(x)

    def ezafe(self, v, i: int, y: int, src: int, split: int, w: float = 1.0) -> None:
        from pve.passes import linear as L
        self.E["feat"].append(L.hashes(L.ezafe_context(v, i)).astype(np.uint32))
        for k, x in (("y", y), ("src", src), ("split", split), ("w", w)):
            self.E[k].append(x)

    def save(self, out: Path, n: int, bow: list) -> None:
        E, H = self.E, self.H
        if E["y"]:
            np.save(out / f"ez_feat_{n}.npy", np.stack(E["feat"]))
            np.savez(out / f"ez_{n}.npz", y=np.array(E["y"], np.int8), src=np.array(E["src"], np.int8), split=np.array(E["split"], np.int8), w=np.array(E["w"], np.float32))
        if H["gold"]:
            np.savez(out / f"ho_{n}.npz", gram=np.concatenate(H["gram"]), word=np.concatenate(H["word"]), w=np.array(H["w"], np.float32),
                     **{k: np.array(H[k], np.int32) for k in ("ng", "nw", "sig", "gold", "kind", "src", "split", "row", "tok")})
            pickle.dump(list(self.sigs), open(out / f"sig_{n}.pkl", "wb"))
            pickle.dump(bow, open(out / f"bow_{n}.pkl", "wb"))


def work(job: tuple[int, list[dict], str, str]) -> dict:
    n, rows, out, src = job
    sys.path.insert(0, src)
    from public import public_lexicon
    from pve.passes.view import View
    from pve.text import parse

    lex = public_lexicon()
    seen: Counter = Counter()
    S = Samples()
    stat: Counter = Counter()
    bow: list[tuple[int, int, list[str]]] = []
    for r in rows:
        try:
            u = lex.annotate(parse(r["g"]))
        except Exception as e:                                            # noqa: BLE001  report and go on
            stat["error " + type(e).__name__] += 1
            continue
        views = [View(s) for s in u.sentences]
        toks = [(v, i) for v in views for i in range(len(v))]
        src_i, split_i = SRC.index(r["src"]), SPLIT.index(r["split"])
        bow.append((r["id"], split_i, [v.tokens[i].stem for v, i in toks]))
        aligned = len(toks) == len(r["pw"])
        stat["aligned" if aligned else "unaligned"] += 1
        flags = r["mw"] if r["mw"] and len(r["mw"]) == len(toks) else None
        labels = [gold(v.tokens[i], p) for (v, i), p in zip(toks, r["pw"])] if aligned else []
        target = -1
        if r["hg"] and r["hp"]:
            target = find(toks, r["hg"], r["hp"], r["pw"] if aligned else None)
        for k, (v, i) in enumerate(toks):
            t = v.tokens[i]
            g, ez = labels[k] if aligned else (-1, -1)
            kind = 0
            if k == target:
                g2 = curated(t, r["hp"])
                if g2 >= 0 and (g < 0 or g == g2):
                    g, kind = g2, 1
            if t.ambiguous and g >= 0:
                lx = [s.lex for s in t.sounds]
                rival = max(x for j, x in enumerate(lx) if j != g)
                if kind == 1 or (rival > -6.2 and (split_i or seen[t.form] < CAP)):
                    seen[t.form] += kind == 0
                    S.reading(v, i, g, kind, src_i, split_i, r["id"], k)
            if aligned and ez >= 0 and t.word.ezafe_hard is None and r["ez"]:
                if flags and flags[k].endswith("1") and ez == 0:
                    stat["flag without phones"] += 1
                    continue
                stat["ezafe" if ez else "no ezafe"] += 1
                stat["ezafe without flag"] += bool(ez and flags and not flags[k].endswith("1"))
                S.ezafe(v, i, ez, src_i, split_i)
            stat["token"] += aligned
            stat["token without gold"] += aligned and g < 0
    S.save(Path(out), n, bow)
    return dict(stat)


def examples(path: Path, out: Path, repeat: float) -> None:
    """Corrections of people and labels from speech (pve.calibrate) as weighted samples of the training split."""
    from public import public_lexicon
    from pve.passes.view import View, sound_of
    from pve.text import parse
    lex, S, bow, lost = public_lexicon(), Samples(), [], 0
    for n, line in enumerate(x for x in path.read_text("utf-8").splitlines() if x.strip()):
        e = json.loads(line)
        views = [View(s) for s in lex.annotate(parse(e["text"])).sentences]
        toks = [(v, i) for v in views for i in range(len(v))]
        row = 10_000_000 + n
        bow.append((row, 0, [v.tokens[i].stem for v, i in toks]))
        v, i = toks[e["word"]]
        w = float(e.get("weight", 1.0)) * repeat
        g = sound_of(v.tokens[i].sounds, e["reading"])
        if g >= 0 and v.tokens[i].ambiguous:
            S.reading(v, i, g, 1, 0, 0, row, e["word"], w)
        lost += g < 0
        if e.get("ezafe") is not None:
            S.ezafe(v, i, int(e["ezafe"]), 0, 0, w)
    S.save(out, 1000, bow)
    print(len(bow), "examples,", lost, "with a reading the lexicon does not have")


def curated(t, hp: str) -> int:
    """The sound of word t that contains the annotated homograph: itself, with its ezafe, or in an inflected form."""
    from pve.passes.view import loose, sound_of
    k, _ = gold(t, hp)
    if k >= 0 or (k := sound_of(t.sounds, clean(hp))) >= 0:
        return k
    p = loose(clean(hp))
    keys = [loose(s.key) for s in t.sounds]
    for fit in ([j for j, k in enumerate(keys) if k.startswith(p)], [j for j, k in enumerate(keys) if len(p) > 2 and k.endswith(p)]):
        if fit:
            return fit[0]
    return -1


def find(toks, hg: str, hp: str, pw) -> int:
    bare = hg.replace("\u200c", "")
    forms = [v.tokens[i].form.replace("\u200c", "") for v, i in toks]
    for test in (lambda w: w == bare, lambda w: w.startswith(bare), lambda w: len(bare) > 2 and w.endswith(bare)):
        hits = [k for k, w in enumerate(forms) if test(w)]
        if hits:
            if pw is not None and len(hits) > 1:
                hits = [k for k in hits if pw[k].startswith(hp)] or hits
            return hits[0]
    return -1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path)
    ap.add_argument("--examples", type=Path, help="examples.jsonl of pve.calibrate")
    ap.add_argument("--repeat", type=float, default=20.0, help="how many rows of the corpus a correction by a person is worth")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--src", default=str(Path(__file__).resolve().parents[2] / "src"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.examples:
        sys.path.insert(0, a.src)
        examples(a.examples, a.out, a.repeat)
    if not a.rows:
        return
    rows = pickle.load(a.rows.open("rb"))
    left = Counter(EZAFE_ROWS)
    for i, r in enumerate(rows):
        r["id"] = i
        r["ez"] = r["split"] != "train" or r["src"] not in EZAFE_ROWS or left[r["src"]] > 0
        if r["split"] == "train" and r["src"] in left:
            left[r["src"]] -= 1
    random.Random(7).shuffle(rows)
    if a.limit:
        rows = rows[: a.limit]
    size = 22_000
    jobs = [(n, rows[k : k + size], str(a.out), a.src) for n, k in enumerate(range(0, len(rows), size))]
    del rows
    total: Counter = Counter()
    with mp.get_context("spawn").Pool(a.jobs, maxtasksperchild=4) as pool:
        for n, stat in enumerate(pool.imap_unordered(work, jobs)):
            total.update(stat)
            print(n + 1, "/", len(jobs), dict(total), flush=True)


if __name__ == "__main__":
    main()
