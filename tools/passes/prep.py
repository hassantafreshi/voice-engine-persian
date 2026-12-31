"""Turn HomoRich (CC0) into training samples for the scorers of `pve.passes.linear` and `pve.passes.collocation`.

    python tools/passes/prep.py --rows homorich.pkl --out DIR [--jobs 2]
    python tools/passes/prep.py --examples corrections/examples.jsonl --out DIR      # adds corrections to it
    python tools/passes/prep.py --own --out DIR                                      # adds the project's own sentences

homorich.pkl: the rows of the data set with a fixed train/dev/test split, duplicates and everything that overlaps
SentenceBench removed (notes/tools-g2p/prep.py). The sentence is read by the engine's own front end and lexicon,
so the scorers see in training exactly what they see at run time.

The ezafe label is NOT the flag of the data set, which misses about a third of them («محیط‌های حمایتی» mohithAye is
unflagged in every part). It is derived: the phones of a word are one of its readings (no ezafe) or a reading plus
"e"/"ye" (ezafe); where flag and phones contradict each other, or both analyses fit, the token gets no label.

Many people write a compound with a space («کشتی گیر», «آهنگ ساز») that the data set writes with a half-space. Every
sentence with such a compound is therefore read a second time with the parts written apart (source "apart"); the
phones of the compound say whether there is an ezafe between them (koStigir: no; taxtexAb: yes).

Labels that the annotating machine gave without looking at the sentence are repaired first, and some sentences are read
again in spoken spelling (source "spoken"): see repair.py.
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
from typing import NamedTuple

import numpy as np

SRC = ["human", "GPT-4o", "GPTInformal", "ManaTTS", "CommonVoice", "apart", "own", "spoken"]
SPLIT = ["train", "dev", "test"]
EZAFE_ROWS = {"GPT-4o": 90_000}                 # rows of the training split used for the ezafe tagger; others: all
ENDINGS = frozenset(["ها", "هاش", "هام", "هات", "هاشان", "هاشون", "هاتون", "هامون", "هاییست", "هاییه", "ترها", "های", "هایی", "هایم", "هایت", "هایش", "هایمان", "هایتان", "هایشان", "ای", "ام", "ات", "اش", "ایم", "اید", "اند", "تر", "ترین", "مان", "تان", "شان", "ی", "م", "ت", "ش", "ست"])
APART = 20_000_000                              # row numbers of the sentences written apart
SPOKEN = 25_000_000                             # row numbers of the sentences in spoken spelling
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
            (out / f"sig_{n}.pkl").write_bytes(pickle.dumps(list(self.sigs)))
            (out / f"bow_{n}.pkl").write_bytes(pickle.dumps(bow))


def between(a, b, phones: str) -> int:
    """Is there an ezafe between the parts a and b of a compound said like this? 1, 0, or -1 when neither fits."""
    from pve.passes.view import loose
    whole = {loose(p) for p in (phones, phones.removesuffix("ye"), phones.removesuffix("e"))}
    pairs = [(x.phones, y.phones) for x in a.word.live for y in b.word.live]
    if any(loose(x + y) in whole for x, y in pairs):
        return 0
    return 1 if any(loose(x + link + y) in whole for x, y in pairs for link in ("e", "ye")) else -1


class Vocabulary(NamedTuple):
    """What tells a compound from two words with an ezafe that were joined by a half-space."""
    words: frozenset[str]
    linked: frozenset[str]                       # "نقل قول": written with a space the pair is said with an ezafe
    heads: frozenset[str]                        # «قابل»: so are most pairs that begin with this word

    def is_compound(self, parts: list[str]) -> bool:
        """Two words joined by a half-space; not a word and its ending, and no ezafe between them."""
        return (len(parts) > 1 and parts[0] in self.words and parts[1] in self.words and parts[1] not in ENDINGS
                and parts[0] not in ("می", "نمی") and parts[0] not in self.heads and f"{parts[0]} {parts[1]}" not in self.linked)


def vocabulary(rows: list[dict]) -> Vocabulary:
    """From the training rows. HomoRich says «قابل‌توجه» without an ezafe and «قابل توجه» with one: the second is heard."""
    train = [r for r in rows if r["split"] == "train"]
    count = Counter(w for r in train for w in r["t"])
    words = {w for w, n in count.items() if n >= 5 and "\u200c" not in w}
    partners: dict[tuple[int, str], set[str]] = {}                 # «آموز» is no word, but the second part of many
    for w in count:
        p = w.split("\u200c")
        if len(p) == 2 and min(map(len, p)) > 1 and p[1] not in ENDINGS and p[0] not in ("می", "نمی"):
            partners.setdefault((0, p[0]), set()).add(p[1])
            partners.setdefault((1, p[1]), set()).add(p[0])
    words = frozenset(words | {part for (_, part), others in partners.items() if len(others & words) >= 3})
    joined = {tuple(p[:2]) for w in count if len(p := w.split("\u200c")) > 1 and p[0] in words and p[1] in words and p[1] not in ENDINGS}
    apart: dict[tuple[str, str], list[int]] = {}
    for r in train:
        if not r["al"] or len(r["t"]) != len(r["pw"]):
            continue
        flags = r["mw"] if r["mw"] and len(r["mw"]) == len(r["pw"]) else [""] * len(r["pw"])
        for x, y, p, f in zip(r["t"], r["t"][1:], r["pw"], flags):
            if (x, y) in joined:
                apart.setdefault((x, y), []).append(f.endswith("1") or p.endswith("e") and not x.endswith("ه"))
    link = {pair: sum(v) / len(v) for pair, v in apart.items()}
    by_head: dict[str, list[float]] = {}
    for (x, _), p in link.items():
        by_head.setdefault(x, []).append(p)
    return Vocabulary(words, frozenset(f"{x} {y}" for (x, y), p in link.items() if p > 0.3),
                      frozenset(x for x, ps in by_head.items() if len(ps) >= 3 and sum(p > 0.3 for p in ps) > 0.6 * len(ps)))


def respaced(words: Vocabulary, text: str, toks: list) -> tuple[str, list[int]]:
    """The text with its compounds written with a space, and which of the tokens those are."""
    cut = []
    for k, (v, i) in enumerate(toks):
        w = v.tokens[i].word
        part = text[w.start : w.end].split("\u200c")
        if words.is_compound(part):
            cut.append((k, w.start + len(part[0])))
    for _, at in reversed(cut):
        text = text[:at] + " " + text[at + 1 :]
    return text, [k for k, _ in cut]


def apart(S: Samples, lex, words: Vocabulary, r: dict, toks: list, labels: list, weight: float, stat: Counter) -> list[str]:
    """The same sentence with its compounds written with a space. Returns its stems, [] when it has none."""
    from pve.passes.view import View
    from pve.text import parse
    text, cut = respaced(words, r["g"], toks)
    if not cut:
        return []
    new = [(v, i) for v in (View(s) for s in lex.annotate(parse(text)).sentences) for i in range(len(v))]
    if len(new) != len(toks) + len(cut):
        stat["apart: other word count"] += 1
        return []
    split = SPLIT.index(r["split"])
    for n, k in enumerate(cut):
        (v, i), (v2, i2) = new[k + n], new[k + n + 1]
        if v2 is not v or i2 != i + 1:
            continue
        a, b, phones = v.tokens[i], v.tokens[i + 1], clean(r["pw"][k])
        y = between(a, b, phones)
        stat[f"apart: ezafe {y}"] += 1
        if y < 0:
            continue
        S.ezafe(v, i, y, SRC.index("apart"), split, weight)
        if labels[k][1] >= 0:
            S.ezafe(v, i + 1, labels[k][1], SRC.index("apart"), split, weight)
        if a.ambiguous:
            said = [j for j, s in enumerate(a.sounds) if phones.replace("?", "").startswith(s.key.replace("?", ""))]
            if len(said) == 1:
                S.reading(v, i, said[0], 0, SRC.index("apart"), split, APART + r["id"], k + n, weight)
    return [v.tokens[i].stem for v, i in new]


def spoken(S: Samples, lex, r: dict, rng: random.Random, stat: Counter) -> list[str]:
    """The same sentence with a word in its spoken spelling. Returns its stems, [] when it has none."""
    from repair import restyled

    from pve.passes.view import View, sound_of
    from pve.text import parse
    new = restyled(r["g"], r["pw"], r["t"], rng)
    if new is None:
        return []
    text, said = new
    toks = [(v, i) for v in (View(s) for s in lex.annotate(parse(text)).sentences) for i in range(len(v))]
    if len(toks) != len(r["pw"]):
        return []
    for k, sound in said.items():
        v, i = toks[k]
        g = sound_of(v.tokens[i].sounds, sound)
        if g < 0:
            return []
        S.reading(v, i, g, 0, SRC.index("spoken"), SPLIT.index(r["split"]), SPOKEN + r["id"], k)
        stat[f"spoken: {sound}"] += 1
    return [v.tokens[i].stem for v, i in toks]


def work(job: tuple[int, list[dict], str, str, Vocabulary, float, bool]) -> dict:
    n, rows, out, src, words, weight, mend = job
    sys.path.insert(0, src)
    from public import public_lexicon

    from pve.passes.view import View
    from pve.text import parse

    lex = public_lexicon()
    if mend:
        from repair import Repair, suspect
        repair, rng = Repair(), random.Random(n)
    seen: Counter = Counter()
    S = Samples()
    stat: Counter = Counter()
    bow: list[tuple[int, int, list[str]]] = []
    changes: Counter = Counter()
    unsure: set[tuple[int, int]] = set()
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
        if aligned and r["ez"]:
            stems = apart(S, lex, words, r, toks, labels, weight, stat)
            if stems:
                bow.append((APART + r["id"], 3, stems))                     # split 3: for the samples above only
        if mend and aligned and len(r["t"]) == len(r["pw"]) and (stems := spoken(S, lex, r, rng, stat)):
            bow.append((SPOKEN + r["id"], 3, stems))
        if mend and split_i == 0 and any(g >= 0 and suspect(v.tokens[i]) for (v, i), (g, _) in zip(toks, labels)):
            deep = [(v, i) for v in repair.views(r["g"]) for i in range(len(v))]
            for k, ((v, i), (g, ez)) in enumerate(zip(toks, labels)):
                if len(deep) == len(toks) and g >= 0 and suspect(v.tokens[i]):
                    v2, i2 = deep[k]
                    x = repair.label(v2, i2, g) if [s.key for s in v2.tokens[i2].sounds] == [s.key for s in v.tokens[i].sounds] else g
                    if x != g:
                        stat["label left out" if x < 0 else "label changed"] += 1
                        changes[v.tokens[i].form, v.tokens[i].sounds[g].key, v.tokens[i].sounds[x].key if x >= 0 else "-"] += 1
                        labels[k] = (x, ez)
                        unsure.add((r["id"], k)) if x < 0 else None
        target = -1
        if r["hg"] and r["hp"]:
            target = find(toks, r["hg"], r["hp"], r["pw"] if aligned else None)
        for k, (v, i) in enumerate(toks):
            t = v.tokens[i]
            g, ez = labels[k] if aligned else (-1, -1)
            kind = 0
            if k == target and (r["id"], k) not in unsure:
                g2 = curated(t, r["hp"])
                if g2 >= 0 and (g < 0 or g == g2):
                    g, kind = g2, 1
            if t.ambiguous and g >= 0:
                second = sorted(s.lex for s in t.sounds)[-2]                # not a rival of the label: that would keep the rare labels only
                if kind == 1 or (second > -6.2 and (split_i or seen[t.form] < CAP)):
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
    (Path(out) / f"changes_{n}.json").write_text(json.dumps([[*k, c] for k, c in changes.most_common()], ensure_ascii=False), "utf-8")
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


def own_sentences(out: Path) -> None:
    """The labelled word of each sentence of `own_sentences.py`. Which folds are held out is decided when they are trained on."""
    import own_sentences as own
    from public import public_lexicon
    from repair import rare

    from pve.passes import tense
    from pve.passes.view import View
    from pve.text import parse
    lex, S, bow = public_lexicon(), Samples(), []
    rows, stat = own.load()
    lost: Counter = Counter()
    for n, r in enumerate(rows):
        toks = [(v, i) for v in (View(s) for s in lex.annotate(parse(r["text"])).sentences) for i in range(len(v))]
        k = own.locate([v.tokens[i] for v, i in toks], r)
        if k < 0:
            stat["word not found"] += 1
            continue
        v, i = toks[k]
        g = curated(v.tokens[i], r["phones"])
        if g < 0:
            stat["reading not in the lexicon"] += 1
            lost[r["word"], r["phones"]] += 1
        elif not v.tokens[i].ambiguous:
            stat["only one reading"] += 1
        elif any(v.tokens[i].word.readings[j].lemma == tense.two_tenses(v.tokens[i]) for j in v.tokens[i].sounds[g].readings) and not rare(v.tokens[i]):
            stat["a tense, which the words around do not tell"] += 1
        else:
            row = own.ROW + 10 * n + r["fold"]
            bow.append((row, 3, [w.tokens[j].stem for w, j in toks]))         # split 3: not for the word vectors
            S.reading(v, i, g, 1, SRC.index("own"), 0, row, k)
            stat["sample"] += 1
    S.save(out, 2000, bow)
    print("own sentences", dict(stat), "| without a reading:", " ".join(f"{w}={p}:{n}" for (w, p), n in lost.most_common(40)))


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
    ap.add_argument("--own", action="store_true", help="add the sentences of own_sentences.py")
    ap.add_argument("--repeat", type=float, default=20.0, help="how many rows of the corpus a correction by a person is worth")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--apart", type=float, default=0.5, help="weight of a compound written apart, against 1 for a word as the data set has it")
    ap.add_argument("--no-repair", action="store_true", help="the labels as they are, and no sentences in spoken spelling")
    ap.add_argument("--src", default=str(Path(__file__).resolve().parents[2] / "src"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.examples:
        sys.path.insert(0, a.src)
        examples(a.examples, a.out, a.repeat)
    if a.own:
        sys.path.insert(0, a.src)
        own_sentences(a.out)
    if not a.rows:
        return
    with a.rows.open("rb") as f:
        rows = pickle.load(f)
    words = vocabulary(rows)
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
    jobs = [(n, rows[k : k + size], str(a.out), a.src, words, a.apart, not a.no_repair) for n, k in enumerate(range(0, len(rows), size))]
    del rows
    total: Counter = Counter()
    with mp.get_context("spawn").Pool(a.jobs, maxtasksperchild=4) as pool:
        for n, stat in enumerate(pool.imap_unordered(work, jobs)):
            total.update(stat)
            print(n + 1, "/", len(jobs), dict(total), flush=True)


if __name__ == "__main__":
    main()
