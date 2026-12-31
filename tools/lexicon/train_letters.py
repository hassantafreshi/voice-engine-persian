"""The learned guesser of `pve.lexicon.letters`: letters.onnx, and titles.tsv beside it.

    python tools/lexicon/train_letters.py --dumps DIR --work DIR [--data src/pve/data] [--check]

Reads from --dumps  fawiki-latest-{page,langlinks,redirect}.sql.gz  (https://dumps.wikimedia.org/fawiki/latest/). Four steps,
each kept in --work and not repeated when its file is there:

1. pairs.tsv     every word of a page title beside the word of the English (French, German …) title that it renders.
2. teacher_*.pt  two taggers that see the letters and the Latin letters beside each of them, trained on the listed words that
                 are in pairs.tsv. The Latin vowels say what the Persian letters hide.
3. silver.tsv    what the teachers read for all words of pairs.tsv.
4. student.pt    the guesser: it sees the letters alone, and learns from the listed words and from silver.tsv.

The listed words are those of curated, own, wiktionary, cc0 and geonames, weighted by trust; never those of the local lists.
--check leaves an eighth of the words of own.tsv and wiktionary.tsv out, with every training word that begins like one of them
or contains one, in all four steps; prints how many of them the guesser and the letter statistics (retrained on the same
words) read rightly, and writes into --work, not into --data: fit_unlisted.py needs these files. Three hours on one core.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import random
import re
import sys
import tempfile
import time
import unicodedata
import zlib
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools" / "lexicon")]
from train_guess import OWN_WEIGHT, train, words

from pve.lexicon import Lexicon
from pve.lexicon.guess import Guesser, RuleGuesser
from pve.lexicon.letters import LetterGuesser, _Word, label
from pve.lexicon.pool import loose
from pve.lexicon.spelling import ZWNJ, _chunks, alignments, fold
from pve.lexicon.store import SHARDS, Shard
from pve.phonemes import is_valid

LETTERS = [ZWNJ, *"ءآابتثجحخدذرزسشصضطظعغفقلمنهوپچژکگیئ"]
ID = {c: i for i, c in enumerate(LETTERS, 1)}
# Places in a word in which a letter can stand for different things
_PLACES = (("{}", 0), ("ا{}ب", 1), ("ا{}", 1), ("ال{}ه", 2), ("ال{}ت", 2), ("ا{}ت", 1), ("ابب{}ت", 3), ("و{}ل", 1), ("و{}", 1))
CAN = [(c, label(c, x)) for c in LETTERS for form, i in _PLACES for x in _chunks(c, i, form.format(c))]
LABELS = sorted({y for _, y in CAN})
LABEL = {y: i for i, y in enumerate(LABELS)}
TRUST = {"own": 3.0, "wiktionary": 1.5, "cc0": 1.0, "geonames": 0.3}
Row = tuple                                        # word, labels, weight[, Latin letters]


# ------------------------------------------------------------------------------------------- the listed words
def bare(word: str) -> str:
    return word.replace(ZWNJ, "").replace("آ", "ا").replace("ئ", "ی")


def heard(phones: str) -> str:
    return loose(phones).replace("ow", "o").replace("?", "")


def curated(data: Path) -> dict[str, list[tuple[str, float]]]:
    out: dict[str, list[tuple[str, float]]] = {}
    for line in (data / "curated.tsv").read_text("utf-8").splitlines():
        if line[:1] in ("#", "!", "~", "") or "\t" not in line:
            continue
        word, rest = line.split("\t", 1)
        items = [x.split() for x in rest.split(" | ")]
        out[fold(word.lstrip("="))] = [(f[0], float(f[2].rstrip("cl"))) for f in items if len(f) > 2 and is_valid(f[0])]
    return out


def listed(data: Path) -> list[tuple[str, str, float, str]]:
    """(word, phones, weight, source)"""
    out = []
    for w, rs in curated(data).items():
        total = sum(x for _, x in rs) or 1.0
        out += [(w, p, 3 * x / total, "curated") for p, x in rs if x >= 0.1 * total]
    for name, trust in TRUST.items():
        for w, entries in words(data / f"{name}.tsv"):
            entries = [e for e in entries if e.weight > 0]
            total = sum(e.weight for e in entries)
            for e in entries:
                if e.weight < 0.2 * total:
                    continue
                k = trust * e.weight / total
                if name in ("own", "wiktionary"):
                    k *= min(1.0, e.weight / 2) ** 0.5
                elif name == "cc0":
                    k *= min(1.5, 0.4 + 0.525 * math.log10(1 + e.weight))
                out.append((w, e.phones, k, name))
    return out


@lru_cache(maxsize=1_000_000)
def labels(word: str, phones: str) -> tuple[int, ...] | None:
    if len(word) > 24 or any(c not in ID for c in word):
        return None
    cut = alignments(word, phones, 1)
    out = [LABEL.get(label(c, x)) for c, x in zip(word, cut[0], strict=True)] if cut else [None]
    return None if None in out else tuple(y for y in out if y is not None)


class HeldOut:
    """An eighth of own.tsv and of wiktionary.tsv, and every word that could give one of them away."""

    def __init__(self, data: Path):
        own, wiki, cc0 = (dict(words(data / f"{n}.tsv")) for n in ("own", "wiktionary", "cc0"))
        hand = curated(data)
        self.sets: dict[str, dict[str, set[str]]] = {"names": {}, "words": {}, "old words": {}}
        for w, entries in own.items():
            good = [e for e in entries if e.weight >= 1 and "Part" not in e.feats]
            if self._drawn(w) and w not in hand and good:
                best = max(good, key=lambda e: e.weight)
                right = {heard(e.phones) for e in entries if e is best or e.feats.get("VariantOf") == best.phones}
                self.sets["names" if best.pos == "PROPN" else "words"][w] = right
        self.sets["old words"] = {w: {heard(e.phones) for e in es} for w, es in wiki.items()
                                  if self._drawn(w) and es and w not in own and w not in cc0 and w not in hand}
        held = {bare(w) for s in self.sets.values() for w in s}
        self._starts, self._whole = {w[:5] for w in held}, {w for w in held if len(w) > 3}

    @staticmethod
    def _drawn(word: str) -> bool:
        return len(word) > 2 and zlib.crc32(bare(word)[:5].encode()) % 8 == 0

    def __contains__(self, word: str) -> bool:
        b = bare(word)
        return b[:5] in self._starts or any(b[i:j] in self._whole for i in range(len(b)) for j in range(i + 4, len(b) + 1))

    def report(self, guess: Callable[[str], list[tuple[str, float]]]) -> str:
        out = []
        for name, s in self.sets.items():
            got = [([heard(p) for p, _ in guess(w)[:3]], right) for w, right in s.items()]
            out.append(f"{name} {sum(g[:1] != [] and g[0] in r for g, r in got) / len(s):.1%} "
                       f"/ {sum(bool(r & set(g)) for g, r in got) / len(s):.1%} ({len(s)})")
        return "first / in three: " + "   ".join(out)


# ------------------------------------------------------------------------------------------- Persian and Latin letters
_AS = {k: v.split(",") for k, v in {
    "ب": "b,bb", "پ": "p,pp,b", "ت": "t,tt,th,d,te", "ث": "th,s,t", "ج": "j,g,dj,dg,gi,ge,c,gg,dsch", "چ": "ch,c,tch,cz,tsch,cs,cc,tx,ts,q,j,zh",
    "ح": "h,hh", "خ": "kh,ch,x,h,j,k,g", "د": "d,dd,dh,th,t", "ذ": "dh,z,th,d", "ر": "r,rr,rh", "ز": "z,s,zz,x,c", "ژ": "zh,j,g,s,z,sh,ge,rz",
    "س": "s,ss,c,sc,z,ts,ce,x,th", "ش": "sh,ch,s,sch,sz,x,si,ti,sj,sc,ssi,schi,ci,c", "ص": "s,ss", "ض": "z,d,dh", "ط": "t,tt", "ظ": "z,dh",
    "ع": "',a,e,i,o,u,", "غ": "gh,g,q", "ف": "f,ff,ph,v,pf,gh", "ق": "q,gh,k,g,c", "ک": "k,c,ck,ch,q,qu,kk,cc,kh,g", "گ": "g,gu,gh,gg,k,q",
    "ل": "l,ll,lh", "م": "m,mm", "ن": "n,nn,m,gn,ng", "و": "v,w,o,u,ou,oo,ow,au,eau,oe,ue,eu,f,uo,aw,wh,b", "ه": "h,,e,a",
    "ی": "y,i,ee,ea,ie,ei,ai,e,ey,ay,j,ij,ii,hi,yi,u,l", "ا": "a,aa,o,u,e,i,au,ah,ha,ea,,y", "آ": "a,aa,o,au,i,ah,ha", "ئ": "',,i,e,y", "ء": "',",
}.items()}
_LATIN = {c: i for i, c in enumerate("abcdefghijklmnopqrstuvwxyz'", 1)}
WIDE = 4                                           # Latin letters kept beside one Persian letter


@lru_cache(maxsize=200_000)
def beside(word: str, latin: str) -> tuple[float, tuple[tuple[int, ...], ...]]:
    """How badly the two spellings fit (0 = perfectly), and the Latin letters beside each letter, as numbers."""
    n, m, far = len(word), len(latin), 1e9
    cost = [[far] * (m + 1) for _ in range(n + 1)]
    came: dict[tuple[int, int], tuple[int, int]] = {}
    cost[0][0] = 0.0
    for j in range(1, m + 1):
        cost[0][j], came[0, j] = cost[0][j - 1] + (0.35 if latin[j - 1] in "aeiouyw'h" else 1.0), (0, j - 1)
    for i in range(1, n + 1):
        c = word[i - 1]
        forms = _AS.get(c, [""])
        for j in range(m + 1):
            best = (cost[i - 1][j] + (0.0 if c == ZWNJ else 0.3 if "" in forms else 1.2), (i - 1, j))
            for f in forms:
                k = len(f)
                if f and latin[max(0, j - k) : j] == f:
                    best = min(best, (cost[i - 1][j - k] + (0.0 if f == forms[0] or k > 1 else 0.15), (i - 1, j - k)))
            if j and c != ZWNJ:
                x = latin[j - 1]
                best = min(best, (cost[i][j - 1] + (0.12 if x in "aeiou'" else 0.3 if x in "hyw" else 0.25 if j > 1 and latin[j - 2] == x else 1.0), (i, j - 1)))
            cost[i][j], came[i, j] = best
    parts = [""] * n
    at = (n, m)
    while at != (0, 0):
        old = came[at]
        k = max(at[0] - 1, 0)
        parts[k] = latin[old[1] : at[1]] + parts[k]
        at = old
    return cost[n][m] / max(3, n), tuple(tuple(_LATIN.get(c, 0) for c in p[:WIDE].ljust(WIDE)) for p in parts)


def latin_words(title: str) -> list[str]:
    t = re.sub(r"\(.*?\)|,.*", "", title).lower().translate(str.maketrans({"ß": "ss", "ø": "o", "ł": "l", "æ": "ae", "œ": "oe", "đ": "d", "ı": "i", "’": "'"}))
    return re.findall(r"[a-z][a-z']*", "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c)))


def dump(path: Path, row: str) -> Iterator[tuple[str, ...]]:
    rx = re.compile(row)
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("(") and (m := rx.match(line)):
                yield tuple(x.replace("\\'", "'").replace('\\"', '"').replace("_", " ") for x in m.groups())


def pairs(dumps: Path, out: Path) -> None:
    text = r"'((?:[^'\\]|\\.)*)'"
    abroad: dict[str, dict[str, str]] = {}
    for i, lang, t in dump(dumps / "fawiki-latest-langlinks.sql.gz", rf"\((\d+),'(en|de|fr|it|es|tr)',{text}\)"):
        abroad.setdefault(i, {})[lang] = t
    titles, turned = {}, {}
    for i, space, t, away in dump(dumps / "fawiki-latest-page.sql.gz", rf"\((\d+),(\d+),{text},(\d)"):
        if space == "0" and away == "1":
            turned[i] = t
        elif space == "0" and i in abroad:
            titles[t] = i
    found: collections.Counter[tuple[str, str]] = collections.Counter()

    def look(title: str, page: str, k: float) -> None:
        there = abroad[page]
        latin = [latin_words(there.get("en", "")), latin_words(next((there[x] for x in ("fr", "de", "it", "es") if x in there), ""))]
        for i, w in enumerate(re.findall(rf"[آ-یءئپچژگک{ZWNJ}]+", re.sub(r"\(.*?\)|،.*", "", title))):
            w = fold(w)
            if len(bare(w)) < 3 or any(c not in ID for c in w):
                continue
            best: tuple[float, str] = (1.0, "")
            for row in latin:
                for j, x in enumerate(row):
                    if len(x) > 1 and 0.5 <= len(x) / len(bare(w)) <= 2.6:
                        best = min(best, (beside(w, x)[0] + 0.02 * abs(i - j), x))
                if best[0] < 0.16:
                    break
            if best[0] < 0.2:
                found[w, best[1]] += k                                                # type: ignore[assignment]

    for t, page in titles.items():
        look(t, page, 1.0)
    for i, _, t in dump(dumps / "fawiki-latest-redirect.sql.gz", rf"\((\d+),(0),{text}"):       # other spellings of the same name
        if i in turned and t in titles:
            look(turned[i], titles[t], 0.5)
    out.write_text("".join(f"{w}\t{x}\t{max(1, round(c))}\n" for (w, x), c in found.items()), "utf-8")


def spellings(work: Path) -> dict[str, dict[str, int]]:
    """word -> its three most frequent Latin spellings"""
    out: dict[str, dict[str, int]] = collections.defaultdict(dict)
    for line in (work / "pairs.tsv").read_text("utf-8").splitlines():
        w, x, n = line.split("\t")
        out[w][x] = int(n)
    return {w: dict(sorted(xs.items(), key=lambda t: -t[1])[:3]) for w, xs in out.items() if len(w) <= 24}


# ------------------------------------------------------------------------------------------- the tagger
class Tagger(nn.Module):
    """Two bidirectional LSTMs over the letters, and a table of which label follows which (a linear-chain CRF)."""

    def __init__(self, hidden: int = 192, latin: bool = False, drop: float = 0.15):
        super().__init__()
        self.letter = nn.Embedding(len(LETTERS) + 1, 48, padding_idx=0)
        self.latin = nn.Embedding(len(_LATIN) + 1, 16, padding_idx=0) if latin else None
        self.rnn = nn.LSTM(48 + 16 * WIDE * latin, hidden, 2, bidirectional=True, batch_first=True, dropout=drop)
        self.drop, self.out = nn.Dropout(drop), nn.Linear(2 * hidden, len(LABELS))
        self.follow = nn.Parameter(torch.zeros(len(LABELS), len(LABELS)))
        self.start, self.end = nn.Parameter(torch.zeros(len(LABELS))), nn.Parameter(torch.zeros(len(LABELS)))
        can = torch.zeros(len(LETTERS) + 1, len(LABELS), dtype=torch.bool)
        for c, y in CAN:
            can[ID[c], LABEL[y]] = True
        self.register_buffer("cannot", ~can)

    def forward(self, x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        h = self.letter(x)
        if self.latin is not None and z is not None:
            h = torch.cat([h, self.latin(z).flatten(2)], -1)
        return self.out(self.drop(self.rnn(self.drop(h))[0])).masked_fill(self.cannot[x], -1e4)           # type: ignore[index]

    def loss(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor | None) -> torch.Tensor:
        """-ln p of the labels, for words of one length."""
        e, row = self(x, z), torch.arange(len(x))
        good, every = self.start[y[:, 0]] + e[row, 0, y[:, 0]], self.start + e[:, 0]
        for t in range(1, x.shape[1]):
            good = good + self.follow[y[:, t - 1], y[:, t]] + e[row, t, y[:, t]]
            every = torch.logsumexp(every[:, :, None] + self.follow, 1) + e[:, t]
        return torch.logsumexp(every + self.end, 1) - good - self.end[y[:, -1]]


def fit(model: Tagger, rows: list[Row], epochs: int, batch: int, name: str, seed: int = 0, rate: float = 2e-3,
        kept: Path | None = None) -> Tagger:
    """`kept` is where the state after each epoch is written, to go on from there after an interruption."""
    torch.manual_seed(seed)
    draw = random.Random(seed)
    by: dict[int, list[Row]] = collections.defaultdict(list)
    for r in rows:
        by[len(r[0])].append(r)
    data = [(torch.tensor([[ID[c] for c in r[0]] for r in v]), torch.tensor([r[1] for r in v]), torch.tensor([r[2] for r in v], dtype=torch.float),
             torch.tensor([r[3] for r in v]) if len(v[0]) > 3 else None) for v in by.values()]
    steps = epochs * sum(math.ceil(len(x) / batch) for x, *_ in data)
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=steps, pct_start=0.1)
    began, first = time.time(), 0
    if kept and kept.exists():
        first, *states = torch.load(kept)
        for part, state in zip((model, opt, plan), states, strict=True):
            part.load_state_dict(state)
        torch.manual_seed(seed + first)
        draw.seed(seed + first)
    for epoch in range(first, epochs):
        model.train()
        batches = [(d, p[i : i + batch]) for d in data for p in [torch.randperm(len(d[0]))] for i in range(0, len(p), batch)]
        draw.shuffle(batches)
        total = weight = 0.0
        for (x, y, k, z), i in batches:
            w = k[i]
            each = model.loss(x[i], y[i], None if z is None else z[i]) * w
            opt.zero_grad()
            (each.sum() / w.sum().clamp(min=1) * w.mean() ** 0.5).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            plan.step()
            total, weight = total + float(each.detach().sum()), weight + float(w.sum())
        print(f"{name}: epoch {epoch + 1} of {epochs}, loss {total / weight:.3f}, {time.time() - began:.0f} s", flush=True)
        if kept:
            torch.save((epoch + 1, model.state_dict(), opt.state_dict(), plan.state_dict()), kept.with_suffix(".new"))
            kept.with_suffix(".new").replace(kept)
    return model.eval()


class Reader(LetterGuesser):
    """The decoder of the engine over scores that torch computed; several models count as their mean."""

    def __init__(self, *models: Tagger):
        self.models = models
        self._ids, self._labels = ID, LABEL
        self._follow, self._start, self._end = (np.mean([getattr(m, n).detach().numpy() for m in models], 0) for n in ("follow", "start", "end"))
        self.titles = None

    def scores(self, batch: list[str], latin: list | None = None) -> np.ndarray:
        with torch.no_grad():
            x = torch.tensor([[ID[c] for c in w] for w in batch])
            return np.mean([m(x, None if latin is None else torch.tensor(latin)).numpy() for m in self.models], 0)

    def read(self, word: str, scores: np.ndarray, n: int = 5) -> list[tuple[str, float]]:
        out = self._spell(word, _Word(scores, self._follow, self._start, self._end))
        return sorted(out.items(), key=lambda x: -x[1])[:n]


# ------------------------------------------------------------------------------------------- the steps
def teach(rows: list[tuple[str, str, float, str]], latin: dict[str, dict[str, int]], work: Path, epochs: int) -> list[Tagger]:
    data: list[Row] = []
    ours: list[Row] = []                                # names and loan words in one convention, for a last pass
    for w, p, k, source in rows:
        if w in latin and (y := labels(w, p)):
            fits = sorted(beside(w, x) for x in latin[w])
            share = [math.exp(-6 * (c - fits[0][0])) for c, _ in fits]
            made = [(w, y, k * (1 if source == "geonames" else 2) * s / sum(share), z) for s, (_, z) in zip(share, fits, strict=True) if s > 0.1 * sum(share)]
            data += made
            ours += made if source in ("own", "curated") else []
    out = []
    for i in (1, 2):
        path, model = work / f"teacher_{i}.pt", Tagger(latin=True, drop=0.3)
        if path.exists():
            model.load_state_dict(torch.load(path))
        else:
            fit(model, data, epochs, 128, f"teacher {i}", i)
            torch.save(fit(model, ours, 3, 128, f"teacher {i}, our words", i, 3e-4).state_dict(), path)
        out.append(model.eval())
    return out


def silver(teachers: list[Tagger], latin: dict[str, dict[str, int]], out: Path) -> None:
    """word, reading, probability, certainty that the Latin word is the same word"""
    reader = Reader(*teachers)
    jobs = sorted(((w, x, n) for w, xs in latin.items() for x, n in xs.items()), key=lambda j: len(j[0]))
    got: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    whole: collections.Counter[str] = collections.Counter()
    i = 0
    while i < len(jobs):
        part = [j for j in jobs[i : i + 512] if len(j[0]) == len(jobs[i][0])]
        i += len(part)
        fits = [beside(w, x) for w, x, _ in part]
        for (w, _, n), (cost, _), e in zip(part, fits, reader.scores([w for w, *_ in part], [z for _, z in fits]), strict=True):
            sure = math.log(1 + n) * math.exp(-6 * cost)
            whole[w] += sure                                                          # type: ignore[assignment]
            for p, q in reader.read(w, e, 4):
                got[w][p] += sure * q                                                 # type: ignore[assignment]
    with out.open("w", encoding="utf-8") as f:
        for w, c in got.items():
            f.writelines(f"{w}\t{p}\t{q / whole[w]:.3f}\t{whole[w]:.2f}\n" for p, q in c.most_common(3) if q >= 0.1 * whole[w])


def learn(rows: list[tuple[str, str, float, str]], work: Path, skip: HeldOut | None, epochs: int) -> Tagger:
    data: list[Row] = [(w, y, k) for w, p, k, _ in rows if (y := labels(w, p))]
    known = {w for w, *_, source in rows if source != "geonames"}
    for line in (work / "silver.tsv").read_text("utf-8").splitlines():
        w, p, q, sure = line.split("\t")
        if w not in known and not (skip and w in skip) and (y := labels(w, p)):
            data.append((w, y, 0.6 * float(q) * min(1.5, float(sure))))
    path, model = work / "student.pt", Tagger()
    if path.exists():
        model.load_state_dict(torch.load(path))
        return model.eval()
    fit(model, data, epochs, 256, "student", kept=work / "student_state.pt")
    torch.save(model.state_dict(), path)
    return model


def export(model: Tagger, path: Path) -> None:
    """ONNX with 8-bit weights; the tables of the chain, the letters and the labels go into its metadata."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    with tempfile.TemporaryDirectory() as d:
        big, small = Path(d) / "big.onnx", Path(d) / "small.onnx"
        torch.onnx.export(model.eval(), (torch.ones(1, 7, dtype=torch.long),), str(big), input_names=["letters"], output_names=["scores"],
                          dynamic_axes={"letters": {1: "n"}, "scores": {1: "n"}}, dynamo=False, opset_version=17)
        quantize_dynamic(str(big), str(small), weight_type=QuantType.QInt8)
        made = onnx.load(str(small))
        meta = {"letters": LETTERS, "labels": LABELS} | {n: np.round(getattr(model, n).detach().numpy(), 4).tolist() for n in ("follow", "start", "end")}
        onnx.helper.set_model_props(made, {"pve": json.dumps(meta, ensure_ascii=False)})
        onnx.save(made, str(path))


_OBJECT = ("شو", "شون", "مون", "تون")


def titles(data: Path, work: Path, out: Path, held: HeldOut | None, guesser: Guesser) -> str:
    """The words of silver.tsv that no other public list has, that the teachers read with some confidence, and that the guesser
    would read otherwise from the letters alone. No name is worth an ordinary verb form («بکشت» bekoSt, not Bekescht) or a noun
    with a spoken pronoun («زنشو» zaneSo, not Zanshu)."""
    lex = Lexicon(data, shards=[s for s in ("own", "wiktionary", "cc0") if (data / f"{s}.tsv").exists()], guesser=guesser)

    def ordinary(w: str) -> bool:
        return bool(lex.verbs.analyse(w)) and "morph:verb" in lex.readings(w)[0].sources or w.endswith(_OBJECT) and any(
            r.feats.get("Clitic") and "morph:noun" in r.sources for r in lex.readings(w))

    known = {w for n in ("own", "wiktionary", "cc0") for w, _ in words(data / f"{n}.tsv")} | curated(data).keys()
    rows: dict[str, list[tuple[str, float]]] = collections.defaultdict(list)
    for line in (work / "silver.tsv").read_text("utf-8").splitlines():
        w, p, q, _ = line.split("\t")
        if (w not in known or held and w in held) and float(q) >= 0.15:
            rows[w].append((p, float(q)))
    lines = []
    for w, rs in rows.items():
        if rs[0][1] >= 0.4 and heard(guesser.guess(w, 1)[0][0]) != heard(rs[0][0]) and not ordinary(w):
            lines.append((w.encode() + b"\t", "\t".join(f"{p}||{q:.2g}" for p, q in rs).encode()))
    out.write_bytes(b"".join(a + b + b"\n" for a, b in sorted(lines)))
    return f"{out.name}: {len(lines)} of {len(rows)} words, {out.stat().st_size / 1e6:.1f} MB"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True, help="for the results of the steps; another one for --check")
    ap.add_argument("--data", type=Path, default=ROOT / "src" / "pve" / "data")
    ap.add_argument("--epochs", type=int, nargs=2, default=(10, 6), help="of the teachers and of the student")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.work.mkdir(parents=True, exist_ok=True)
    if not (a.work / "pairs.tsv").exists():
        pairs(a.dumps, a.work / "pairs.tsv")
    held = HeldOut(a.data) if a.check else None
    rows = [r for r in listed(a.data) if not held or r[0] not in held]
    latin = spellings(a.work)
    if not (a.work / "silver.tsv").exists():
        teachers = teach(rows, {w: x for w, x in latin.items() if not held or w not in held}, a.work, a.epochs[0])
        silver(teachers, latin, a.work / "silver.tsv")
    model = learn(rows, a.work, held, a.epochs[1])
    out = a.work if held else a.data
    export(model, out / "letters.onnx")
    alone = LetterGuesser(out / "letters.onnx", RuleGuesser(a.data / "guess.tsv"))
    print(f"letters.onnx: {(out / 'letters.onnx').stat().st_size / 1e6:.1f} MB;", titles(a.data, a.work, out / "titles.tsv", held, alone))
    if held:
        cc0, own = ([r for r in words(a.data / f"{n}.tsv") if r[0] not in held] for n in ("cc0", "own"))
        train(cc0 + own * OWN_WEIGHT, out / "guess.tsv")
        rules = RuleGuesser(out / "guess.tsv")
        print("letter statistics       ", held.report(rules.guess))
        print("learned guesser         ", held.report(LetterGuesser(out / "letters.onnx", rules).guess))
        print("with the table of titles", held.report(LetterGuesser(out / "letters.onnx", rules, Shard(out / "titles.tsv", SHARDS["titles"])).guess))


if __name__ == "__main__":
    main()
