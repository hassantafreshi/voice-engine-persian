"""All numbers of the text side with one command.

    python tools/eval/run.py                      # frozen sets, development sets, calibration, latency
    python tools/eval/run.py --ablate             # and every pass switched off in turn
    python tools/eval/run.py --baselines          # and the prototype and persian-g2p-tiny, judged by the same code
    python tools/eval/run.py --dev                # development sets only: what may be looked at while tuning
    python tools/eval/run.py --shards all         # with the lexicon shards that are not published (default: public)
    python tools/eval/run.py --errors out.txt     # list every error (keep it out of the repo: SentenceBench is GPL)

Never tune on what this prints for the frozen sets.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from functools import cache, lru_cache
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).resolve().parent), str(ROOT / "tools/passes")]
import own_sentences as own
import sets as T
from prep import between, clean, curated, gold, respaced
from public import public_lexicon, public_shards

from pve.codegen import units
from pve.compiler import SWITCHES, Compiler, Options
from pve.ir import Word
from pve.passes.postlex import Style
from pve.passes.view import (
    View,
    _doubled,
    group_sounds,
    person_of,
    same_sound,
    sound_of,
)
from pve.text.agents import one_word

_LEXICON = lru_cache(maxsize=1)(public_lexicon)
PLAIN = Style(link_o="never", assimilate=False)
_TOKEN = re.compile(r"[\w\u200c\u064b-\u0652\u0654\u0655\u0670\u0640]+")


def apart(w: Word, phones: str) -> tuple[str, str] | None:
    """The phones of the two words that the lexer made one of: «کشتی گیر» koSti, gir. None for any other word."""
    forms = w.text.split(" ")
    if len(forms) != 2 or not one_word(*(T.norm(x) for x in forms), ""):
        return None
    first = max((r.phones for r in _word(T.norm(forms[0])).readings if phones.startswith(r.phones) and r.phones != phones), key=len, default="")
    return (first, phones[len(first) :]) if first else None


def as_joined(toks: list, phones: list[str], ezafe: list) -> tuple[list[str], list]:
    """The labels for the words as the lexer cut them: it makes one of «موتور سوار», labelled motor savAr."""
    phones, ezafe = list(phones), list(ezafe)
    for k, t in enumerate(toks):
        if len(phones) > len(toks) and k + 1 < len(phones) and not ezafe[k] and len(x := t.word.text.split(" ")) == 2 and one_word(*(T.norm(y) for y in x), ""):
            phones[k : k + 2] = ["|".join(a + b for a in phones[k].split("|") for b in phones[k + 1].split("|"))]
            del ezafe[k]
    return phones, ezafe


class Engine:
    """The compiler behind the interface of the baselines: text -> phones per written token."""

    def __init__(self, compiler: Compiler, off: frozenset[str] = frozenset()):
        self.c, self.o, self.ms = compiler, Options(off=off), []

    def compile(self, text: str):
        t = time.perf_counter()
        u = self.c.compile(text, self.o)
        self.ms.append((time.perf_counter() - t) * 1000)
        return u

    def say(self, text: str) -> tuple[T.Said, list]:
        u = self.compile(text)
        us = units(u, PLAIN)
        spans = [m.span() for m in _TOKEN.finditer(text) if m.group().strip("\u200c_")]
        said: list[list] = [["", False, None] for _ in spans]
        for x in us:
            w = u.sentences[x.sentence].words[x.word]
            k = next((k for k, (a, b) in enumerate(spans) if x.start < b and a < x.end), None)
            if k is None:
                continue
            said[k][0] += x.phones.replace("ow", "o")
            said[k][1] = bool(w.ezafe.value)
            if said[k][2] is None or w.margin < said[k][2].margin:
                said[k][2] = w
            if k + 1 < len(spans) and spans[k + 1][1] <= x.end and (both := apart(w, x.phones.replace("ow", "o"))):
                said[k][:2] = [both[0], False]
                said[k + 1] = [both[1], bool(w.ezafe.value), w]
        # another word written with a space («می رود») is one unit of ours and two tokens of theirs: the later ones stay empty
        return [(a, b) for a, b, _ in said], [w for _, _, w in said]


class Recorded:
    """The stored output of another system."""

    def __init__(self, path: Path):
        self.out = {}
        for line in path.open(encoding="utf-8"):
            d = json.loads(line)
            self.out[d["s"]] = d["o"]

    def say(self, text: str):
        ws = T.parse_repr1(self.out.get(text, ""))
        return ws, [None] * len(ws)


# ------------------------------------------------------------------------------------------------ homographs
def homographs(system, items: list[T.Item], log: list | None = None) -> list[dict]:
    out = []
    for it in items:
        ws, words = system.say(it.text)
        tokens = T.norm(it.text).split()
        i = T.find(tokens, it.target)
        double = it.target in _doubled()                                 # «بنا» banA, bannA are two words
        al = ws if len(ws) == len(tokens) else T.same_length(tokens, ws)
        got = al[i][0] if al is not None and i is not None else ""
        ok = T.judge(got, it.variants, it.golds, double) if got else any(T.judge(w, it.variants, it.golds, double) for w, _ in ws)
        w = words[i] if al is ws and i is not None and i < len(words) else None
        if not ok and got and i is not None:                                     # nemune, namune: one word, said in two ways
            sounds = _sounds(tokens[i])
            ok = any((k := sound_of(sounds, g)) >= 0 and k in (sound_of(sounds, got), sound_of(sounds, got.removesuffix("e"))) for g in it.golds)
        out.append({"ok": ok, "p": w.p if w is not None else None, "kind": it.kind, "target": it.target, "group": _group(it)})
        if not ok and log is not None:
            log.append(f"homograph\t{it.kind}\t{it.target}\twant {'/'.join(it.golds)}\tgot {got}\tp={w.p if w is not None else 0:.2f}\t{it.text}")
    return out


@cache
def _word(form: str) -> Word:
    return Word(form, form, 0, len(form), readings=_LEXICON().readings(form))


def _sounds(form: str):
    return group_sounds(_word(form))


def _group(it: T.Item) -> str:
    """What kind of word the right reading is: a finite verb, a name, or anything else."""
    word = _word(it.target)
    ids = [k for s in (group_sounds(word)[j] for j in [sound_of(group_sounds(word), g) for g in it.golds] if j >= 0) for k in s.readings]
    if not ids:
        return "other words"
    r = max((word.readings[k] for k in ids), key=lambda r: r.scores["lex"])
    return "verbs" if person_of(r) else "names" if r.pos == "PROPN" else "other words"


def by_group(rs: list[dict]) -> dict[str, str]:
    return {f"human-written homographs, {g}": summary([r for r in rs if r["group"] == g]) for g in ("verbs", "names", "other words")}


def summary(rs: list[dict]) -> str:
    return T.rate(sum(r["ok"] for r in rs), len(rs))


# ------------------------------------------------------------------------------------------------ whole sentences
def sentences(system, rows: list[dict], log: list | None = None) -> dict:
    """SentenceBench: PER, word error and ezafe, counted as the baselines were; and the audible word error."""
    ed = n = edc = nc = 0
    tp = fp = fn = we = wn = ae = an = zero = al_n = 0
    kinds: Counter = Counter()
    for r in rows:
        ws, _ = system.say(r["grapheme"])
        gs = T.parse_repr1(r["phoneme"])
        a, b = "".join(w for w, _ in ws), "".join(w for w, _ in gs)
        ed += T.edit(a, b); n += len(b)
        ca, cb = "".join(T.canon(w) for w, _ in ws), "".join(T.canon(w) for w, _ in gs)
        edc += T.edit(ca, cb); nc += len(cb)
        t = T.norm(r["grapheme"]).split()
        ga = T.same_length(t, gs)
        if ga is None:
            continue
        sa = ws if len(ws) == len(t) else T.same_length(t, ws)
        if sa is None:
            fn += sum(e for _, e in ga)
            continue
        al_n += 1
        bad = 0
        for k, (tok, (g, ge), (s, se)) in enumerate(zip(t, ga, sa)):
            wn += 1
            we += g != s
            if ge != se and T.canon(g) == T.canon(s):                        # «برای» barAye: the same sound, another notation
                ge = se
            tp += ge and se; fp += se and not ge; fn += ge and not se
            if tok == "و":
                continue
            an += 1
            gb, sb = _bare(g, ge), _bare(s, se)
            wrong = ""
            if ge != se:
                wrong = "ezafe missing" if ge else "ezafe spurious"
            elif T.canon(gb) != T.canon(sb):
                wrong = "short vowel" if re.sub("[aeo]", "", T.canon(gb)) == re.sub("[aeo]", "", T.canon(sb)) else "consonant or long vowel"
            if wrong:
                ae += 1; bad += 1; kinds[wrong] += 1
                if log is not None:
                    log.append(f"{wrong}\t{r['dataset']}\t{tok}\twant {g}\tgot {s}\t{r['grapheme']}")
        zero += not bad
    P, R = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"PER %": round(100 * ed / n, 2), "PER without free variation %": round(100 * edc / nc, 2), "word error % (as the baselines)": round(100 * we / wn, 1),
            "audible word error": T.rate(ae, an), "ezafe P/R/F": f"{100 * P:.1f} / {100 * R:.1f} / {200 * P * R / max(1e-9, P + R):.1f}",
            "ezafe P": T.rate(tp, tp + fp), "ezafe R": T.rate(tp, tp + fn),
            "sentences without an audible error": T.rate(zero, al_n), "audible errors by kind": dict(kinds.most_common())}


def _bare(w: str, ez: bool) -> str:
    return w[:-2] if ez and w.endswith("ye") else w[:-1] if ez and w.endswith("e") else w


def running(engine: Engine, rows: list[dict], log: list | None = None) -> dict:
    """HomoRich rows whose words align: every word and every ezafe against the (partly machine-made) annotation.

    A word whose annotated reading is not among its candidates cannot be right: it is an error of the lexicon or of the
    annotation. The first rate counts it as wrong, the second leaves it out and so measures the choice alone."""
    n = bad = tp = fp = fn = amb = amb_bad = absent = split = 0
    conf = []
    links: list[tuple[float, bool]] = []
    for r in rows:
        u = engine.compile(r["g"])
        toks = [t for s in u.sentences for t in View(s).tokens]
        labels, _ = as_joined(toks, r["pw"], [False] * len(r["pw"]))
        if len(toks) != len(labels):
            split += 1
            continue
        for t, p in zip(toks, labels):
            g, ez = gold(t, p)
            if g < 0:
                absent += t.form != "و"
                if log is not None:
                    log.append(f"no candidate\t{r['src']}\t{t.form}\twant {p}\tgot {t.word.reading.phones if t.word.reading else ''}\t{r['g']}")
                continue
            w = t.word
            ok = any(w.chosen == k for k in t.sounds[g].readings)
            if t.form != "و":
                n += 1; bad += not ok
                if t.ambiguous and t.sounds[1].lex > -6:
                    amb += 1; amb_bad += not ok
                    conf.append((w.p, ok))
                    if not ok and log is not None:
                        log.append(f"running text\t{r['src']}\t{t.form}\twant {t.sounds[g].key}\tgot {w.reading.phones}\tp={w.p:.2f}\t{r['g']}")
            if w.ezafe_hard is None:
                e = bool(w.ezafe.value)
                if ez >= 0:
                    links.append((w.ezafe_p, ez == 1))
                tp += ez == 1 and e; fp += ez == 0 and e; fn += ez == 1 and not e
                if ez != e and log is not None:
                    log.append(f"ezafe {'missing' if ez else 'spurious'}\t{r['src']}\t{t.form}\tp={w.ezafe_p:.2f}\t{r['g']}")
    P, R = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"words right": T.rate(n - bad, n + absent), "words right, where the annotated reading is a candidate": T.rate(n - bad, n),
            "annotated reading not among the candidates": T.rate(absent, n + absent), "sentences left out, other word count": T.rate(split, len(rows)),
            "ambiguous words right": T.rate(amb - amb_bad, amb), "ezafe P/R/F": f"{100 * P:.1f} / {100 * R:.1f} / {200 * P * R / max(1e-9, P + R):.1f}", "ezafe added / missed": f"{fp} / {fn} of {tp + fn} spoken", "_conf": conf, "_links": links}


def golden(engine: Engine, cases: list[T.Golden], log: list | None = None) -> dict:
    by: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0])      # sentences right, all; words right, all; ezafe tp fp fn
    for c in cases:
        u = engine.compile(c.text)
        toks = [t for s in u.sentences for t in View(s).tokens]
        phones, ezafe = as_joined(toks, c.phones, c.ezafe)
        c = replace(c, phones=phones, ezafe=ezafe)
        errs = compare(toks, c)
        d = by[c.topic]
        d[0] += not errs; d[1] += 1; d[3] += len(c.phones); d[2] += len(c.phones) - sum(e.startswith("word") for e in errs)
        if len(toks) == len(c.phones):
            for t, z in zip(toks, c.ezafe):
                if z is None:
                    continue
                e = bool(t.word.ezafe.value)
                d[4] += z and e; d[5] += e and not z; d[6] += z and not e
        if errs and log is not None:
            log.append(f"golden\t{c.where}\t{c.text}\t" + " | ".join(errs))
    out = {}
    total = [sum(v[i] for v in by.values()) for i in range(7)]
    for k, v in [*by.items(), ("all", total)]:
        P, R = v[4] / max(1, v[4] + v[5]), v[4] / max(1, v[4] + v[6])
        out[k] = f"sentences {T.rate(v[0], v[1])}; words {T.rate(v[2], v[3])}; ezafe P/R {100 * P:.1f}/{100 * R:.1f}"
    return out


def compare(toks, c: T.Golden) -> list[str]:
    if len(toks) != len(c.phones):
        return [f"word count {len(toks)} instead of {len(c.phones)}"]
    errs = []
    for t, p, z in zip(toks, c.phones, c.ezafe):
        got = t.word.reading.phones
        same = any(same_sound(t, t.word.reading, q) for q in p.split("|"))
        if t.form != "و" and not same:
            errs.append(f"word {t.form}: {got} for {p} (p={t.word.p:.2f})")
        if z is not None and bool(t.word.ezafe.value) != z:
            errs.append(f"ezafe {'missing' if z else 'spurious'} on {t.form} (p={t.word.ezafe_p:.2f})")
    return errs


def _part(toks: list, word: str) -> str | None:
    """How a word is said that is a part of a joined one."""
    for t in toks:
        both = apart(t.word, t.word.reading.phones) if " " in t.word.text else None
        for form, said in zip(t.word.text.split(" "), both or ()):
            if T.norm(form) == T.norm(word):
                return said
    return None


def own_sentences(engine: Engine, fold: int, log: list | None = None) -> dict:
    """The held-out fold of the project's own sentences: as many for a rare reading as for the usual one, so the figure is
    about telling the readings apart, not about running text."""
    corpus = {w for w, ps in T.known_words().items() if len(ps) > 1}
    rs, links = [], Counter()
    for r in own.load()[0]:
        if r["fold"] != fold:
            continue
        toks = [t for s in engine.compile(r["text"]).sentences for t in View(s).tokens]
        k = own.locate(toks, r)
        if k < 0 and (both := _part(toks, r["word"])) is not None:        # «کشتی» in «کشتی گیر»
            sounds = _sounds(T.norm(r["word"]))
            if len(sounds) < 2:
                continue
            g = sound_of(sounds, r["phones"])
            rs.append({"ok": g >= 0 and g == sound_of(sounds, both), "word": r["word"], "phones": r["phones"], "usual": g == 0, "corpus": T.norm(r["word"]) in corpus, "text": r["text"], "known": g >= 0})
            continue
        g = curated(toks[k], r["phones"]) if k >= 0 else -1
        if k >= 0 and not toks[k].ambiguous:
            continue
        said = next((j for j, s in enumerate(toks[k].sounds) if any(toks[k].word.readings[x] is toks[k].word.reading for x in s.readings)), -1) if k >= 0 else -1
        ok = g >= 0 and g == said
        rs.append({"ok": ok, "word": r["word"], "phones": r["phones"], "usual": g == 0, "corpus": T.norm(r["word"]) in corpus, "text": r["text"], "known": g >= 0})
        if g >= 0 and r.get("ezafe") is not None:
            links[bool(toks[k].word.ezafe.value), bool(r["ezafe"])] += 1
        if not ok and log is not None:
            log.append(f"own\t{r['word']}\twant {r['phones']}\tgot {toks[k].word.reading.phones if k >= 0 and toks[k].word.reading else ''}\t{r['text']}")
    pick = lambda f: summary([r for r in rs if f(r)])
    return {"all": pick(lambda r: True), "always the usual reading would be right in": T.rate(sum(r["usual"] for r in rs), len(rs)),
            "words that HomoRich has homograph sentences for": pick(lambda r: r["corpus"]), "words that it has none for": pick(lambda r: not r["corpus"]),
            "the usual reading was meant": pick(lambda r: r["usual"]), "another reading was meant": pick(lambda r: not r["usual"]),
            "reading not in the lexicon": sum(not r["known"] for r in rs), "ezafe added / missed": f"{links[True, False]} / {links[False, True]} of {links[True, True] + links[False, True]} spoken",
            "_rows": rs}


def compounds(engine: Engine, rows: list[dict], log: list | None = None) -> dict:
    """The compounds of HomoRich («آهنگ‌ساز») written with a space: is an ezafe put between the parts where none is heard?"""
    words = T.vocabulary()
    n = added = 0
    for r in rows:
        toks = [(v, i) for v in (View(s) for s in engine.compile(r["g"]).sentences) for i in range(len(v))]
        text, cut = respaced(words, r["g"], toks)
        if not cut or len(toks) != len(r["pw"]):
            continue
        new = [t for s in engine.compile(text).sentences for t in View(s).tokens]
        pairs, at = [], 0
        for k in range(len(toks)):
            one = k in cut and at < len(new) and apart(new[at].word, new[at].word.reading.phones) is not None      # the lexer has joined it again
            pairs += [(k, None if one else at)] if k in cut else []
            at += 1 if one or k not in cut else 2
        if at != len(new):
            continue
        for k, at in pairs:
            if at is None:
                n += 1
                continue
            t, b = new[at], new[at + 1]
            if between(t, b, clean(r["pw"][k])) == 0:
                n += 1; added += bool(t.word.ezafe.value)
                if t.word.ezafe.value and log is not None:
                    log.append(f"ezafe in compound\t{r['src']}\t{t.form} {b.form}\tp={t.word.ezafe_p:.2f}\t{text}")
    return {"compounds written with a space, ezafe wrongly added": T.rate(added, n)}


def thresholds(links: list[tuple[float, bool]]) -> list[str]:
    """What another threshold for the ezafe would do. The engine takes 0.5."""
    out = []
    for at in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        tp = sum(p >= at and y for p, y in links)
        added, missed = sum(p >= at and not y for p, y in links), sum(p < at and y for p, y in links)
        out.append(f"at {at}: added {added}, missed {missed}, together {added + missed}; P {100 * tp / max(1, tp + added):.1f} R {100 * tp / max(1, tp + missed):.1f}")
    return out


def calibration(conf: list[tuple[float, bool]]) -> list[str]:
    edges = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0001]
    out, ece, n = [], 0.0, len(conf)
    for lo, hi in pairwise(edges):
        xs = [(p, ok) for p, ok in conf if lo <= p < hi]
        if xs:
            mean, acc = sum(p for p, _ in xs) / len(xs), sum(ok for _, ok in xs) / len(xs)
            ece += abs(mean - acc) * len(xs) / n
            out.append(f"p {lo:.2f}-{min(hi, 1):.2f}: says {100 * mean:.1f}%, right {T.rate(sum(ok for _, ok in xs), len(xs))}")
    return [*out, f"expected calibration error {100 * ece:.1f}% (n={n})"]


def latency(c: Compiler, texts: list[str]) -> dict:
    c.lexicon._base.cache_clear(); c.lexicon._known.cache_clear()
    def run():
        ms = []
        for t in texts:
            a = time.perf_counter(); c.compile(t); ms.append((time.perf_counter() - a) * 1000)
        ms.sort()
        return f"p50 {ms[len(ms) // 2]:.1f} ms, p95 {ms[int(len(ms) * 0.95)]:.1f} ms"
    cold = run()
    warm = run()
    laps: Counter = Counter()
    for t in texts:
        laps.update(dict(c.compile(t).trace))
    return {"first time a text is seen": cold, "again": warm, "mean per pass, ms": {k: round(v / len(texts), 2) for k, v in laps.items()}}


# ------------------------------------------------------------------------------------------------ main
def frozen(system, hr: list[T.Item], log: list | None = None) -> tuple[dict, list]:
    ch = homographs(system, T.challenge(), log)
    rows, items = T.sentencebench()
    sb = homographs(system, items, log)
    out = {f"challenge {k}": summary([r for r in ch if r["kind"] == k]) for k in ("seen", "unseen", "control")}
    out["challenge, verb items"] = summary([r for r in ch if r["target"] in T.VERBS])
    out["challenge, name-or-noun items"] = summary([r for r in ch if r["target"] in T.NAMES])
    out["challenge کشتی"] = summary([r for r in ch if r["target"] == "کشتی"])
    out["SentenceBench homographs"] = summary(sb)
    out |= {f"SentenceBench {k}": v for k, v in sentences(system, rows, log).items()}
    conf = [(r["p"], r["ok"]) for r in ch + sb if r["p"] is not None and r["kind"] != "control"]
    if hr:
        h = homographs(system, hr, log)
        out["HomoRich test, human-written homographs"] = summary(h)
        conf += [(r["p"], r["ok"]) for r in h if r["p"] is not None]
    return out, conf


def show(title: str, d: dict | list) -> None:
    print(f"\n== {title}")
    for k, v in d.items() if isinstance(d, dict) else ((None, x) for x in d):
        print(f"   {k}: {v}" if k else f"   {v}")
    sys.stdout.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--errors", type=Path)
    ap.add_argument("--shards", choices=("public", "all"), default="public")
    ap.add_argument("--data", type=Path, help="another data directory, e.g. with a cc0 shard built without the test rows of HomoRich")
    ap.add_argument("--structure", help="directory of the structural model")
    ap.add_argument("--off", default="", help="passes to leave out everywhere, separated by commas")
    ap.add_argument("--own-fold", type=int, default=4, help="fold of the own sentences to report, one that the tables were not trained on; -1: none")
    ap.add_argument("--limit", type=int, default=0, help="rows of each HomoRich part (0: all)")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--known-failures", action="store_true", help="write tests/golden/known_failures.txt and stop")
    a = ap.parse_args()
    c = Compiler.load(*([a.data] if a.data else []), structure=a.structure, shards=public_shards() if a.shards == "public" else None)
    print("lexicon shards:", ", ".join(s.info.name for s in c.lexicon.shards), "| structural model:", "on" if c.structure else "not installed")
    off = frozenset(x for x in a.off.split(",") if x)
    log: list = []
    e = Engine(c, off)
    cut = a.limit or None
    result: dict = {}
    cases = T.golden("dev_*.tsv")
    result["golden, development"] = golden(e, cases, log)
    if a.known_failures:
        (ROOT / "tests/golden/known_failures.txt").write_text("".join(x.split("\t")[2] + "\n" for x in log), "utf-8")
        print(len(log), "of", len(cases), "sentences are not yet right")
        return
    dev_rows = T.homorich_rows("dev")
    nat = lambda rows: [r for r in rows if r["src"] in ("ManaTTS", "CommonVoice") and r["al"]][:cut or 3000]
    d = running(e, nat(dev_rows), log)
    conf = d.pop("_conf")
    d |= compounds(e, [r for r in dev_rows if r["al"]][:cut or 12_000], log)
    result["ezafe threshold on running text, development"] = thresholds(d.pop("_links"))
    rs = homographs(e, T.homorich_items("dev")[:cut], log)
    d["human-written homographs"] = summary(rs)
    d |= by_group(rs)
    result["HomoRich development split"] = d
    result["calibration on running text, development"] = calibration(conf)
    if a.own_fold >= 0:
        d = own_sentences(e, a.own_fold, log)
        d.pop("_rows")
        result[f"own sentences, fold {a.own_fold}, held out"] = d
    for k, v in result.items():
        show(k, v)
    if not a.dev:
        hr = T.homorich_items("test")[:cut]
        out, conf = frozen(e, hr, log)
        rt = running(e, nat(T.homorich_rows("test")), log)
        conf_rt = rt.pop("_conf")
        rt.pop("_links")
        rt |= compounds(e, [r for r in T.homorich_rows("test") if r["al"]][:cut or 12_000], log)
        out |= {f"HomoRich test, running text, {k}": v for k, v in rt.items()}
        result["FROZEN sets"] = out
        result["calibration, homographs of the frozen sets"] = calibration(conf)
        result["calibration, ambiguous words of running text (test)"] = calibration(conf_rt)
        result["latency"] = latency(c, [r["g"] for r in nat(T.homorich_rows("test"))][:400])
        for k in list(result)[-4:]:
            show(k, result[k])
        if a.baselines:
            for name in ("proto", "proto_hy", "proto_hy_T4", "tiny"):
                p = T.scratch() / f"data/work/pred/{name}.jsonl"
                if p.exists():
                    out, _ = frozen(Recorded(p), [])
                    result[f"baseline {name}, same judge"] = out
                    show(f"baseline {name}, same judge", out)
    if a.ablate:
        table = {}
        hr = T.homorich_items("dev")[:1500]
        rows, items = T.sentencebench()
        for name in ("", *(s for s in SWITCHES if s != "prosody" and (s != "structure" or c.structure))):
            x = Engine(c, off | ({name} if name else frozenset()))
            g = golden(x, cases)["all"]
            line = {"golden": g, "HomoRich dev human homographs": summary(homographs(x, hr))}
            if not a.dev:
                ch = homographs(x, T.challenge())
                s = sentences(x, rows)
                line |= {"challenge seen": summary([r for r in ch if r["kind"] == "seen"]), "challenge unseen": summary([r for r in ch if r["kind"] == "unseen"]),
                         "SentenceBench homographs": summary(homographs(x, items)), "SentenceBench ezafe": s["ezafe P/R/F"], "audible word error": s["audible word error"]}
            table["without " + name if name else "all passes"] = line
            show("ablation: " + ("without " + name if name else "all passes"), line)
        result["ablation"] = table
    if a.errors:
        a.errors.write_text("\n".join(log), "utf-8")
        print(f"\n{len(log)} errors listed in {a.errors}")
    if a.json:
        a.json.write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    main()
