"""The engine with and without the structural model on the development split, per group, through the compiler.

  python tools/structure/groups.py WEIGHTS_DIR [--ndev 2500] [--shards public|all]

The model is loaded the way the product loads it (Compiler.load(structure=...), weights from meta.json:
"reading_weight", "ezafe_combiner"); "without" is the same compiler with the pass switched off. Reported with 95%
intervals: ambiguous words of running text (all, verb forms, names, by how clear the prior is, by complete
glosses), ezafe added and missed, human-written homograph rows, golden sentences; then the paired changes and the
ten words the model makes worse most often. --details FILE gets one JSON line per changed word with the evidence of
both sounds, to find the cause. Development rows only: HomoRich dev and tests/golden/dev_*.tsv.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/eval"), str(ROOT / "tools/passes")]
spec = importlib.util.spec_from_file_location("eval_run", ROOT / "tools/eval/run.py")
assert spec is not None and spec.loader is not None
RUN = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RUN)
T = RUN.T
from doubt import undecided
from prep import gold
from public import public_shards

from pve.compiler import Compiler, Options
from pve.passes.view import View, sound_of
from pve.structure import features as F

OFF, ON = Options(off=frozenset({"structure"})), Options(off=frozenset())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--ndev", type=int, default=2500)
    ap.add_argument("--shards", choices=("public", "all"), default="public")
    ap.add_argument("--details", default="")
    a = ap.parse_args()
    c = Compiler.load(structure=a.weights, shards=public_shards() if a.shards == "public" else None)
    if c.structure is None:
        sys.exit("the structural model did not load")
    rows = [r for r in T.homorich_rows("dev") if r["src"] in ("ManaTTS", "CommonVoice") and r["al"]][: a.ndev]
    G = collections.defaultdict(lambda: [0, 0, 0])            # group -> right without, right with, n
    ez = {"without": [0, 0, 0], "with": [0, 0, 0]}            # added, missed, right ezafes
    n_ez = 0
    worse, better, seen = collections.Counter(), collections.Counter(), collections.Counter()
    details: list[dict] = []
    ez_pairs = []                                              # per sentence: added and missed without, the same with the model

    def note(kind, text, t0, t1, g):
        """what each kind of evidence says about the right sound and about the one chosen with the model"""
        def of(t, k):
            r = [t.word.readings[j] for j in t.sounds[k].readings]
            keys = {x for y in r for x in y.scores if x != "posterior"}
            return {"phones": t.sounds[k].key, "gloss": r[0].sense, "pos": r[0].pos} | {x: round(max(y.scores.get(x, 0.0) for y in r), 2) for x in sorted(keys)}
        k0, k1 = (sound_of(t.sounds, t.word.reading.phones) for t in (t0, t1))
        details.append({"set": kind, "word": t0.form, "text": text, "worse": k0 == g, "right": of(t1, g), "without": of(t1, k0) if k0 >= 0 else None, "with": of(t1, k1) if k1 >= 0 else None})
    for r in rows:
        us = [c.compile(r["g"], o) for o in (OFF, ON)]
        tk = [[t for s in u.sentences for t in View(s).tokens] for u in us]
        if len(tk[0]) != len(r["pw"]) or len(tk[1]) != len(r["pw"]):
            continue
        ez_pairs.append([0, 0, 0, 0])
        for t0, t1, pw in zip(tk[0], tk[1], r["pw"]):
            g, e = gold(t0, pw)
            if e >= 0 and t0.word.ezafe_hard is None:
                n_ez += e
                for b, (name, t) in enumerate((("without", t0), ("with", t1))):
                    p = bool(t.word.ezafe.value)
                    ez_pairs[-1][2 * b] += p and not e
                    ez_pairs[-1][2 * b + 1] += (not p) and bool(e)
                    ez[name][0] += p and not e
                    ez[name][1] += (not p) and bool(e)
                    ez[name][2] += p and bool(e)
            if g < 0 or len(t0.sounds) < 2 or undecided([s.key for s in t0.sounds], [s.lex for s in t0.sounds], g):
                continue
            ok = [sound_of(t.sounds, t.word.reading.phones) == g for t in (t0, t1)]
            rs = t0.word.readings
            pos = {rs[j].pos for j in t0.sounds[g].readings}
            lex = sorted((s.lex for s in t0.sounds), reverse=True)
            gap = lex[0] - lex[1]
            names = ["ambiguous words, all",
                     "  verb forms" if pos & {"VERB", "AUX"} else "  names" if "PROPN" in pos else "  other words",
                     "  prior clear (4 nats or more)" if gap >= 4 else "  prior fairly clear (1.5 to 4)" if gap >= 1.5 else "  prior open (under 1.5)",
                     "  every sound has a gloss" if all(F.sense_flags(rs, [s.readings for s in t0.sounds])) else "  a gloss is missing"]
            for nm in names:
                G[nm][0] += ok[0]
                G[nm][1] += ok[1]
                G[nm][2] += 1
            seen[t0.form] += 1
            if ok[0] != ok[1]:
                note("running", r["g"], t0, t1, g)
            if ok[0] and not ok[1]:
                worse[t0.form] += 1
            if ok[1] and not ok[0]:
                better[t0.form] += 1
    print(f"== running text, HomoRich dev ({len(rows)} rows); without the model | with the model")
    for nm in sorted(G, key=lambda k: (k.startswith("  "), k)):
        k0, k1, n = G[nm]
        print(f"{nm:34s} {T.rate(k0, n)} | {T.rate(k1, n)}")
    print(f"paired: the model makes {sum(better.values())} words right and {sum(worse.values())} wrong")
    for name, (add, miss, tp) in ez.items():
        print(f"ezafe {name:8s} added {add}, missed {miss}, together {add + miss} of {n_ez} ezafes; P {100 * tp / max(1, tp + add):.1f} R {100 * tp / max(1, tp + miss):.1f}")
    x = np.array(ez_pairs)
    pick = np.random.default_rng(0).integers(0, len(x), (2000, len(x)))
    change = x[:, 2:] - x[:, :2]
    for name, col in (("added", change[:, 0]), ("missed", change[:, 1]), ("together", change.sum(1))):
        lo, hi = np.percentile(col[pick].sum(1), [2.5, 97.5])
        print(f"  change of ezafes {name}: {col.sum():+d} [{lo:+.0f}, {hi:+.0f}] (95 %, resampling sentences)")
    print("the ten words made better most often (better / worse / occurrences):",
          ", ".join(f"{w} {k}/{worse[w]}/{seen[w]}" for w, k in better.most_common(10)) or "none")
    print("the ten words made worse most often (worse / better / occurrences):",
          ", ".join(f"{w} {k}/{better[w]}/{seen[w]}" for w, k in worse.most_common(10)) or "none")
    speech = Path(T.scratch()) / "data/speech/labels_dev.jsonl"
    if speech.exists():                                        # what people really say: readings and ezafes heard in recordings
        by = collections.defaultdict(list)
        for line in filter(None, speech.read_text("utf-8").split("\n")):
            d = json.loads(line)
            if d.get("weight", 1.0) >= 0.8:
                by[d["text"]].append(d)
        E, R, n_e, n_r, lost = [[0, 0], [0, 0]], [0, 0], 0, 0, 0
        for text, labels in by.items():
            tk = [[t for s in c.compile(text, o).sentences for t in View(s).tokens] for o in (OFF, ON)]
            for d in labels:
                ts = [x[d["word"]] if d["word"] < len(x) else None for x in tk]
                if ts[0] is None or ts[1] is None or d["spelling"] not in (ts[0].form, ts[0].word.text):
                    lost += 1
                    continue
                if d.get("ezafe") in (0, 1) and ts[0].word.ezafe_hard is None:
                    n_e += d["ezafe"]
                    for b, t in enumerate(ts):
                        said = bool(t.word.ezafe.value)
                        E[b][0] += said and not d["ezafe"]
                        E[b][1] += (not said) and bool(d["ezafe"])
                if d.get("reading") and len(ts[0].sounds) > 1 and (g := sound_of(ts[0].sounds, d["reading"])) >= 0:
                    n_r += 1
                    for b, t in enumerate(ts):
                        R[b] += sound_of(t.sounds, t.word.reading.phones) == g
        print(f"== speech, labels heard in recordings ({lost} not matched to a word): readings {T.rate(R[0], n_r)} | {T.rate(R[1], n_r)}")
        print(f"  ezafe of {n_e}: added {E[0][0]} | {E[1][0]}, missed {E[0][1]} | {E[1][1]}, together {sum(E[0])} | {sum(E[1])}")
    items = T.homorich_items("dev")[: a.ndev]
    res = [RUN.homographs(RUN.Engine(c, o.off), items) for o in (OFF, ON)]
    k = [sum(x["ok"] for x in r) for r in res]
    print(f"== human-written homograph rows: {T.rate(k[0], len(items))} | {T.rate(k[1], len(items))}; paired: "
          f"{sum(y['ok'] and not x['ok'] for x, y in zip(*res))} made right, {sum(x['ok'] and not y['ok'] for x, y in zip(*res))} made wrong")
    for name, one in RUN.by_group(res[0]).items():
        print(f"  {name}: {one} | {RUN.by_group(res[1])[name]}")
    own = Path(T.scratch()) / "work/structure/own_dev.json"
    if own.exists():
        O = collections.defaultdict(lambda: [0, 0, 0])
        for d in json.loads(own.read_text("utf-8")):
            pair = []
            for o in (OFF, ON):
                toks = [t for s in c.compile(d["s"], o).sentences for t in View(s).tokens]
                hits = [t for t in toks if t.form.replace(F.ZW, "") == d["target"].replace(F.ZW, "")]
                pair.append(hits[d["occurrence"]] if len(hits) > d["occurrence"] else None)
            t0, t1 = pair
            if t0 is None or t1 is None or (g := sound_of(t0.sounds, d["gold"])) < 0:
                continue
            ok = [sound_of(t.sounds, t.word.reading.phones) == g for t in (t0, t1)]
            top = max(range(len(t0.sounds)), key=lambda k: t0.sounds[k].lex)
            full = all(F.sense_flags(t0.word.readings, [s.readings for s in t0.sounds]))
            for nm in ("written development sentences, all", f"  from {d['source']}", "  the usual reading is right" if top == g else "  a rarer reading is right",
                       "  every sound has a gloss" if full else "  a gloss is missing"):
                O[nm][0] += ok[0]
                O[nm][1] += ok[1]
                O[nm][2] += 1
            if ok[0] != ok[1]:
                note("written", d["s"], t0, t1, g)
        for nm in sorted(O, key=lambda k: (k.startswith("  "), k)):
            print(f"{'== ' if nm[0] != ' ' else ''}{nm:34s} {T.rate(O[nm][0], O[nm][2])} | {T.rate(O[nm][1], O[nm][2])}")
    clean = Path(T.scratch()) / "data/work/homorich_dev_judged150.jsonl"
    if clean.exists():
        rowsj = [json.loads(x) for x in clean.read_text("utf-8").split("\n") if x.strip()]
        fold = lambda p: p.replace("?", "")
        out = []
        for o in (OFF, ON):
            ok = 0
            for x in (x for x in rowsj if x["scored"]):
                toks = [t for s in c.compile(x["text"], o).sentences for t in View(s).tokens]
                i = T.find([t.form for t in toks], x["target"])
                ok += i is not None and fold(toks[i].word.reading.phones) in [fold(y) for y in x["accept"]]
            out.append(ok)
        print(f"== judged former errors (139 rows, both readings accepted where both are right): {out[0]} | {out[1]}")
    if a.details:
        Path(a.details).write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in details), "utf-8")
    cases = T.golden("dev_*.tsv")
    g = [RUN.golden(RUN.Engine(c, o.off), cases)["all"] for o in (OFF, ON)]
    print(f"== golden dev sentences: {g[0]} | {g[1]}")


if __name__ == "__main__":
    main()
