"""The engine with and without the structural model on the development split, per group, through the compiler.

  python tools/structure/groups.py WEIGHTS_DIR [--ndev 2500] [--shards public|all]

The model is loaded the way the product loads it (Compiler.load(structure=...), weights from meta.json:
"reading_weight", "ezafe_combiner"); "without" is the same compiler with the pass switched off. Reported with 95%
intervals: ambiguous words of running text (all, verb forms, names, by how clear the prior is, by complete
glosses), ezafe added and missed, human-written homograph rows, golden sentences; then the paired changes and the
ten words the model makes worse most often. Development rows only: HomoRich dev and tests/golden/dev_*.tsv.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/eval"), str(ROOT / "tools/passes")]
spec = importlib.util.spec_from_file_location("eval_run", ROOT / "tools/eval/run.py")
RUN = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RUN)
T = RUN.T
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
    a = ap.parse_args()
    c = Compiler.load(structure=a.weights, shards=public_shards() if a.shards == "public" else None)
    if c.structure is None:
        sys.exit("the structural model did not load")
    rows = [r for r in T.homorich_rows("dev") if r["src"] in ("ManaTTS", "CommonVoice") and r["al"]][: a.ndev]
    G = collections.defaultdict(lambda: [0, 0, 0])            # group -> right without, right with, n
    ez = {"without": [0, 0, 0], "with": [0, 0, 0]}            # added, missed, right ezafes
    n_ez = 0
    worse, better, seen = collections.Counter(), collections.Counter(), collections.Counter()
    for r in rows:
        us = [c.compile(r["g"], o) for o in (OFF, ON)]
        tk = [[t for s in u.sentences for t in View(s).tokens] for u in us]
        if len(tk[0]) != len(r["pw"]) or len(tk[1]) != len(r["pw"]):
            continue
        for t0, t1, pw in zip(tk[0], tk[1], r["pw"]):
            g, e = gold(t0, pw)
            if e >= 0 and t0.word.ezafe_hard is None:
                n_ez += e
                for name, t in (("without", t0), ("with", t1)):
                    p = bool(t.word.ezafe.value)
                    ez[name][0] += p and not e
                    ez[name][1] += (not p) and bool(e)
                    ez[name][2] += p and bool(e)
            if g < 0 or len(t0.sounds) < 2:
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
    print("the ten words made worse most often (worse / better / occurrences):",
          ", ".join(f"{w} {k}/{better[w]}/{seen[w]}" for w, k in worse.most_common(10)) or "none")
    items = T.homorich_items("dev")[: a.ndev]
    res = [RUN.homographs(RUN.Engine(c, o.off), items) for o in (OFF, ON)]
    k = [sum(x["ok"] for x in r) for r in res]
    print(f"== human-written homograph rows: {T.rate(k[0], len(items))} | {T.rate(k[1], len(items))}; paired: "
          f"{sum(y['ok'] and not x['ok'] for x, y in zip(*res))} made right, {sum(x['ok'] and not y['ok'] for x, y in zip(*res))} made wrong")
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
    cases = T.golden("dev_*.tsv")
    g = [RUN.golden(RUN.Engine(c, o.off), cases)["all"] for o in (OFF, ON)]
    print(f"== golden dev sentences: {g[0]} | {g[1]}")


if __name__ == "__main__":
    main()
