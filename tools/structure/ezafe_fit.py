"""The weights of the ezafe tagger inside the engine (meta.json: "ezafe_combiner"), measured with the real compiler.

  python tools/structure/ezafe_fit.py WEIGHTS_DIR --grid            # the "tune" part and 700 HomoRich dev rows
  python tools/structure/ezafe_fit.py WEIGHTS_DIR --set 0.4,1.0,1.0,-0.3   # write the weights: linear scorer, rules, model, bias
  python tools/structure/ezafe_fit.py WEIGHTS_DIR --report          # the "dev" part and other HomoRich dev rows; nothing is chosen on it

The rules of the grammar pass keep their own weight ("w_rules") and marks in the text stay hard, so the weights cannot be
taken from a regression outside the compiler. Take a point in the middle of the plateau, not the best cell: the tune part is small. Of
HomoRich only words count whose phones and ezafe flag agree: in a judged sample, 52 of 61 labels that broke this were wrong.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/eval"), str(ROOT / "tools/passes")]
import sets as T
from prep import gold
from public import public_shards

from pve.compiler import Compiler
from pve.passes.view import View
from pve.structure import StructuralModel


def count(pairs) -> list[int]:
    """[(said, label)] of one sentence -> added, missed, words, ezafes, sentence wrong"""
    added, missed = sum(1 for e, y in pairs if e and not y), sum(1 for e, y in pairs if y and not e)
    return [added, missed, len(pairs), sum(1 for _, y in pairs if y), int(added + missed > 0)]


def own(c: Compiler, rows: list[dict]) -> list[int]:
    out = [0] * 6
    for r in rows:
        pairs = [(bool(w.ezafe.value), bool(y)) for s, q in zip(c.compile(r["text"]).sentences, r["sents"]) for w, y in zip(s.words, q["y"]) if y >= 0]
        out = [a + b for a, b in zip(out, [*count(pairs), 1])]
    return out


def corpus(c: Compiler, rows: list[dict]) -> list[int]:
    out = [0] * 6
    for r in rows:
        tokens = [t for s in c.compile(r["g"]).sentences for t in View(s).tokens]
        if len(tokens) != len(r["pw"]):
            continue
        pairs = []
        for t, p, flag in zip(tokens, r["pw"], r["mw"]):
            y = gold(t, p)[1]
            if y >= 0 and t.word.ezafe_hard is None and int("1" in flag) == y:
                pairs.append((bool(t.word.ezafe.value), bool(y)))
        out = [a + b for a, b in zip(out, [*count(pairs), 1])]
    return out


def show(name: str, n: list[int]) -> None:
    added, missed, words, yes, wrong, all_ = n
    p, r = (yes - missed) / max(1, yes - missed + added), (yes - missed) / max(1, yes)
    print(f"  {name:22s} words {words} ezafes {yes} added {added} missed {missed} wrong {100 * (added + missed) / words:.2f} % "
          f"P {100 * p:.1f} R {100 * r:.1f} sentences right {100 * (1 - wrong / all_):.1f} % of {all_}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--own", default=os.environ.get("PVE_SCRATCH", "") + "/work/structure/own_ezafe.json")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--set", default="")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    path = Path(a.weights) / "meta.json"
    if a.set:
        e, r, m, b = map(float, a.set.split(","))
        meta = json.loads(path.read_text("utf-8"))
        meta["ezafe_combiner"] = {"w_engine": e, "w_rules": r, "w_model": m, "w_link": 0.0, "bias": b}
        meta.pop("ezafe_combiner_without_tree", None)
        path.write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
    if not (a.grid or a.report):
        return
    c = Compiler.load(structure="", shards=public_shards())
    base, model = c.weights["base"], StructuralModel(a.weights)
    rows = json.loads(Path(a.own).read_text("utf-8"))
    hr = [r for r in T.homorich_rows("dev") if r["al"] and r["src"] in ("ManaTTS", "CommonVoice") and r["mw"] and len(r["mw"]) == len(r["pw"])]
    if a.grid:
        tune = [r for r in rows if r["part"] == "tune"]
        c.structure = model
        for e, r, m, b in itertools.product((0.3, 0.5), (0.7, 1.0), (0.7, 1.0), (-0.6, -0.3, 0.0)):
            c.weights["structure"] = base.with_model(model.meta | {"ezafe_combiner": {"w_engine": e, "w_rules": r, "w_model": m, "w_link": 0.0, "bias": b}})
            print("linear", e, "rules", r, "model", m, "bias", b)
            show("tune", own(c, tune))
            show("corpus", corpus(c, hr[:700]))
    if a.report:
        for name, s in (("without the model", None), ("with the model", model)):
            c.structure = s
            c.weights["structure"] = base.with_model(model.meta)
            print(name)
            for kind in sorted({r["id"][:2] == "e4" for r in rows}):
                show("held out, " + ("colloquial" if kind else "written"), own(c, [r for r in rows if r["part"] == "dev" and (r["id"][:2] == "e4") == kind]))
            show("corpus", corpus(c, hr[700:2200]))


if __name__ == "__main__":
    main()
