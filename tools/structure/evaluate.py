"""Calibrate (development split only) and evaluate a structural model inside the engine.

  python tools/structure/evaluate.py WEIGHTS_DIR --calibrate          # temperatures, prior weights, fusion weights: dev only
  python tools/structure/evaluate.py WEIGHTS_DIR --frozen [--shards all] [--name X]

Everything goes through the real compiler (text front end, lexicon, linear scorers, search) and the judge of
tools/eval (same items, same counting as the baselines). The structural model is called after the linear scorers.
Systems compared on identical items:
    lex            the lexicon prior alone
    linear         prior + the two linear scorers (word, shape), no rules
    net            prior + the network alone (no linear scorer inside), no rules
    net+linear     the model as trained: prior + network correction + linear scorers with its own weights, no rules
    linear+corr    `linear` + the gated correction as it is written to the IR
    engine         the engine without the structural model (all its passes and rules)
    engine+model   the engine with the structural model added (fusion weights fitted on the development split)
The frozen sets (challenge, SentenceBench, HomoRich test) are only read with --frozen and never used to fit anything.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve(); ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/eval"), str(ROOT / "tools/passes")]
spec = importlib.util.spec_from_file_location("eval_run", ROOT / "tools/eval/run.py")
assert spec is not None and spec.loader is not None
RUN = importlib.util.module_from_spec(spec); spec.loader.exec_module(RUN)
T = RUN.T
from doubt import undecided
from public import public_shards

from pve.compiler import Compiler, Options
from pve.passes.search import Weights
from pve.passes.view import View
from pve.structure import StructuralModel

ap = argparse.ArgumentParser()
ap.add_argument("weights")
ap.add_argument("--calibrate", action="store_true")
ap.add_argument("--frozen", action="store_true")
ap.add_argument("--quick", action="store_true", help="with --calibrate: fit the gate and stop")
ap.add_argument("--shards", choices=("public", "all"), default="public")
ap.add_argument("--name", default="")
ap.add_argument("--ndev", type=int, default=2500)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
S = T.scratch(); OUT = S / "work/structure/eval"; OUT.mkdir(parents=True, exist_ok=True)
name = a.name or Path(a.weights).name


def engine(sm):
    """the compiler with the structural model (it is called after the linear scorers by the compiler itself)"""
    c = Compiler.load(structure="", shards=public_shards() if a.shards == "public" else None)
    c.ms_structure = []
    if sm is not None:
        inner = sm.annotate
        def annotate(sentence, view=None):
            t = time.perf_counter(); r = inner(sentence, view); c.ms_structure.append((time.perf_counter() - t) * 1000); return r
        sm.annotate = annotate
    c.structure = sm
    return c


def profile(base: Weights, reading=None, ezafe=None, **kw):
    w = copy.deepcopy(base)
    if reading is not None: w.reading = reading
    if ezafe is not None: w.ezafe = ezafe
    for k, v in kw.items(): setattr(w, k, v)
    return w


NO_RULES = frozenset({"grammar", "collocation", "document"})
sm = StructuralModel(a.weights, totals=True)
c = engine(sm)
base = c.weights["base"]
meta_path = Path(a.weights) / "meta.json"
meta = json.loads(meta_path.read_text("utf-8"))


def systems():
    f = meta.get("fusion", {"reading": dict(base.reading, structure=1.0), "ezafe": dict(base.ezafe, structure=0.0), "ezafe_bias": base.ezafe_bias})
    lin = {"lex": base.reading.get("lex", 1.0), "word": base.reading.get("word", 1.0), "shape": base.reading.get("shape", 1.0)}
    return {
        "lex": (profile(base, {"lex": 1.0}, temperature=1.0), NO_RULES | {"structure"}),
        "linear": (profile(base, lin), NO_RULES | {"structure"}),
        "linear+corr": (profile(base, dict(lin, structure=f["reading"].get("structure", 1.0))), NO_RULES),
        "net": (profile(base, {"structure_net": 1.0}, {"structure": 1.0}, ezafe_bias=0.0, temperature=1.0), NO_RULES),
        "net+linear": (profile(base, {"structure_total": 1.0}, {"structure": 1.0}, ezafe_bias=0.0, temperature=1.0), NO_RULES),
        "engine": (base, frozenset({"structure"})),
        "engine+model": (profile(base, f["reading"], f["ezafe"], ezafe_bias=f["ezafe_bias"]), frozenset()),
    }


def use(w, off):
    c.weights["structure"] = w; c.weights["base"] = w
    return RUN.Engine(c, off)


def dev_sets():
    rows = T.homorich_rows("dev")
    nat = [r for r in rows if r["src"] in ("ManaTTS", "CommonVoice") and r["al"]][: a.ndev]
    return nat, T.homorich_items("dev")[: a.ndev], T.golden("dev_*.tsv")


def dev_score(e, nat, items, cases):
    d = RUN.running(e, nat); d.pop("_conf")
    h = RUN.homographs(e, items); g = RUN.golden(e, cases)["all"]
    return d, sum(r["ok"] for r in h), len(h), g


def num(s):                       # "93.1% (k/n) [..]" -> k, n
    k, n = s.split("(")[1].split(")")[0].split("/")
    return int(k), int(n)


if a.calibrate:
    from prep import gold

    from pve.passes.view import sound_of
    from pve.structure import features as F
    nat, items, cases = dev_sets()
    heldw = set(meta.get("heldout") or [])
    cur = [(it, "held" if it.target in heldw else "curated") for src in ("human", "GPT-4o", "GPTInformal") for it in T.homorich_items("dev", src)]
    cur = [x for x in cur if x[1] == "held"][:1500] + [x for x in cur if x[1] == "curated"][: a.ndev]
    WR = {k: x for k, x in base.reading.items() if k != "structure"}      # the engine as it ships, all its passes
    KINDS = ("running", "curated", "held", "own")
    REC: list[tuple] = []                                           # (kind, form, bucket, score of the engine without the model [n], raw correction [n], gold, share of collocation [n])
    EZ = []; EY = []
    def records(u, want):                              # want(view token number) -> (gold sound, kind) or None
        k = 0
        for s in u.sentences:
            v = View(s)
            for t in v.tokens:
                g = want(k, t); k += 1
                if g is None or len(t.sounds) < 2 or t.form == "و": continue
                if g[1] == "running" and undecided([x.key for x in t.sounds], [x.lex for x in t.sounds], g[0]): continue
                rs = t.word.readings; cs = []; z = []; raw = []; col = []
                has = F.sense_flags(rs, [x.readings for x in t.sounds])
                for snd, h in zip(t.sounds, has):
                    r0 = rs[snd.readings[0]]; pos, _reg, gl, fe = F.describe([rs[j] for j in snd.readings])
                    cs.append(type("C", (), {"phones": snd.key, "word": r0.scores.get("word"), "gloss": gl, "pos": pos, "feats": fe, "lex": snd.lex, "sense": h, "form": t.form}))
                    z.append(float(np.logaddexp.reduce([sum(x * rs[j].scores.get(k, 0.0) for k, x in WR.items()) for j in snd.readings])))
                    raw.append(r0.scores.get("structure_raw", 0.0)); col.append(WR.get("collocation", 0.0) * r0.scores.get("collocation", 0.0))
                REC.append((g[1], t.form, sm.bucket(F.stream(s)[t.at], cs), np.array(z), np.array(raw), g[0], np.array(col)))
    for r in nat:
        u = c.compile(r["g"], Options(off=frozenset()))
        toks = [t for s in u.sentences for t in View(s).tokens]
        if len(toks) != len(r["pw"]): continue
        gl = [gold(t, p) for t, p in zip(toks, r["pw"])]  # type: ignore[operator]
        for t, (g, ez) in zip(toks, gl):
            if ez >= 0 and t.word.ezafe_hard is None and "structure" in t.word.ezafe_logit:
                EZ.append(t.word.ezafe_logit["structure"] * sm.ez_T - sm.ez_b); EY.append(ez)
        records(u, lambda k, t, gl=gl: (gl[k][0], "running") if gl[k][0] >= 0 else None)
    for it, kind in cur:
        u = c.compile(it.text, Options(off=frozenset()))
        toks = [t for s in u.sentences for t in View(s).tokens]
        i = T.find([t.form for t in toks], it.target)
        if i is None: continue
        g = sound_of(toks[i].sounds, it.golds[0])
        if g < 0:
            g = next((j for j, sd in enumerate(toks[i].sounds) if T.judge(sd.key, it.variants, it.golds)), -1)
        if g >= 0: records(u, lambda k, t, i=i, g=g, kind=kind: (g, kind) if k == i else None)
    own_dev = S / "work/structure/own_dev.json"          # written sentences set aside by prep_own.py: words HomoRich hardly covers
    for d in json.loads(own_dev.read_text("utf-8")) if own_dev.exists() else []:
        u = c.compile(d["s"], Options(off=frozenset()))
        toks = [t for s in u.sentences for t in View(s).tokens]
        hits = [i for i, t in enumerate(toks) if t.form.replace(F.ZW, "") == d["target"].replace(F.ZW, "")]
        if len(hits) <= d["occurrence"]: continue
        i = hits[d["occurrence"]]; g = sound_of(toks[i].sounds, d["gold"])
        if g >= 0: records(u, lambda k, t, i=i, g=g: (g, "own") if k == i else None)
    print("records", {k: sum(r[0] == k for r in REC) for k in KINDS}, flush=True)
    (OUT / f"{name}_dev_records.pkl").write_bytes(__import__("pickle").dumps(REC))
    # ---- the gate: how much of the correction to apply for each kind of decision. The largest gain in log-likelihood, each
    # group of rows weighing the same, among the settings under which no group has significantly more rows spoiled than put right
    GRID = (0.0, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0)
    def stats(recs, alpha):
        ok = nll = 0.0
        for _, _, _, z, raw, g, _ in recs:
            x = z + alpha * raw; x = x - x.max(); ok += int(np.argmax(x) == g); nll -= x[g] - np.log(np.exp(x).sum())
        return ok, nll
    def spoiled(recs, alpha):                          # one-sided sign test at 5 %, for any number of rows
        d = [int(np.argmax(z + alpha * raw) == g) - int(np.argmax(z) == g) for _, _, _, z, raw, g, _ in recs]
        up, down = d.count(1), d.count(-1)
        return down > up and down - up > 1.64 * (up + down) ** 0.5
    key = sm.gate_key                                  # the letters are explained at `bucket` of the model
    def fit(recs):
        gate = {}
        for b in sorted({key(r[2]) for r in recs}):
            # by design: where the prior is 4 nats clear, or a sound has no gloss to compare, the correction stays out
            if b.endswith("P2") or "C0" in b: gate[b] = 0.0; continue
            rb = [r for r in recs if key(r[2]) == b]; kinds = sorted({r[0] for r in rb})
            n = {k: sum(r[0] == k for r in rb) for k in kinds}
            per = {k: [stats([r for r in rb if r[0] == k], al) for al in GRID] for k in kinds}
            best, best_v = 0.0, 0.0
            for j, al in enumerate(GRID[1:], 1):
                if any(spoiled([r for r in rb if r[0] == k], al) for k in kinds): continue
                v = sum((per[k][0][1] - per[k][j][1]) / n[k] for k in kinds if n[k] >= 30)
                if v > best_v: best, best_v = al, v
            gate[b] = best
        return gate
    forms = sorted({r[1] for r in REC}); fold = {w: __import__("zlib").crc32(w.encode()) % 5 for w in forms}
    cv = {k: [0, 0, 0] for k in KINDS}
    for f in range(5):                                 # folds over WORDS: the gate is fitted on other words than it is tested on
        g_ = fit([r for r in REC if fold[r[1]] != f])
        for r in (r for r in REC if fold[r[1]] == f):
            cv[r[0]][0] += stats([r], 0.0)[0]; cv[r[0]][1] += stats([r], g_.get(key(r[2]), 0.0))[0]; cv[r[0]][2] += 1
    gate = fit(REC)
    meta["gate"] = gate
    meta["gate_cv"] = {k: f"engine {100 * v[0] / max(1, v[2]):.2f}% -> with gated correction {100 * v[1] / max(1, v[2]):.2f}% (n={v[2]}, 5 folds over words)" for k, v in cv.items()}
    print("gate", gate); print("gate, cross-validated over words:", json.dumps(meta["gate_cv"], indent=1))
    for b in sorted(gate):
        rb = [r for r in REC if key(r[2]) == b]
        print("  ", b, "gate", gate[b], {k: f"n={len(x)} engine {100 * stats(x, 0)[0] / len(x):.1f} raw {100 * stats(x, 1.0)[0] / len(x):.1f} gated {100 * stats(x, gate[b])[0] / len(x):.1f}"
                                    for k in KINDS for x in [[r for r in rb if r[0] == k]] if x})
    meta["gate_dev"] = {k: f"engine {100 * np.mean([stats([r], 0)[0] for r in REC if r[0] == k]):.2f}% -> with gated correction {100 * np.mean([stats([r], gate[key(r[2])])[0] for r in REC if r[0] == k]):.2f}% (n={sum(r[0] == k for r in REC)})" for k in KINDS if any(r[0] == k for r in REC)}
    print("gate on all dev records:", meta["gate_dev"])
    for part in (1.0, 0.75, 0.5, 0.25, 0.0):           # the collocation pass knows the surrounding words too: is all of it still needed?
        sub = [(*r[:3], r[3] - (1 - part) * r[6], *r[4:]) for r in REC]
        print(f"   collocation x {part}:", {k: "accuracy without / with the model {:.2f} / {:.2f}, nll {:.3f} / {:.3f}".format(
            *(100 * np.mean([stats([r], g(r))[0] for r in sub if r[0] == k]) for g in (lambda r: 0.0, lambda r: gate[key(r[2])])),
            *(np.mean([stats([r], g(r))[1] for r in sub if r[0] == k]) for g in (lambda r: 0.0, lambda r: gate[key(r[2])]))) for k in KINDS if any(r[0] == k for r in REC)})
    if a.quick: meta_path.write_text(json.dumps(meta, ensure_ascii=False), "utf-8"); sys.exit(0)
    # ---- ezafe: temperature and bias
    ez = np.array(EZ); ey = np.array(EY)
    def bce(T_, b):
        z = (ez + b) / T_; return float(np.mean(np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0) - ey * z))
    best = min((bce(T_, b), T_, b) for T_ in (0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0) for b in np.arange(-2, 2.01, 0.25))
    meta["ezafe_temperature"], meta["ezafe_bias"] = best[1], float(best[2])
    pred = (ez + best[2]) > 0; tp = (pred & (ey == 1)).sum()
    print(f"ezafe head alone: T={best[1]} bias={best[2]:.2f} dev P {100 * tp / max(1, pred.sum()):.1f} R {100 * tp / max(1, (ey == 1).sum()):.1f} n={len(ey)}")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
    sm = StructuralModel(a.weights, totals=True); c = engine(sm); base = c.weights["base"]
    # ---- a proposal for weights.json: the weight of the correction and of the ezafe head inside the whole engine
    def run(w):
        d, k, n, g = dev_score(use(w, frozenset()), nat, items, cases)
        ak, an = num(d["ambiguous words right"]); _P, _R, F_ = (float(x) for x in d["ezafe P/R/F"].split(" / "))
        return ak / an, k / n, F_, g, d["ezafe P/R/F"]
    res = []
    for ws in (0.0, 1.0):                              # the gate already carries the scale
        x = run(profile(base, dict(base.reading, structure=ws), dict(base.ezafe, structure=0.0)))
        res.append((x[0] + x[1], -ws, x)); print(f"reading: structure weight {ws}: ambiguous {100 * x[0]:.2f} human homographs {100 * x[1]:.2f} | {x[3]}", flush=True)
    ws = -max(res)[1]
    rd = dict(base.reading, structure=ws); ezr = []
    for we in (0.0, 0.3, 0.6, 1.0):
        x = run(profile(base, rd, dict(base.ezafe, structure=we))); ezr.append((x[2], -we)); print(f"ezafe: structure weight {we}: P/R/F {x[4]} | {x[3]}", flush=True)
    we = -max(ezr)[1]
    meta["reading_weight"] = ws                         # read by Weights.with_model when the engine loads the model
    meta["fusion"] = {"reading": rd, "ezafe": dict(base.ezafe, structure=we), "ezafe_bias": base.ezafe_bias,
                      "note": "proposal for weights.json, profile structure; fitted on HomoRich dev and golden dev; the passes developer owns the final fit"}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
    print("fusion proposal", json.dumps(meta["fusion"], ensure_ascii=False))

result = {"weights": a.weights, "shards": a.shards, "meta": {k: meta.get(k) for k in ("step", "gate", "gate_cv", "ezafe_temperature", "ezafe_bias", "fusion", "linear_weights")}}
nat, items, cases = dev_sets()
print("\n== development split (HomoRich dev, golden dev)")
for nm, (w, off) in systems().items():
    d, k, n, g = dev_score(use(w, off), nat[: a.limit or None], items[: a.limit or None], cases)
    result[f"dev {nm}"] = {"ambiguous": d["ambiguous words right"], "human homographs": T.rate(k, n), "ezafe": d["ezafe P/R/F"], "golden": g}
    print(f"   {nm:13s} ambiguous words {d['ambiguous words right']} | human homographs {T.rate(k, n)} | ezafe P/R/F {d['ezafe P/R/F']} | golden {g}", flush=True)

own = [T.Item(d["s"], d["target"], [d["gold"]], d["variants"], d["group"]) for d in json.loads((S / "work/structure/own_test.json").read_text("utf-8"))] if (S / "work/structure/own_test.json").exists() else []
held = set(meta.get("heldout") or [])
held_items = [it for src in ("human", "GPT-4o", "GPTInformal") for it in T.homorich_items("dev", src) if it.target in held][:800]
if own or held_items:
    print("\n== words without training sentences (own-written test sentences: T = word has own training sentences, Z = none at all; held = HomoRich words held out of this run)")
    for nm, (w, off) in systems().items():
        e = use(w, off); line = []
        for grp, its in (("T", [i for i in own if i.kind == "T"]), ("Z", [i for i in own if i.kind == "Z"]), ("held", held_items)):
            if its:
                rs = RUN.homographs(e, its); result[f"own {grp} {nm}"] = RUN.summary(rs); line.append(f"{grp} {RUN.summary(rs)}")
        print(f"   {nm:13s} " + " | ".join(line), flush=True)

if a.frozen:
    hr = T.homorich_items("test")[: a.limit or None]
    per = {}
    for nm, (w, off) in systems().items():
        log: list[str] = []
        out, conf = RUN.frozen(use(w, off), hr, log)
        per[nm] = out; result[f"frozen {nm}"] = out
        result[f"calibration {nm}"] = RUN.calibration(conf)
        (OUT / f"{name}_{a.shards}_{nm.replace('+', '_')}_errors.txt").write_text("\n".join(log), "utf-8")
        print(f"\n== FROZEN, {nm}")
        for k, v in out.items(): print(f"   {k}: {v}")
        for line in result[f"calibration {nm}"]: print("   calibration:", line)
        sys.stdout.flush()
    # latency of the model itself, one thread
    texts = [r["g"] for r in T.homorich_rows("test") if r["src"] in ("ManaTTS", "CommonVoice")][:300]
    e = use(*systems()["engine+model"]); c.ms_structure.clear()
    for t in texts: e.compile(t)
    ms = sorted(c.ms_structure); tot = sorted(e.ms)
    result["latency"] = {"structural model per sentence, ms": f"p50 {ms[len(ms) // 2]:.1f} p95 {ms[int(len(ms) * .95)]:.1f}", "whole text side, ms": f"p50 {tot[len(tot) // 2]:.1f} p95 {tot[int(len(tot) * .95)]:.1f}"}
    print("\n== latency", result["latency"])
(OUT / f"{name}_{a.shards}{'_frozen' if a.frozen else ''}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")
