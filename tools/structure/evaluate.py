"""Calibrate (development split only) and evaluate a structural model inside the engine.

  python tools/structure/evaluate.py WEIGHTS_DIR --calibrate          # temperatures, prior weights, fusion weights: dev only
  python tools/structure/evaluate.py WEIGHTS_DIR --frozen [--shards all] [--name X]

Everything goes through the real compiler (text front end, lexicon, linear scorers, search) and the judge of
tools/eval (same items, same counting as the baselines). The structural model is called after the linear scorers.
Systems compared on identical items:
    lex            the lexicon prior alone
    linear         prior + the two linear scorers (word, shape), no rules
    net            prior + the network alone (no linear scorer inside), no rules
    net+linear     the model as trained: prior + network + linear scorers, no rules
    engine         the engine without the structural model (all its passes and rules)
    engine+model   the engine with the structural model added (fusion weights fitted on the development split)
The frozen sets (challenge, SentenceBench, HomoRich test) are only read with --frozen and never used to fit anything.
"""
from __future__ import annotations
import argparse, copy, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve(); ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/eval"), str(ROOT / "tools/passes")]
spec = importlib.util.spec_from_file_location("eval_run", ROOT / "tools/eval/run.py"); RUN = importlib.util.module_from_spec(spec); spec.loader.exec_module(RUN)
T = RUN.T
from public import public_shards                                    # noqa: E402
from pve.compiler import Compiler, Options                          # noqa: E402
from pve.passes.search import Weights                               # noqa: E402
from pve.passes.view import View                                    # noqa: E402
from pve.structure import StructuralModel                           # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("weights")
ap.add_argument("--calibrate", action="store_true")
ap.add_argument("--frozen", action="store_true")
ap.add_argument("--shards", choices=("public", "all"), default="public")
ap.add_argument("--name", default="")
ap.add_argument("--ndev", type=int, default=2500)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
S = T.S; OUT = S / "work/structure/eval"; OUT.mkdir(parents=True, exist_ok=True)
name = a.name or Path(a.weights).name


class _Later:
    def annotate(self, s): pass


def engine(sm):
    """the compiler with the structural model called after the linear scorers"""
    c = Compiler.load(structure=None, shards=public_shards() if a.shards == "public" else None)
    orig = c._evidence
    def evidence(v, on):
        orig(v, on)
        if sm is not None and on("structure"):
            t = time.perf_counter(); sm.annotate(v.sentence, v); c.ms_structure.append((time.perf_counter() - t) * 1000)
    c._evidence = evidence; c.structure = _Later() if sm is not None else None; c.ms_structure = []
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
    nat, items, cases = dev_sets()
    # ---- 1. temperature and prior weight of the model's own posterior, on the ambiguous words of running dev text
    Z = {"reading": [], "reading_net": []}; LEX = []; GOLD = []; EZ = []; EY = []
    c.weights["structure"] = base
    for r in nat:
        u = c.compile(r["g"], Options(off=frozenset()))
        toks = [t for s in u.sentences for t in View(s).tokens]
        if len(toks) != len(r["pw"]): continue
        k = 0
        for s in u.sentences:
            v = View(s); cands, owners = sm.candidates(s, v)
            raw = sm.run(__import__("pve.structure.features", fromlist=["x"]).stream(s), cands)
            at = {o[0]: i for i, o in enumerate(owners)}; off = np.cumsum([0] + [len(o[1]) for o in owners])
            for t in v.tokens:
                g, ez = gold(t, r["pw"][k]); k += 1
                if ez >= 0 and t.word.ezafe_hard is None: EZ.append(float(raw[0][t.at])); EY.append(ez)
                if g >= 0 and t.at in at and t.form != "و":
                    i = at[t.at]; sl = slice(off[i], off[i + 1])
                    Z["reading"].append(raw[5][sl]); Z["reading_net"].append(raw[7][sl]); LEX.append(np.array([x.lex for x in cands[sl]])); GOLD.append(g)
    def nll(z, T_, lam):
        tot = 0.0
        for s, l, g in zip(z, LEX, GOLD):
            x = s / T_ + lam * l; x = x - x.max(); tot -= x[g] - np.log(np.exp(x).sum())
        return tot / len(GOLD)
    cal = {}
    for key, (kt, kw) in (("reading", ("reading_temperature", "prior_weight")), ("reading_net", ("net_temperature", "net_prior_weight"))):
        best = min(((nll(Z[key], T_, lam), T_, lam) for T_ in (0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0) for lam in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)))
        cal[kt], cal[kw] = best[1], best[2]
        acc = np.mean([int(np.argmax(s / best[1] + best[2] * l) == g) for s, l, g in zip(Z[key], LEX, GOLD)])
        print(f"{key}: T={best[1]} prior weight={best[2]} dev nll {best[0]:.4f} (uncalibrated {nll(Z[key], 1.0, 1.0):.4f}) acc {100 * acc:.2f}% n={len(GOLD)}")
    ez = np.array(EZ); ey = np.array(EY)
    def bce(T_, b):
        z = (ez + b) / T_; return float(np.mean(np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0) - ey * z))
    best = min((bce(T_, b), T_, b) for T_ in (0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0) for b in np.arange(-2, 2.01, 0.25))
    cal["ezafe_temperature"], cal["ezafe_bias"] = best[1], float(best[2])
    pred = (ez + best[2]) > 0; tp = (pred & (ey == 1)).sum()
    print(f"ezafe: T={best[1]} bias={best[2]:.2f} dev bce {best[0]:.4f} (raw {bce(1.0, 0.0):.4f}) P {100 * tp / max(1, pred.sum()):.1f} R {100 * tp / max(1, (ey == 1).sum()):.1f} n={len(ey)}")
    meta.update(cal); meta_path.write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
    sm = StructuralModel(a.weights, totals=True); c = engine(sm); base = c.weights["base"]
    # ---- 2. how to add the model to the engine: a small grid on the development sets
    def run(w):
        d, k, n, g = dev_score(use(w, frozenset()), nat, items, cases)
        ak, an = num(d["ambiguous words right"]); P, R, F = (float(x) for x in d["ezafe P/R/F"].split(" / "))
        return ak / an, k / n, F, g
    res = []
    r0 = dev_score(use(base, frozenset({"structure"})), nat, items, cases)
    print("engine without the model: ambiguous", r0[0]["ambiguous words right"], "| human homographs", T.rate(r0[1], r0[2]), "| ezafe", r0[0]["ezafe P/R/F"], "|", r0[3], flush=True)
    for ws in (0.0, 0.15, 0.3, 0.5, 0.75, 1.0):     # the model's score is a correction: the other weights stay as they are
        x = run(profile(base, dict(base.reading, structure=ws), dict(base.ezafe, structure=0.0)))
        res.append((x[0] + x[1], ws, x)); print(f"reading: structure weight {ws}: ambiguous {100 * x[0]:.2f} human {100 * x[1]:.2f} | {x[3]}", flush=True)
    _, ws, _ = max(res)
    rd = dict(base.reading, structure=ws)
    ezr = []
    for we in (0.0, 0.5, 1.0):
        for kl in (1.0, 0.5, 0.0):
            for b in (base.ezafe_bias, base.ezafe_bias * 0.5, 0.0):
                if we == 0.0 and (kl != 1.0 or b != base.ezafe_bias): continue
                ezw = dict(base.ezafe, structure=we); ezw["linear"] = ezw.get("linear", 1.0) * kl
                x = run(profile(base, rd, ezw, ezafe_bias=b)); ezr.append((x[2], we, kl, b)); print(f"ezafe: structure {we} linear x{kl} bias {b:.2f}: F {x[2]:.2f} | {x[3]}", flush=True)
    _, we, kl, b = max(ezr)
    ezw = dict(base.ezafe, structure=we); ezw["linear"] = ezw.get("linear", 1.0) * kl
    meta["fusion"] = {"reading": rd, "ezafe": ezw, "ezafe_bias": b, "proposal": "for weights.json, profile structure; the passes developer owns the final fit", "fitted_on": "HomoRich dev (running text, human homographs), golden dev"}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
    print("fusion", json.dumps(meta["fusion"], ensure_ascii=False))

result = {"weights": a.weights, "shards": a.shards, "meta": {k: meta.get(k) for k in ("step", "reading_temperature", "prior_weight", "net_temperature", "net_prior_weight", "ezafe_temperature", "ezafe_bias", "fusion", "linear_weights")}}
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
        log = []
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
