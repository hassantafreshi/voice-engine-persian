"""What the structural model costs at run time: size, load time, memory, latency per sentence.

  python tools/structure/cost.py WEIGHTS_DIR [--n 400] [--threads 1 2]

Each thread count is measured in a fresh process. Sentences: running text of the HomoRich development split, compiled
one by one; the time of the model is its own pass in the compiler's trace, the memory is the growth of the resident set.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/eval"), str(ROOT / "tools/passes")]


def rss() -> float:
    with open("/proc/self/status", encoding="utf-8") as f:
        return next(int(x.split()[1]) for x in f if x.startswith("VmRSS")) / 1024


def one(weights: str, threads: int, n: int) -> dict:
    import sets as T
    from public import public_shards

    from pve.compiler import Compiler, Options
    from pve.structure import StructuralModel

    c = Compiler.load(structure="", shards=public_shards())
    texts = [r["g"] for r in T.homorich_rows("dev") if r["src"] in ("ManaTTS", "CommonVoice")][:n]
    off = Options(off=frozenset({"structure"}))
    for t in texts[:50]:
        c.compile(t, off)
    m0, t0 = rss(), time.perf_counter()
    c.structure = StructuralModel(weights, threads=threads)
    load = time.perf_counter() - t0
    m1 = rss()
    c.compile(texts[0])
    first = time.perf_counter()
    model, total, words = [], [], []
    for t in texts:
        u = c.compile(t)
        lap = dict(u.trace)
        model.append(lap.get("structure", 0.0))
        total.append(sum(lap.values()))
        words.append(sum(len(s.words) for s in u.sentences))
    q = lambda x: [round(float(v), 1) for v in np.percentile(x, [50, 95, 99])]
    return {"threads": threads, "load_s": round(load, 2), "memory_mb": round(m1 - m0), "memory_after_run_mb": round(rss() - m0),
            "model_ms_p50_p95_p99": q(model), "text_side_ms_p50_p95_p99": q(total), "words_per_text_p50": float(np.median(words)),
            "wall_s": round(time.perf_counter() - first, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--one", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        print(json.dumps(one(a.weights, a.one, a.n)))
        return
    files = [p for p in Path(a.weights).rglob("*") if p.is_file() and p.name != "model.pt"]
    print("size", round(sum(p.stat().st_size for p in files) / 1e6, 1), "MB:", ", ".join(f"{p.relative_to(a.weights)} {p.stat().st_size / 1e6:.1f}" for p in sorted(files)))
    for t in a.threads:
        subprocess.run([sys.executable, "-W", "ignore", __file__, a.weights, "--n", str(a.n), "--one", str(t)], check=True)


if __name__ == "__main__":
    main()
