"""The development half: listen, compare, report, and write what the next training can learn from it.

    export PVE_ASR=...      directories of the recognisers (acoustic.py)
    export PVE_MODELS=...   the voices (pve models fetch)
    python tools/calibration/run.py hear     --manifest M --work DIR         # listen to the recordings (slow, cached)
    python tools/calibration/run.py fit      --manifest M --work DIR         # how badly do WRONG texts fit? sets collect.COST
    python tools/calibration/run.py measure  --manifest M --work DIR --voices mana,parisa,reza_ibrahim
    python tools/calibration/run.py tune     --work DIR --gold gold.jsonl     # limits for the ezafe
    python tools/calibration/run.py sample   --work DIR --limit 60            # disagreements to judge by hand
    python tools/calibration/run.py report   --work DIR --gold gold.jsonl
    python tools/calibration/run.py labels   --work DIR --gold gold.jsonl --out labels_dev.jsonl

Recordings and everything taken from them stay in DIR, outside the repository. The test half is final.py's.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), os.environ.get("PVE_SRC") or str(HERE.parents[1] / "src")]       # $PVE_SRC: a frozen copy of the engine

import numpy as np                                                 # noqa: E402

import collect                                                     # noqa: E402
import compare                                                     # noqa: E402
import corpus                                                      # noqa: E402
import truth                                                       # noqa: E402
from acoustic import Listener                                      # noqa: E402
from measure import measure                                        # noqa: E402


def segments(a) -> list[corpus.Segment]:
    out = corpus.dev(a.manifest)
    random.Random(1).shuffle(out)
    return out[: a.limit or None]


def listener(a, kind: str) -> Listener:
    return Listener(a.work / "heard" / kind)


def _tick(total: int):
    t = time.time()
    return lambda n: print(n + 1, "of", total, f"{time.time() - t:.0f} s", flush=True) if n % 25 == 24 or n + 1 == total else None


def hear(a) -> None:
    ear, ss = listener(a, "human"), segments(a)
    tick = _tick(len(ss))
    for n, s in enumerate(ss):
        ear.hear(s.id, lambda: collect.read_wav(s.audio))
        tick(n)


def fit(a) -> None:
    """Costs of the right text and of the text of another recording with about as many words."""
    from pve.compiler import Compiler
    c, ear, ss = Compiler.load(), listener(a, "human"), segments(a)
    us = [c.compile(s.text) for s in ss]
    order = sorted(range(len(ss)), key=lambda i: len(us[i].words))
    right, wrong = [], []
    for k, i in enumerate(order):
        sound = ear.hear(ss[i].id, lambda: collect.read_wav(ss[i].audio))
        j = order[k + 1 if k + 1 < len(order) else k - 1]
        for u, out in ((us[i], right), (us[j], wrong)):
            words, cost = measure(u, sound)
            out.append((cost, sum(w.lost > 0.5 for w in words) / max(len(words), 1)))
    for name, x in (("right text", right), ("wrong text", wrong)):
        x = np.array(x)
        print(name, "cost per phone, percentiles 5 25 50 75 95 99:", np.percentile(x[:, 0], [5, 25, 50, 75, 95, 99]).round(2), " words lost:", np.percentile(x[:, 1], [5, 25, 50, 75, 95, 99]).round(2))


def measure_all(a) -> None:
    from pve.compiler import Compiler
    c, ss = Compiler.load(), segments(a)
    rows = {"human": collect.human(ss, c, listener(a, "human"), tick=_tick(len(ss)))}
    save(a, rows)
    if a.voices:
        import voices
        for v in a.voices.split(","):
            rows[v] = collect.engine(rows["human"][: a.spoken or None], voices.voice(v), listener(a, v), voices.key, _tick(a.spoken or len(ss)))
            save(a, rows)


def save(a, rows: dict) -> None:
    (a.work / "rows_dev.pkl").write_bytes(pickle.dumps(rows))


def load(a) -> dict:
    return pickle.loads((a.work / "rows_dev.pkl").read_bytes())


def tune(a) -> None:
    """What each pair of limits for the ezafe gives on the hand-read words: compare.EZAFE_YES and EZAFE_NO."""
    yes, no = [], []
    for _, _, w, g in truth.matched([r for r in load(a)["human"] if r.fits], truth.load(a.gold)):
        if g["ezafe"] is not None and not (w.last or w.blind or w.written) and w.lost <= 0.5:
            (yes if g["ezafe"] else no).append(w.ezafe)
    yes, no = np.array(yes), np.array(no)
    print(len(yes), "words with an ezafe,", len(no), "without")
    for hi in (0.0, 0.5, 1.0, 2.0, 3.0):
        for lo in (-1.0, -2.0, -3.0, -4.0, -5.0):
            y, n = yes[(yes >= hi) | (yes <= lo)], no[(no >= hi) | (no <= lo)]
            print(f"heard from {hi:4.1f}, not heard to {lo:4.1f}: decided {len(y) / len(yes):.3f} / {len(n) / len(no):.3f}, found {(y >= hi).mean():.3f}, false alarm {(n >= hi).mean():.4f}")


def sample(a) -> None:
    """Disagreements between compiler and human, drawn blindly, to be judged by hand."""
    rows = [r for r in load(a)["human"]]
    places = [p for p in compare.text_places(rows) if p[2].decided and p[2].wrong]
    random.Random(60).shuffle(places)
    print(len(places), "disagreements in all")
    for k, (style, cls, p, w, i) in enumerate(places[: a.limit or 60]):
        r = rows[p.segment]
        said = f"ezafe {w.ezafe:+.1f}" if "ezafe" in p.kind else f"{compare.heard_sound(w)} margin {max(w.against, w.open_margin):.1f}"
        print(f"{k} [{style}; {cls}] {r.segment.id}\n   {' '.join(x.word for x in r.words[max(i - 7, 0): i])} >>{w.word}<< {' '.join(x.word for x in r.words[i + 1: i + 7])}"
              f"\n   asked {w.asked}{'-e' if w.asked_ezafe else ''}  heard {said}")


def report(a) -> None:
    from final import tables
    rows = load(a)
    e = truth.errors(rows["human"], truth.load(a.gold))
    d = tables(rows, e)
    (a.work / "report_dev.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), "utf-8")
    print(text(d))


def text(d: dict) -> str:
    out = [f"{k}: {v}" for k, v in d["recordings"].items()]
    out += [f"reductions / {k}: {v}" for k, v in d["reductions"].items()]
    out += ["instrument"] + [f"  {k}: {v}" for k, v in d["instrument"].items()]
    for what in d:
        if what in ("recordings", "instrument", "reductions"):
            continue
        for style, cells in d[what].items():
            out.append(f"{what} / {style}")
            for c, x in cells.items():
                if "true" not in x:
                    out.append(f"  {c:28} {x}")
                elif x["n"]:
                    out.append(f"  {c:28} N={x['n']:5} decided={x.get('decided', 0):5} different={x.get('different', 0):4} raw {100 * x.get('raw', 0):5.1f} % "
                               f"true {100 * x['true']:5.1f} % [{100 * x['true interval'][0]:.1f}, {100 * x['true interval'][1]:.1f}]")
    return "\n".join(out)


def labels(a) -> None:
    import labels as module
    module.write(load(a)["human"], truth.load(a.gold) if a.gold else {}, a.out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("hear", "fit", "measure", "tune", "sample", "report", "labels"))
    p.add_argument("--manifest", type=Path)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--gold", type=Path)
    p.add_argument("--voices", default="")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--spoken", type=int, default=0, help="let each voice speak this many of the sentences only (they are in random order)")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if any(p and p.resolve().is_relative_to(HERE.parents[1]) for p in (a.work, a.out, a.gold)):
        raise SystemExit("the recordings are other people's and the repository is public: --work, --gold and --out must lie outside it")
    {"hear": hear, "fit": fit, "measure": measure_all, "tune": tune, "sample": sample, "report": report, "labels": labels}[a.command](a)


if __name__ == "__main__":
    main()
