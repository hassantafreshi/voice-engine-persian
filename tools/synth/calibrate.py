"""Find the words that a voice does not say as asked, and for each a form that it obeys: src/pve/data/variants.json.

    python tools/synth/calibrate.py --voice parisa --n 700            write the table of one voice

A voice trained on read text says the usual reading of a frequent spelling when it is told a rarer one, because the
phones resemble the usual word. First whole endings are tried (-aS, -at ...: an open class), then single words. A form
is chosen on two carrier sentences and kept only when it is also better on two others that it was not chosen on.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from common import (
    FRAMES,
    HELD_OUT,
    NEUTRAL,
    homographs,
    judge,
    listeners,
    phrase,
    sample,
    voice,
)

from pve.codegen.phones_piper import Form
from pve.codegen.phones_tiny import Variant
from pve.synth.base import VARIANTS

ENDINGS = ("aS", "eS", "at", "et", "am", "aSAn", "eSAn")
ENOUGH = 1.0                                       # nats: a form must win by this much in both sentences


def generic(kind: str, ending: str) -> list:
    """Forms of an ending. Its vowel stands len(ending) before the end."""
    v = -len(ending)
    if kind == "piper":
        return [Form(cut=(v + 1,)), Form(cut=(v,)), Form(cut=(v - 1,)), Form(cut=(v, v + 1)), Form(bare=True)]
    out = [Variant(None, c) for c in ((v + 1,), (v,), (v - 1,), (v, v + 1), (v - 1, v + 1))]
    return out + [Variant(((v, 2),)), Variant(((v, 1),)), Variant(((v, 1),), (v + 1,)), Variant(((v, 1),), (v,)), Variant((), (v,)), Variant(())]


class Bench:
    def __init__(self, name: str):
        self.voice, self.ears = voice(name), listeners()

    def margins(self, item, form, frames) -> list[float]:
        out = []
        for f in frames:
            ph, at = phrase(f, item.word)
            raw = self.voice.render(ph, NEUTRAL, {at: form} if form is not None else {})
            out.append(judge(self.ears, raw, ph, at, [item.word.phones, *item.rivals]))
        return out


def endings(b: Bench, items: list, n: int) -> dict:
    out = {}
    for e in ENDINGS:
        mine = [x for x in items if x.word.phones.endswith(e) and len(x.word.phones) > len(e) + 1 and any(r[: -len(e)] == x.word.phones[: -len(e)] for r in x.rivals)]
        mine = sample(mine, 2 * n)
        if len(mine) < 12:
            continue
        choose, test = mine[: len(mine) // 2], mine[len(mine) // 2 :]
        rate = lambda form, xs, fs: float(np.mean([m > 0 for x in xs for m in b.margins(x, form, fs)]))
        base = rate(None, choose, FRAMES)
        if base >= 0.95:
            print(f"-{e}: {100 * base:.0f} % as asked, nothing to do", flush=True)
            continue
        found = max(generic(b.voice.kind, e), key=lambda f: rate(f, choose, FRAMES))
        before, after = rate(None, test, HELD_OUT), rate(found, test, HELD_OUT)
        print(f"-{e}: {100 * base:.0f} %; on other words and sentences {100 * before:.0f} -> {100 * after:.0f} % with {found.json()}", flush=True)
        if after > before + 0.03:
            out["~" + e] = found
    return out


def words(b: Bench, items: list) -> dict:
    out, bad, lost = {}, 0, []
    for x in items:
        now = b.margins(x, None, FRAMES)
        if min(now) >= ENOUGH / 2:
            continue
        bad += 1
        best, score = None, min(now)
        for f in b.voice.forms(x.word):
            m = min(b.margins(x, f, FRAMES))
            if m > score + 0.5:
                best, score = f, m
            if score >= 2 * ENOUGH:
                break
        if best is not None and score > 0:
            before, after = b.margins(x, None, HELD_OUT), b.margins(x, best, HELD_OUT)
            if min(after) > 0 and sum(after) > sum(before):
                out[x.word.phones] = best
                continue
        lost.append(x.word.phones)
    print(f"{len(items)} words, {bad} not said clearly as asked, {len(out)} cured, no form found for {len(lost)}: {' '.join(lost[:60])}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice", required=True)
    ap.add_argument("--n", type=int, default=700, help="how many of the most frequent readings")
    ap.add_argument("--per-ending", type=int, default=24)
    a = ap.parse_args()
    t = time.time()
    b = Bench(a.voice)
    b.voice.variants = {}
    items = homographs()
    found = endings(b, items[:4000], a.per_ending)
    b.voice.variants = dict(found)
    found |= words(b, items[: a.n])
    table = json.loads(VARIANTS.read_text("utf-8")) if VARIANTS.exists() else {}
    table[a.voice] = {k: v.json() for k, v in sorted(found.items())}
    VARIANTS.write_text("{\n" + ",\n".join(f'"{v}": {{\n' + ",\n".join(f"{json.dumps(k)}: {json.dumps(x)}" for k, x in rows.items()) + "\n}" for v, rows in sorted(table.items())) + "\n}\n", "utf-8")
    print(f"{a.voice}: {len(found)} entries ({time.time() - t:.0f} s, load {os.getloadavg()[0]:.1f})")


if __name__ == "__main__":
    main()
