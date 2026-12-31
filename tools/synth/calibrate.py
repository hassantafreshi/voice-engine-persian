"""Find the words that a voice does not say as asked, and for each a form that it obeys: src/pve/data/variants.json.

    python tools/synth/calibrate.py --voice parisa --n 700            write the table of one voice

A voice trained on read text says the usual reading of a frequent spelling when it is told a rarer one, because the
phones resemble the usual word. First whole endings are tried (-aS, -at ...: an open class), then single words. A form
is chosen on some carrier sentences (FRAMES) and kept only when it is also better on two others (ACCEPT); an ending is
chosen, kept and reported on different words as well. The last lines say what the table does on sentences that decided
nothing (HELD_OUT). With several recognisers in PVE_VERIFIER the first one decides and the others report.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from common import (
    ACCEPT,
    FRAMES,
    HELD_OUT,
    NEUTRAL,
    homographs,
    judge,
    listeners,
    part,
    phrase,
    sample,
    voice,
)

from pve.codegen.phones_piper import Form
from pve.codegen.phones_tiny import Variant
from pve.synth.base import VARIANTS

ENDINGS = {"aS": -2, "eS": -2, "at": -2, "et": -2, "am": -2, "aSAn": -4, "eSAn": -4,                  # place of the vowel in question
           "AnaS": -2, "AyaS": -2, "Anat": -2, "Ayat": -2, "Anam": -2, "Ayam": -2}
ENOUGH = 1.0                                       # nats: a form must win by this much in both sentences


def generic(kind: str, ending: str) -> list:
    v = ENDINGS[ending]
    if kind == "piper":
        return [Form(cut=(v + 1,)), Form(cut=(v,)), Form(cut=(v - 1,)), Form(cut=(v, v + 1)), Form(cut=(v - 1, v + 1)), Form(bare=True),
                Form(seam=","), Form(cut=(v - 1,), seam=","), Form(cut=(v - 1, v + 1), seam=",")]
    out = [Variant(None, c) for c in ((v + 1,), (v,), (v - 1,), (v, v + 1), (v - 1, v + 1))]
    return out + [Variant(((v, 2),)), Variant(((v, 1),)), Variant(((v, 1),), (v + 1,)), Variant(((v, 1),), (v,)), Variant((), (v,)), Variant(())]


class Bench:
    def __init__(self, name: str):
        ears = listeners()
        self.voice, self.ears, self.judges = voice(name), ears[:1], ears[1:] or ears

    def margins(self, item, form, frames) -> list[float]:
        out, ears = [], self.judges if frames is HELD_OUT else self.ears
        for f in frames:
            ph, at = phrase(f, item.word)
            raw = self.voice.render(ph, NEUTRAL, {at: form} if form is not None else {})
            out.append(judge(ears, raw, ph, at, [item.word.phones, *item.rivals]))
        return out


def endings(b: Bench, items: list, n: int) -> dict:
    out = {}
    for e in ENDINGS:
        mine = [x for x in items if x.word.phones.endswith(e) and len(x.word.phones) > len(e) + 1 and any(r[: -len(e)] == x.word.phones[: -len(e)] for r in x.rivals)]
        choose, test = (sample([x for x in mine if part(x.word.phones) == k], n) for k in (0, 1))
        if min(len(choose), len(test)) < 6:
            continue
        rate = lambda form, xs, fs: float(np.mean([m > 0 for x in xs for m in b.margins(x, form, fs)]))
        base = rate(None, choose, FRAMES)
        if base >= 0.95:
            print(f"-{e}: {100 * base:.0f} % as asked, nothing to do", flush=True)
            continue
        clear = lambda f, xs=choose: float(np.mean([min(max(m, -3.0), 3.0) for x in xs for m in b.margins(x, f, FRAMES)]))
        found = max(generic(b.voice.kind, e), key=clear)             # by how clearly it is said: the rates of good forms are alike
        before, after = rate(None, test, ACCEPT), rate(found, test, ACCEPT)
        print(f"-{e}: {100 * base:.0f} %; on other words and sentences {100 * before:.0f} -> {100 * after:.0f} % with {found.json()}", flush=True)
        if after > before + 0.05:                                     # less can be chance with so few words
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
            before, after = b.margins(x, None, ACCEPT), b.margins(x, best, ACCEPT)
            if min(after) > 0 and sum(after) > sum(before):
                out[x.word.phones] = best
                continue
        lost.append(x.word.phones)
    print(f"{len(items)} words, {bad} not said clearly as asked, {len(out)} cured, no form found for {len(lost)}: {' '.join(lost[:60])}", flush=True)
    return out


def report(b: Bench, items: list, table: dict, n: int) -> None:
    """The table on sentences that decided nothing, and for the endings on words that decided nothing."""
    by_word = [x for x in items if x.word.phones in table]
    groups = {"single words": by_word} | {f"-{k[1:]}": [x for x in items if x.word.phones.endswith(k[1:]) and x.word.phones not in table and part(x.word.phones) == 2] for k in table if k[0] == "~"}
    for name, xs in groups.items():
        xs = sample(xs, n)
        if not xs:
            continue
        got = []
        for now in ({}, table):
            b.voice.variants = now
            got.append([m > 0 for x in xs for m in b.margins(x, None, HELD_OUT)])
        print(f"held-out sentences, {name}: {sum(got[0])}/{len(got[0])} -> {sum(got[1])}/{len(got[1])} said as asked", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice", required=True)
    ap.add_argument("--n", type=int, default=700, help="how many of the most frequent readings")
    ap.add_argument("--per-ending", type=int, default=24)
    ap.add_argument("--endings-only", action="store_true", help="keep the single words that the table has")
    a = ap.parse_args()
    t = time.time()
    b = Bench(a.voice)
    b.voice.variants = {}
    items = homographs()
    found = endings(b, items[:4000], a.per_ending)
    b.voice.variants = dict(found)
    table = json.loads(VARIANTS.read_text("utf-8")) if VARIANTS.exists() else {}
    if a.endings_only:
        kind = Form if b.voice.kind == "piper" else Variant
        ends = tuple(k[1:] for k in found)
        found |= {k: kind.of(x) for k, x in table.get(a.voice, {}).items() if k[0] != "~" and not k.endswith(ends)}
    else:
        found |= words(b, items[: a.n])
    report(b, items[:4000], found, 40)
    table[a.voice] = {k: v.json() for k, v in sorted(found.items())}
    VARIANTS.write_text("{\n" + ",\n".join(f'"{v}": {{\n' + ",\n".join(f"{json.dumps(k)}: {json.dumps(x)}" for k, x in rows.items()) + "\n}" for v, rows in sorted(table.items())) + "\n}\n", "utf-8")
    print(f"{a.voice}: {len(found)} entries ({time.time() - t:.0f} s, load {os.getloadavg()[0]:.1f})")


if __name__ == "__main__":
    main()
