"""The report on the test half. It runs once, and only numbers leave it. Three steps, on a frozen engine ($PVE_SRC):

    python tools/calibration/final.py sheet --manifest M --work DIR --read read.json --commit HASH    # DIR/test_sheet.txt: the texts, nothing of the engine
    python tools/calibration/final.py seal  --manifest M --work DIR --read read.json --key key.txt    # the key (key.py) is complete; from now on it stands
    python tools/calibration/final.py run   --manifest M --work DIR --read read.json --key key.txt --gold gold.jsonl --voices mana,parisa

Two answers that do not depend on one another: "key", the engine's reading against the key, and "text", against the
recordings, corrected for the error of the instrument on the development half (`run.py measure` first). The sheet and
the key stay outside the repository; every string of the report must be one of `LABELS`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import run                                              # sets sys.path              # noqa: F401
import collect
import compare
import corpus
import key
import truth
from acoustic import Listener
from candidates import CLASSES
from collect import Row
from stats import Error

VOICES = ("mana", "parisa", "reza_ibrahim", "pokka")
LABELS = frozenset({
    "all", *compare.STYLES, *CLASSES, *compare.GROUPS, *compare.LINKS, compare.UNKNOWN, *compare.KINDS, "recordings", "instrument", "text", "reductions", "used", "dropped",
    "speakers", "words", "minutes", "left out", "known speaker", "text seen before", "n", "looked at", "decided", "different", "raw", "raw interval", "true", "true interval",
    "key", "cannot be told", *key.VERDICTS,
    "alike", "false alarm", "false alarm interval", "found", "found interval", "impossible ezafe heard", "word", "An>un", "verb ending",
    *(f"{what} {v}" for what in ("voice", "heard", "total") for v in VOICES)})


def tables(rows: dict[str, list[Row]], errors: dict[str, Error]) -> dict:
    """Everything the report says, from rows["human"] and rows[voice]."""
    human = rows["human"]
    fit = [r for r in human if r.fits]
    d: dict = {"recordings": {"all": _recordings(human)} | {s: _recordings([r for r in human if r.segment.style == s]) for s in compare.STYLES}}
    d["instrument"] = {k: e.json() for k, e in errors.items()}
    never = [w for r in fit for w in r.words if w.impossible and not w.blind and compare.ezafe_sure(w)]
    d["instrument"]["impossible ezafe heard"] = {"n": len(never), "raw": round(sum(w.ezafe >= compare.EZAFE_YES for w in never) / max(len(never), 1), 4)}
    d["text"] = compare.tabulate(compare.text_places(human), errors, len(human))
    d["reductions"] = compare.reductions(human)
    for v in rows:
        if v == "human":
            continue
        d[f"voice {v}"] = compare.tabulate(compare.text_places(rows[v], voice=True), errors, len(rows[v]))
        d[f"heard {v}"] = compare.pairs(rows[v], human)
        d[f"total {v}"] = {s: {g: _either(d["text"][s][g], d[f"voice {v}"][s][g]) for g in compare.GROUPS} for s in d["text"] if s in d[f"voice {v}"]}
    return d


def _recordings(rows: list[Row]) -> dict:
    fit = [r for r in rows if r.fits]
    return {"used": len(fit), "dropped": len(rows) - len(fit), "speakers": len({r.segment.speaker for r in fit}), "words": sum(len(r.words) for r in fit),
            "minutes": round(sum(r.segment.duration for r in fit) / 60, 1)}


def _either(a: dict, b: dict) -> dict:
    """A word is wrong when the text side or the voice errs; the two do not know of each other."""
    p, q = a["true"], b["true"]
    t = p + q - p * q
    down = math.hypot(p - a["true interval"][0], q - b["true interval"][0])
    up = math.hypot(a["true interval"][1] - p, b["true interval"][1] - q)
    return {"n": a["n"], "true": round(t, 4), "true interval": [round(max(t - down, 0), 4), round(min(t + up, 1), 4)]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("sheet", "seal", "run"))
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--read", type=Path, required=True, help="JSON object whose values are texts read during development")
    p.add_argument("--commit", default="", help="sheet: the commit that $PVE_SRC was taken from")
    p.add_argument("--key", type=Path)
    p.add_argument("--gold", type=Path, help="run: the key of the development half")
    p.add_argument("--voices", default="")
    p.add_argument("--spoken", type=int, default=0, help="let each voice speak this many of the sentences only (they are in random order)")
    a = p.parse_args()
    if any(p and p.resolve().is_relative_to(run.HERE.parents[1]) for p in (a.work, a.gold, a.read, a.key)):
        raise SystemExit("--work, --gold, --read and --key must lie outside the repository")
    if {"sheet": not a.commit, "seal": not a.key, "run": not (a.key and a.gold)}[a.step]:
        raise SystemExit(f"{a.step}: an option is missing")
    if not os.environ.get("PVE_SRC"):
        raise SystemExit("set PVE_SRC to the src folder of the frozen engine")
    engine = corpus.fingerprint(Path(os.environ["PVE_SRC"]) / "pve", run.HERE)
    exam = corpus.Exam(a.manifest, a.work / "exam.seal.json", json.loads(a.read.read_text("utf-8")).values(), engine, a.commit)
    texts = [s.text for s in exam.segments]
    if a.step == "sheet":
        (a.work / "test_sheet.txt").write_text(key.sheet(texts), "utf-8")
        print(len(texts), "sentences, left out:", exam.left_out)
        return
    typed = a.key.read_bytes()
    entries = key.parse(typed.decode("utf-8"), texts)
    if a.step == "seal":
        exam.seal_key(typed)
        return
    exam.start(typed)
    from pve.compiler import Compiler
    errors = truth.errors(run.load(a)["human"], truth.load(a.gold))
    compiler, ear = Compiler.load(), Listener()
    tick = lambda what: lambda n: print(what, n + 1, "of", len(texts), flush=True) if n % 50 == 49 else None        # noqa: E731
    rows = {"human": collect.human(exam.segments, compiler, ear, tick=tick("human"))}
    if a.voices:
        import voices
        for v in a.voices.split(","):
            rows[v] = collect.engine(rows["human"][: a.spoken or None], voices.voice(v), ear, voices.key, tick(v))
    d = tables(rows, errors)
    d["recordings"]["left out"] = exam.left_out
    d["key"] = key.table((j for n, (r, k) in enumerate(zip(rows["human"], entries)) for j in key.judge(n, r, k)), len(texts))
    exam.publish(d, a.work / "report_test.json", LABELS)
    print(run.text(d))


if __name__ == "__main__":
    main()
