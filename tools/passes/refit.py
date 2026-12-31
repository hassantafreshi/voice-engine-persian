"""Everything that is trained for the decision passes, with one command.

    export PVE_SCRATCH=...                              # data/work, data/dicts, data/own; see own_sentences.py
    nice -n 10 python tools/passes/refit.py --work DIR                    # train, and compare on the development sets
    nice -n 10 python tools/passes/refit.py --work DIR --install          # and put the tables into src/pve/data

DIR must not exist. The sources are copied there first and everything runs on that copy, so an edit of the lexicon or
the passes while it runs cannot mix two states; the repository only changes with --install, at the end. The stages, each
with a log of its own in DIR/logs:

    definitions   the Persian glosses of the dictionaries that may be used (Wiktionary)
    prep          the training samples: readings, ezafes, compounds written with a space, and this project's own sentences
    scorers       word, shape and ezafe scorers, with the corrected labels           scorers.npz
    senses        word and sense vectors                                             senses.npz
    light_verbs   the words that make a verb with a light verb                       light_verbs.tsv
    compounds     the compounds that are also written with a space                   compounds.tsv
    pairs         the fixed pairs with «و»                                           pairs.tsv
    fit           the weights of all passes, on the development split                weights.json
    dev           the engine before and after on the development sets, never on a frozen one, and on the fold of the own
                  sentences that is held out

--from STAGE goes on in an existing DIR from that stage. The list of known failures is not touched: see
tools/eval/run.py --known-failures.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLES = ("scorers.npz", "senses.npz", "light_verbs.tsv", "compounds.tsv", "pairs.tsv", "weights.json")
STAGES = ("definitions", "prep", "scorers", "senses", "light_verbs", "compounds", "pairs", "fit", "dev")
READINGS = ["--word-l1", "1.0", "--word-l2", "3", "--word-epochs", "2", "--shape-epochs", "2"]
EZAFE = ["--ezafe-l1", "0.25", "--ezafe-l2", "0.5", "--ezafe-epochs", "4", "--ezafe-bits", "22"]


def need(path: Path) -> Path:
    if not path.exists():
        sys.exit(f"{path} is missing")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--from", dest="first", choices=STAGES)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--structure", type=Path, help="weights of the structural model: also measure the engine with it")
    ap.add_argument("--own-out", default="4", metavar="FOLDS", help="folds of the own sentences that are held out; the structural model holds out the same")
    ap.add_argument("--no-fixes", action="store_true", help="train on the labels of the corpus as they are")
    ap.add_argument("--install", action="store_true", help="copy the tables into src/pve/data when every stage has succeeded")
    a = ap.parse_args()
    if not os.environ.get("PVE_SCRATCH"):
        sys.exit("Set PVE_SCRATCH to the directory that holds data/work and data/dicts.")
    data = Path(os.environ["PVE_SCRATCH"]) / "data"
    need(data / "own")
    rows, dicts, work = need(data / "work/homorich.pkl"), need(data / "dicts"), a.work.resolve()
    fixes = [] if a.no_fixes else ["--fixes", need(data / "work/label_fixes.jsonl"), "--rows", rows]
    copy, prep, logs = work / "repo", work / "prep", work / "logs"
    out = copy / "src/pve/data"
    if a.first is None:
        if work.exists():
            sys.exit(f"{work} exists already: name a new directory, or go on in it with --from")
        logs.mkdir(parents=True)
        skip = shutil.ignore_patterns("__pycache__")
        for part in ("src", "tools", "tests/golden"):
            shutil.copytree(ROOT / part, copy / part, ignore=skip)
        shutil.copytree(copy / "src/pve/data", work / "before")
    elif not copy.exists():
        sys.exit(f"{copy} is missing: start without --from")
    tool = lambda name, *args: [sys.executable, str(copy / "tools" / name), *map(str, args)]
    model = ["--structure", a.structure] if a.structure else []
    dev = lambda name, *args: tool("eval/run.py", "--dev", "--own-fold", a.own_out.split(",")[0] or -1, "--errors", work / f"errors_{name}.txt", "--json", work / f"dev_{name}.json", *args)
    commands = {
        "definitions": [[sys.executable, "-I", *tool("passes/definitions.py", "--dicts", dicts, "--out", work / "definitions.jsonl")[1:]]],
        "prep": [tool("passes/prep.py", "--rows", rows, "--out", prep, "--jobs", a.jobs), tool("passes/prep.py", "--own", "--out", prep)],
        "scorers": [tool("passes/train.py", "--prep", prep, "--out", out / "scorers.npz", *READINGS, *EZAFE, *fixes, "--own-out", a.own_out)],
        "senses": [tool("passes/senses.py", "--prep", prep, "--out", out / "senses.npz", "--definitions", work / "definitions.jsonl", "--own-out", a.own_out)],
        "light_verbs": [tool("passes/light_verbs.py", "--prep", prep, "--out", out / "light_verbs.tsv")],
        "compounds": [tool("passes/compounds.py", "--rows", rows, "--out", out / "compounds.tsv")],
        "pairs": [tool("passes/pairs.py", "--rows", rows, "--out", out / "pairs.tsv")],
        "fit": [tool("passes/fit.py", "--out", out / "weights.json", "--rows", 3000)],
        "dev": [dev("before", "--data", work / "before"), dev("after"), *([dev("model", *model)] if model else [])],
    }
    for stage in STAGES[STAGES.index(a.first) if a.first else 0 :]:
        t = time.time()
        with (logs / f"{stage}.log").open("w", encoding="utf-8") as log:
            for command in commands[stage]:
                print("$", *command[1:], file=log, flush=True)
                if subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=os.environ | {"OMP_NUM_THREADS": "1"}, check=False).returncode:
                    sys.exit(f"{stage} failed: see {logs / stage}.log. Mend it and go on with --from {stage}")
        print(f"{stage:12} {time.time() - t:6.0f} s", flush=True)
    if a.install:
        for name in TABLES:
            shutil.copy2(out / name, ROOT / "src/pve/data" / name)
        print("installed", ", ".join(TABLES))


if __name__ == "__main__":
    main()
