"""The one command that trains everything: it refuses before it has written anything."""
import os
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools/passes/refit.py"


def refit(work, scratch):
    env = {k: v for k, v in os.environ.items() if k != "PVE_SCRATCH"} | ({"PVE_SCRATCH": str(scratch)} if scratch else {})
    return subprocess.run([sys.executable, str(TOOL), "--work", str(work)], env=env, capture_output=True, text=True, check=False)


def test_says_what_is_missing(tmp_path):
    r = refit(tmp_path / "w", None)
    assert r.returncode and "PVE_SCRATCH" in r.stderr
    r = refit(tmp_path / "w", tmp_path)
    assert r.returncode and "is missing" in r.stderr
    assert not (tmp_path / "w").exists()


def test_never_writes_into_an_old_run(tmp_path):
    data = tmp_path / "data"
    (data / "work").mkdir(parents=True)
    (data / "dicts").mkdir()
    (data / "own").mkdir()
    for name in ("homorich.pkl", "label_fixes.jsonl"):
        (data / "work" / name).write_bytes(b"")
    r = refit(tmp_path, tmp_path)
    assert r.returncode and "exists already" in r.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data"]
