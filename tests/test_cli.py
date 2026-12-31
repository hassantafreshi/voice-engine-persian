"""The command line, as far as it needs no voice files."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from pve import cli
from pve.engine import Engine
from pve.models import Registry


@pytest.fixture
def corrections(tmp_path, monkeypatch):
    monkeypatch.setenv("PVE_CORRECTIONS", str(tmp_path))
    monkeypatch.setenv("PVE_MODELS", str(tmp_path / "models"))
    monkeypatch.delenv("PVE_SCOPES", raising=False)
    (tmp_path / "overrides.jsonl").write_text('{"word": "بهرادپور", "reading": "behrodpor", "scope": "project:one"}\n', "utf-8")
    return tmp_path


def test_a_scope_is_obeyed_when_named(corrections, monkeypatch, capsys, caplog):
    def said(*more):
        cli.main(["phones", "بهرادپور آمد.", *more])
        return capsys.readouterr().out.split()[0].replace("'", "")

    assert said() != "behrodpor" and "project:one (1)" in caplog.text and "--scope" in caplog.text
    caplog.clear()
    assert said("--scope", "project:one") == "behrodpor" and "project:one" not in caplog.text
    monkeypatch.setenv("PVE_SCOPES", "doc:1,project:one")
    assert said() == "behrodpor"
    with pytest.raises(SystemExit, match="no scope with an id"):
        said("--scope", "one")


def test_report_in_a_scope(corrections, monkeypatch, capsys, caplog):
    def report(reading, *more):
        cli.main(["report", "بهرادپور آمد.", "بهرادپور", "--reading", reading, *more])
        return capsys.readouterr().out

    assert "layer: none" not in report("behrodpor") and "layer: none" in report("behrodpor", "--scope", "project:one")
    assert "\naccepted" in report("bohradpur", "--scope", "doc:42", "--accept")
    assert "not count" not in caplog.text and "scope is named" not in caplog.text
    monkeypatch.setenv("PVE_SCOPES", "doc:42")
    assert "layer: none" in report("bohradpur")
    assert "stronger" in report("bahradpor", "--scope", "project:two", "--accept")      # doc:42 is active and above a project


@pytest.mark.parametrize("text, word, kind, wanted", [
    ("زرلیو آمد.", "زرلیو", "glide", "zarlio"),
    ("بنا آمد.", "بنا", "doubling: another word", "banA"),
    ("محمد آمد.", "محمد", "doubling: a variant", "mohamad"),
    ("چرغوس آمد.", "چرغوس", "doubling: a made-up word", "Carqqos"),
    ("مسئول آمد.", "مسئول", "glottal stop left out", "masul"),
    ("معلم آمد.", "معلم", "glottal stop left out", "moallem"),
    ("خانه‌ها آمد.", "خانه‌ها", "glottal stop put in", "xAne?hA"),
    ("جزء آمد.", "جزء", "glottal stop at the end", "joz"),
    ("نو آمد.", "نو", "ow or o", "no"),
])
def test_every_difference_that_is_heard_can_be_corrected(corrections, capsys, text, word, kind, wanted):
    def run(*args):
        cli.main([*args, "--scope", "project:demo"])
        return capsys.readouterr().out

    said = lambda: run("phones", text).split()[0].replace("'", "")
    before = said()
    assert before != wanted, kind
    assert "nothing to correct" in run("report", text, word, "--reading", before, "--accept")
    assert not (corrections / "golden.tsv").exists()
    out = run("report", text, word, "--reading", wanted, "--accept")
    assert "layer: none" not in out and out.endswith("\naccepted\n"), out
    assert said() == wanted
    again = run("report", text, word, "--reading", wanted, "--accept")
    assert "layer: none" in again and again.endswith("\nnothing to correct\n") and "no correction can" not in again
    # the golden line is as exact: going back to the first form would change it
    assert "not accepted" in run("report", text, word, "--reading", before, "--accept") and said() == wanted


def test_the_stress_in_a_report(corrections, capsys):
    def report(reading, *more):
        cli.main(["report", "زرلیو آمد.", "زرلیو", "--reading", reading, "--accept", *more])
        return capsys.readouterr().out

    assert "cannot move the stress, which stays zarli'o" in (out := report("z'arlio")) and out.endswith("\naccepted\n")
    assert report("zarli'o").endswith("\nnothing to correct\n")                  # as `pve phones` writes it
    out = report("z'arlio")
    assert "said zarli'o, wanted z'arlio\nlayer: stress" in out and out.endswith("no correction can repair this\n")


def test_an_edited_file_of_corrections_is_read_again(corrections):
    import os

    from pve.compiler import Compiler
    e = Engine(Compiler.load(structure=""), Registry(), corrections=corrections, scopes=["project:one"])
    assert e.phonemes("بهرادپور آمد.").replace("'", "").startswith("behrodpor")
    path = corrections / "overrides.jsonl"
    path.write_text(path.read_text("utf-8").replace("behrodpor", "bohradpur"), "utf-8")
    os.utime(path, ns=(1, 1))
    assert e.phonemes("بهرادپور آمد.").replace("'", "").startswith("bohradpur")


def test_corrections_have_a_default_place(monkeypatch, tmp_path):
    """So `pve serve` always takes /feedback, as server.py says."""
    monkeypatch.delenv("PVE_CORRECTIONS", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert cli.corrections_dir() == tmp_path / "pve" / "corrections"


def test_credits(corrections, capsys):
    cli.main(["credits"])
    text = capsys.readouterr().out
    assert "wiktionary.org" in text and "GeoNames" in text and "built with data under CC BY-SA 4.0" in text and "tiny-ava" in text
    cli.main(["credits", "--json"])
    assert {"notices", "data", "voices", "models"} == json.loads(capsys.readouterr().out).keys()


def test_the_sample_tool_explains_itself(tmp_path):
    tool = Path(__file__).parents[1] / "tools" / "synth" / "samples.py"
    r = subprocess.run([sys.executable, tool, "--help"], cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0 and "usage" in r.stdout and not list(tmp_path.iterdir())
