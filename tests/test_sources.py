"""data/sources.json tells the truth about every file the package ships."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from pve.lexicon import SHARDS

ROOT = Path(__file__).parents[1]
DATA = ROOT / "src" / "pve" / "data"
SOURCES = json.loads((DATA / "sources.json").read_text("utf-8"))


@pytest.fixture(scope="module")
def build():
    before = list(sys.path)
    spec = importlib.util.spec_from_file_location("lexicon_build", ROOT / "tools" / "lexicon" / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    sys.path[:] = before


def test_every_file_has_an_entry():
    for path in DATA.iterdir():
        if path.name != "sources.json" and not path.name.startswith((".", "__")):
            entry = SOURCES[path.name + "/" * path.is_dir()]
            assert entry["origin"] and entry["licence"], path.name


def test_defaults_are_those_of_the_lexicon():
    listed = {n.removesuffix(".tsv"): e["on_by_default"] for n, e in SOURCES.items() if "on_by_default" in e}
    assert listed and listed == {n: SHARDS[n].default for n in listed}
    assert not any(listed[n] for n in ("moein", "dehkhoda", "names"))


def test_what_was_made_with_share_alike_data_says_so():
    for name in ("scorers.npz", "senses.npz", "pairs.tsv", "compounds.tsv", "letters.onnx"):
        assert "built with data under CC BY-SA 4.0" in SOURCES[name]["built_with"]


def test_the_file_is_what_the_tool_writes(build):
    """Else: python tools/lexicon/build.py --sources-only"""
    assert build.sources(DATA, "train") == SOURCES


def test_a_missing_word_list_keeps_its_entry(build, tmp_path):
    (tmp_path / "sources.json").write_text(json.dumps({"moein.tsv": {"origin": "o", "licence": "l", "on_by_default": True, "words": 5}, "structure/": {"origin": "x"}}), "utf-8")
    assert build.sources(tmp_path, "train") == {"moein.tsv": {"origin": "o", "licence": "l", "on_by_default": False, "words": 5}, "structure/": {"origin": "x"}}
