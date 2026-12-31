"""The development sentences of tests/golden, word by word and ezafe by ezafe.

known_failures.txt lists the sentences that are still wrong. A sentence that is not on the list may not break; one that
is repaired should be taken off the list (tools/eval/run.py --known-failures writes it anew). The lexicon is the
public one, so the result is the same on every machine.
"""
import re
from pathlib import Path

import pytest

from pve.compiler import Compiler
from pve.lexicon.store import SHARDS
from pve.passes.view import View, same_sound

HERE = Path(__file__).parent / "golden"
LOCAL_ONLY = {"moein", "dehkhoda", "names"}


def lines():
    for p in sorted(HERE.glob("dev_*.tsv")):
        for line in p.read_text("utf-8").splitlines():
            if line and line[0] != "#":
                yield line.split("\t")[:2]


@pytest.fixture(scope="module")
def compiler():
    return Compiler.load(shards=[n for n, s in SHARDS.items() if s.default and n not in LOCAL_ONLY])


def errors(c, text, phones):
    tokens = [t for s in c.compile(text).sentences for t in View(s).tokens]
    want = phones.split()
    for k, t in enumerate(tokens):                               # «موتور سوار» can be one word for the lexer: motorsavAr
        if " " in t.word.text and k + 1 < len(want) and not re.search(r"-y?e\??$", want[k]) and len(want) > len(tokens):
            want[k : k + 2] = ["|".join(a + b for a in want[k].split("|") for b in re.sub(r"-y?e\??$", "", want[k + 1]).split("|")) + "".join(re.findall(r"-y?e\??$", want[k + 1]))]
    if len(tokens) != len(want):
        return [f"{len(tokens)} words instead of {len(want)}"]
    out = []
    for t, x in zip(tokens, want):
        either = x.endswith("e?")                                # «maryam-e? ?ahmadi»: said with and without
        bare = re.sub(r"-y?e\??$", "", x)
        if t.form != "و" and not any(same_sound(t, t.word.reading, p) for p in bare.split("|")):
            out.append(f"{t.form}: {t.word.reading.phones} for {bare}")
        if not either and (bare != x) != bool(t.word.ezafe.value):
            out.append(f"{t.form}: ezafe")
    return out


def test_no_new_failure(compiler):
    if compiler.structure is None:
        pytest.skip("the list of known failures is that of the engine with its structural model")
    known = set((HERE / "known_failures.txt").read_text("utf-8").splitlines())
    cases = list(lines())
    assert len(cases) >= 250
    wrong = {text: e for text, phones in cases if (e := errors(compiler, text, phones))}
    new = {k: v for k, v in wrong.items() if k not in known}
    assert not new, "\n".join(f"{k}  {v}" for k, v in new.items())
    assert known <= {text for text, _ in cases}
