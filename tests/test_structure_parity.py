"""The ONNX graph the engine runs must give the same numbers as the torch model it was exported from,
and `annotate` must fill the IR as documented. Needs the weights directory (PVE_STRUCTURE_WEIGHTS);
the torch half is skipped when torch is not installed."""
import os
import sys

import numpy as np
import pytest

WEIGHTS = os.environ.get("PVE_STRUCTURE_WEIGHTS", "/tmp/claude-0/s/287057087961/scratchpad/models/structure/current")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(WEIGHTS, "structure.onnx")), reason="structural weights not present")

SENTENCES = [
    "علی کشتی سوار شد.",
    "تیم ملی کشتی ایران قهرمان جهان شد",
    "کتاب خوب من روی میز بزرگ اتاق است؟",
    "به",
    "رئیس انجمن جراحان قلب ایران تأکید کرد: کلیه امکانات پیشرفته در کشور وجود دارد و نیازی به اعزام بیماران به خارج نیست.",
]
CANDS = {"کشتی": [("kaSti", ["NOUN"], "ship"), ("koSti", ["NOUN"], "wrestling"), ("keSti", ["ADJ"], "sown")],
         "به": [("be", ["ADP"], "to"), ("beh", ["NOUN"], "quince")]}


def _inputs():
    from pve.structure import Candidate, features as F
    for s in SENTENCES:
        toks = [t for t, _ in F.tokenize(s)]
        cands = [Candidate(i, ph, pos, "", gl, {"Number": "Plur"} if k else None, -0.3 * k, -0.5 * k if k < 2 else None, -1.0 * k)
                 for i, t in enumerate(toks) for k, (ph, pos, gl) in enumerate(CANDS.get(t, []))]
        yield toks, cands


def test_onnx_matches_torch():
    torch = pytest.importorskip("torch")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools", "structure"))
    from model import Export, Net
    from pve.structure import Candidate, StructuralModel, features as F

    sm = StructuralModel(WEIGHTS)
    ck = torch.load(os.path.join(WEIGHTS, "model.pt"), map_location="cpu")
    net = Net(ck["cfg"]); net.load_state_dict(ck["model"]); net.eval()
    ex = Export(net)
    worst = 0.0
    for toks, cands in _inputs():
        onnx_out = sm.run(toks, cands)
        cut = not cands
        if cut:
            cands = [Candidate(0, "a")]
        with torch.no_grad():
            t_out = ex(torch.from_numpy(np.stack([F.char_ids(t) for t in toks])), torch.tensor([sm.wid.get(t, 1) for t in toks]),
                       torch.tensor([c.tok for c in cands]), torch.from_numpy(np.stack([F.phone_ids(c.phones) for c in cands])),
                       torch.from_numpy(np.stack([F.reading_feats(list(c.pos), c.register, bool(c.gloss), c.feats) for c in cands])),
                       torch.from_numpy(np.stack([F.gloss_ids(c.gloss) for c in cands])),
                       torch.tensor([sm.known.get(toks[c.tok] + "|" + c.phones, 0) for c in cands]),
                       torch.from_numpy(np.stack([F.ext_feats(c.word, c.shape) for c in cands])))
        for k, (a, b) in enumerate(zip(onnx_out, t_out)):
            b = b.numpy()
            if k in (5, 7) and cut:
                b = b[:0]
            if k == 3:                      # arc scores: compare the decision and the scores
                assert (a.argmax(-1) == b.argmax(-1)).all()
            assert a.shape == b.shape
            if a.size:
                worst = max(worst, float(np.abs(a - b).max()))
    assert worst < 2e-3, worst


def test_annotate_fills_ir():
    from pve import ir
    from pve.structure import StructuralModel

    sm = StructuralModel(WEIGHTS)
    text = "علی کشتی سوار شد"
    words = []
    pos = 0
    for t in text.split():
        w = ir.Word(text=t, norm=t, start=pos, end=pos + len(t))
        pos += len(t) + 1
        for k, (ph, p, gl) in enumerate(CANDS.get(t, [("x", [], "")])):
            w.readings.append(ir.Reading(phones=ph, pos="|".join(p), sense=gl, scores={"lex": -0.5 * k - 0.6}))
        words.append(w)
    words[1].readings[2].pruned_by = "test"
    sent = ir.Sentence(words=words, start=0, end=len(text), terminal=".")
    ann = sm.annotate(sent)
    assert len(ann.tokens) == len(words) + 1            # the terminal was added for the model only
    for w in words:
        assert "structure" in w.ezafe_logit and w.pos and w.deprel
        assert -1 <= w.head < len(words)
    live = [r for r in words[1].readings if not r.pruned_by]
    assert len(live) == 2
    assert abs(sum(np.exp(r.scores["structure"]) for r in live) - 1.0) < 1e-6
    assert set(live[0].scores) == {"lex", "structure"}        # only the correction goes into the fused scores
    assert abs(sum(np.exp(p) for p in ann.reading_logp[1]) - 1.0) < 1e-6
    assert "structure" not in words[1].readings[2].scores  # pruned readings are not scored
    assert "structure" not in words[0].readings[0].scores  # a word with one sound has nothing to choose
    assert sm.annotate(ir.Sentence(words=[], start=0, end=0)).tokens == []
