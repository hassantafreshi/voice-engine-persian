"""Shrink the encoder for shipping: keep only the word pieces that Persian text uses.

  python tools/structure/pt_prune.py --encoder ENC_DIR --out OUT_DIR --words FILE [FILE ...]

ENC_DIR holds encoder.onnx (int8) and sentencepiece.bpe.model. Each FILE lists words, one per line (anything after
the first blank is ignored), or is a JSON list or dictionary of words. Every piece that the tokenizer produces for
one of these words is kept, with every piece made only of Persian letters, digits and punctuation; the rows of the
other pieces are cut out of the embedding table and they are read as the unknown piece. OUT_DIR gets the smaller
encoder.onnx, the tokenizer model and pieces.npy (old id -> new id), which pve.structure.encoder applies.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import numpy as np

UNK = 3
PERSIAN = set("ءآأؤئابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیيكةۀ‌ًٌٍَُِّْٔ" + "0123456789۰۱۲۳۴۵۶۷۸۹" + ".,;:!?()[]«»\"'-–—/%،؛؟▁")


def words(path):
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            for x in json.load(f):
                yield x[0] if isinstance(x, list) else x
    else:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield line.split()[0]


def main():
    import onnx
    import sentencepiece as spm
    from onnx import numpy_helper

    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--words", nargs="+", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sp = spm.SentencePieceProcessor(model_file=os.path.join(a.encoder, "sentencepiece.bpe.model"))
    model = onnx.load(os.path.join(a.encoder, "encoder.onnx"))
    table = next(i for i in model.graph.initializer if len(i.dims) == 2 and i.dims[0] > 100000)
    n = table.dims[0]
    keep = np.zeros(n, bool)
    keep[:4] = True
    for i in range(sp.get_piece_size()):
        if all(ch in PERSIAN for ch in sp.id_to_piece(i)):
            keep[i + 1] = True
    seen = 0
    for path in a.words:
        for w in words(path):
            keep[[i + 1 for i in sp.encode(w)]] = True
            seen += 1
    keep[[i + 1 for i in sp.encode("query:")]] = True
    remap = np.full(n, UNK, np.int32)
    remap[keep] = np.arange(int(keep.sum()))
    arr = numpy_helper.to_array(table)[keep]
    table.CopyFrom(numpy_helper.from_array(arr, table.name))
    onnx.save(model, os.path.join(a.out, "encoder.onnx"))
    np.save(os.path.join(a.out, "pieces.npy"), remap)
    shutil.copyfile(os.path.join(a.encoder, "sentencepiece.bpe.model"), os.path.join(a.out, "sentencepiece.bpe.model"))
    print("words read", seen, "pieces kept", int(keep.sum()), "of", n, "encoder %.0f MB" % (os.path.getsize(os.path.join(a.out, "encoder.onnx")) / 1e6))


if __name__ == "__main__":
    main()
