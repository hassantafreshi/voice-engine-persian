"""Export the pretrained encoder to ONNX for the engine: float32 and int8, with the tokenizer model.

  python tools/structure/pt_encoder.py OUT_DIR [--model intfloat/multilingual-e5-small] [--hf-home DIR]

Writes encoder_f32.onnx, encoder.onnx (dynamic int8), sentencepiece.bpe.model, and prints size and one-thread
latency. Needs torch and transformers (build time only). tools/structure/pt_prune.py then cuts the embedding table
down to the pieces Persian text uses.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

SAMPLE = ["دیروز", "با", "دوستانم", "به", "کتاب\u200cخانهٔ", "ملی", "رفتیم", "و", "می\u200cخواستیم", "چند", "کتاب", "قدیمی", "را", "ببینیم", "،", "اما", "بسته", "بود", "."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--hf-home", default=os.environ.get("PVE_SCRATCH", "") + "/models/hf")
    a = ap.parse_args()
    os.environ["HF_HOME"] = a.hf_home
    import torch
    from huggingface_hub import hf_hub_download
    from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import-untyped]
    from transformers import AutoModel

    from pve.structure.encoder import Encoder

    os.makedirs(a.out, exist_ok=True)
    model = AutoModel.from_pretrained(a.model).eval()

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, ids, mask):
            return self.m(input_ids=ids, attention_mask=mask).last_hidden_state

    ids = torch.tensor([[0, 5, 6, 2]])
    f32 = os.path.join(a.out, "encoder_f32.onnx")
    axes = {"ids": {0: "b", 1: "t"}, "mask": {0: "b", 1: "t"}, "h": {0: "b", 1: "t"}}
    torch.onnx.export(Wrap(model), (ids, torch.ones_like(ids)), f32, input_names=["ids", "mask"], output_names=["h"], dynamic_axes=axes, opset_version=17, dynamo=False)
    quantize_dynamic(f32, os.path.join(a.out, "encoder.onnx"), weight_type=QuantType.QInt8)
    shutil.copyfile(hf_hub_download(a.model, "sentencepiece.bpe.model"), os.path.join(a.out, "sentencepiece.bpe.model"))
    ref = None
    for fn in ("encoder_f32.onnx", "encoder.onnx"):
        enc = Encoder(a.out, file=fn)
        ts = []
        for _ in range(30):
            t0 = time.perf_counter()
            w, _s = enc.states(SAMPLE)
            ts.append(time.perf_counter() - t0)
        ref = w if ref is None else ref
        cos = float(np.mean((w * ref).sum(1) / (np.linalg.norm(w, axis=1) * np.linalg.norm(ref, axis=1))))
        print(f"{fn}: {os.path.getsize(os.path.join(a.out, fn)) / 1e6:.0f} MB, {1000 * np.median(ts):.1f} ms for a sentence of {len(SAMPLE)} words on one thread, word vectors cosine to float32 {cos:.3f}")


if __name__ == "__main__":
    main()
