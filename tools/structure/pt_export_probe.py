"""Size and one-thread latency of the pretrained encoder as ONNX, float32 and int8 (the head is negligible).

  python tools/structure/pt_export_probe.py OUTDIR [--model e5-small]
"""
from __future__ import annotations
import argparse, os, pickle, time
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--model", default="e5-small"); a = ap.parse_args(); S = os.environ["PVE_SCRATCH"]
MODELS = {"distilbert-fa": "HooshvareLab/distilbert-fa-zwnj-base", "e5-small": "intfloat/multilingual-e5-small"}
os.environ["HF_HOME"] = S + "/models/hf"; os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import AutoModel, AutoTokenizer
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
tok = AutoTokenizer.from_pretrained(MODELS[a.model]); model = AutoModel.from_pretrained(MODELS[a.model]).eval()
class W(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, ids, mask): return s.m(input_ids=ids, attention_mask=mask).last_hidden_state
D = pickle.load(open(S + "/work/structure/data.pkl", "rb")); H = D["hr"]; off = H["off"]
sents = [[D["types"][t] for t in H["tok"][off[s]: off[s + 1]]] for s in range(3000, 3200)]
e = tok(sents[0], is_split_into_words=True, return_tensors="pt")
f32 = os.path.join(a.out, "enc.onnx"); i8 = os.path.join(a.out, "enc_int8.onnx")
torch.onnx.export(W(model), (e["input_ids"], e["attention_mask"]), f32, input_names=["ids", "mask"], output_names=["h"], dynamic_axes={"ids": {0: "b", 1: "t"}, "mask": {0: "b", 1: "t"}, "h": {0: "b", 1: "t"}}, opset_version=17, dynamo=False)
quantize_dynamic(f32, i8, weight_type=QuantType.QInt8)
so = ort.SessionOptions(); so.intra_op_num_threads = 1
encs = [tok(s, is_split_into_words=True, return_tensors="np") for s in sents]
ref = None
for name, path in (("float32", f32), ("int8", i8)):
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"]); ts = []; outs = []
    for e in encs:
        t0 = time.perf_counter(); o = sess.run(None, {"ids": e["input_ids"], "mask": e["attention_mask"]})[0]; ts.append(time.perf_counter() - t0); outs.append(o[0])
    if ref is None: ref = outs; cos = 1.0
    else: cos = float(np.mean([np.mean((x * y).sum(-1) / (np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1))) for x, y in zip(ref, outs)]))
    size = sum(os.path.getsize(os.path.join(a.out, f)) for f in os.listdir(a.out) if (f.startswith("enc_int8") if name == "int8" else not f.startswith("enc_int8"))) / 1e6
    print(f"{a.model} {name}: {size:.0f} MB, per sentence p50 {1000 * np.median(ts):.1f} ms p95 {1000 * np.percentile(ts, 95):.1f} ms (1 thread, {np.mean([x.shape[1] for x in (e['input_ids'] for e in encs)]):.0f} pieces mean), token-state cosine to float32 {cos:.3f}")
print("tokenizer file MB", sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(S + "/models/hf/hub") for f in fs if "e5" in dp and ("tokenizer.json" in f or "sentencepiece" in f) and not os.path.islink(os.path.join(dp, f))) / 1e6)
