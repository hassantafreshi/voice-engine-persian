"""Fine-tune the pretrained encoder as an ezafe tagger.

  python tools/structure/pt_tagger.py --out RUN_A                                               # the corpus alone, about 3,600 steps
  python tools/structure/pt_tagger.py --out RUN --init RUN_A/tagger.pt --lr 3e-5 --machine 0 --limit 40000 --marked 6 --bare 0.3
  python tools/structure/pt_tagger.py --out RUN --export WEIGHTS_DIR                            # into the weights of the engine

First run: HomoRich train rows (CC0; labels derived from the phones, prep.py). Second run: the marked sentences of
prep_ezafe.py (part "train" only), --marked copies of each, mixed with corpus rows; --bare is the share of sentences read
without punctuation, as speech transcripts come. All layers are trained, in bfloat16. The report: natural HomoRich dev rows
and the held-out marked sentences. A run that was stopped goes on from its last checkpoint (every 300 steps).
--export writes ezafe_encoder.onnx (int8 per channel) and ezafe.onnx, and names the encoder in meta.json; the weights of the
combiner are then fitted by ezafe_fit.py.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

DIM = 384
OPTIONAL = -1


def word_pieces(folder: str):
    """token -> piece ids of the pruned encoder, and the table old id -> new id"""
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=folder + "/sentencepiece.bpe.model")
    remap = np.load(folder + "/pieces.npy")
    memo: dict[str, list[int]] = {}

    def pieces(token: str) -> list[int]:
        if token not in memo:
            memo[token] = [int(remap[i + 1]) for i in sp.encode(token)] or [3]
        return memo[token]

    return pieces, remap


class Head(nn.Module):
    """[word, next word, sentence] -> logit. The sentence vector is not used: the engine passes it to any ezafe head."""

    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Dropout(0.1), nn.Linear(2 * DIM, 256), nn.GELU(), nn.Linear(256, 1))

    def forward(self, x):
        return self.f(x[..., : 2 * DIM]).squeeze(-1)


class Tagger(nn.Module):
    def __init__(self, remap: np.ndarray, model: str = "intfloat/multilingual-e5-small"):
        super().__init__()
        from transformers import AutoModel

        self.m = AutoModel.from_pretrained(model)
        self.m.pooler = None
        kept = np.concatenate([np.arange(4), (k := np.flatnonzero(remap != 3))[k > 3]])
        order = kept[np.argsort(remap[kept])]
        table = nn.Embedding(len(order), DIM, padding_idx=1)
        table.weight.data = self.m.embeddings.word_embeddings.weight.data[torch.from_numpy(order)].clone()
        self.m.embeddings.word_embeddings = table
        self.head = Head()

    def forward(self, ids, mask, word, n):
        """word: for each piece the running number of its word in the batch, the last number for none; n: words per row"""
        h = self.m(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        b, t, d = h.shape
        total = h.new_zeros(b * n + 1, d).index_add(0, word.reshape(-1), h.reshape(-1, d))
        count = h.new_zeros(b * n + 1).index_add(0, word.reshape(-1), h.new_ones(b * t))
        w = (total / count.clamp(min=1)[:, None])[:-1].reshape(b, n, d)
        return self.head(torch.cat([w, torch.cat([w[:, 1:], torch.zeros_like(w[:, :1])], 1)], -1))


def batch(sents: list[list[str]], pieces, longest: int = 200):
    prefix, rows = pieces("query:"), []
    n = max(map(len, sents))
    for tokens in sents:
        seq, at = [0, *prefix], [-1] * (1 + len(prefix))
        for k, t in enumerate(tokens):
            p = pieces(t)
            if len(seq) + len(p) > longest:
                break
            seq += p
            at += [k] * len(p)
        rows.append(([*seq, 2], [*at, -1]))
    size = (len(rows), max(len(i) for i, _ in rows))
    none = len(rows) * n
    ids, mask, word = np.ones(size, np.int64), np.zeros(size, np.int64), np.full(size, none, np.int64)
    for r, (i, w) in enumerate(rows):
        ids[r, : len(i)], mask[r, : len(i)] = i, 1
        word[r, : len(i)] = [r * n + k if k >= 0 else none for k in w]
    return torch.from_numpy(ids), torch.from_numpy(mask), torch.from_numpy(word), n


def predict(net: Tagger, sents: list[list[str]], pieces, size: int = 128) -> list[np.ndarray]:
    net.eval()
    order = sorted(range(len(sents)), key=lambda i: len(sents[i]))
    out: list[np.ndarray] = [np.zeros(0)] * len(sents)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for a in range(0, len(order), size):
            part = order[a : a + size]
            z = net(*batch([sents[i] for i in part], pieces)).float().numpy()
            for r, i in enumerate(part):
                out[i] = z[r, : len(sents[i])]
    net.train()
    return out


def measure(logits, labels, group) -> str:
    added = missed = n = yes = 0
    wrong = set()
    for z, y, g in zip(logits, labels, group):
        y = np.asarray(y)
        a, m = int(((z > 0) & (y == 0)).sum()), int(((z <= 0) & (y == 1)).sum())
        added, missed, n, yes = added + a, missed + m, n + int((y >= 0).sum()), yes + int((y == 1).sum())
        if a + m:
            wrong.add(g)
    hit = yes - missed
    p, r = hit / max(1, hit + added), hit / max(1, yes)
    return (f"words {n} ezafes {yes} added {added} missed {missed} wrong {100 * (added + missed) / n:.2f} % P {100 * p:.1f} R {100 * r:.1f} "
            f"F {200 * p * r / max(1e-9, p + r):.1f} sentences right {100 * (1 - len(wrong) / len(set(group))):.1f} %")


def is_word(token: str) -> bool:
    return any(c.isalnum() for c in token)


def marked(path: str, part: str) -> tuple[list, list, list]:
    rows = [r for r in json.loads(Path(path).read_text("utf-8")) if r["part"] == part]
    s = [(q["tok"], q["y"], r["id"]) for r in rows for q in r["sents"]]
    return [x[0] for x in s], [x[1] for x in s], [x[2] for x in s]


def train(a) -> None:
    from prep_ezafe import SECOND, optional

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    with open(a.scratch + "/work/structure/data.pkl", "rb") as f:
        D = pickle.load(f)
    H, types = D["hr"], D["types"]
    off, tok, label = H["off"], H["tok"], H["ez"].astype(np.float32)
    first = np.flatnonzero(np.isin(tok[:-1], [t for t, x in enumerate(types) if x in SECOND]))
    label[[i for i in first if optional(types[tok[i]], types[tok[i + 1]])]] = OPTIONAL
    with open(a.scratch + "/data/work/homorich.pkl", "rb") as f:
        source = [r["src"] for r in pickle.load(f)]
    machine = np.array([source[r].startswith("GPT") for r in H["row"]])
    size = np.diff(off)
    good = (np.add.reduceat(H["ez"] >= 0, off[:-1]) > 0) & (size > 2) & (size < 60)
    rows = np.flatnonzero(good & (H["split"] == 0) & (~machine | (rng.random(len(machine)) < a.machine)))
    rng.shuffle(rows)
    rows = rows[: a.limit] if a.limit else rows

    def corpus(i: int) -> tuple[list[str], np.ndarray]:
        return [types[t] for t in tok[off[i] : off[i + 1]]], label[off[i] : off[i + 1]]

    own = marked(a.own, "train") if a.marked else ([], [], [])
    dev = [corpus(i) for i in np.flatnonzero(good & (H["split"] == 1) & ~machine)[:4000]]
    held = marked(a.own, "dev") if os.path.exists(a.own) else ([], [], [])
    items = [(0, int(i)) for i in rows] + [(1, k) for k in range(len(own[0]))] * a.marked
    steps = int(a.epochs * len(items) / a.batch)
    print("corpus sentences", len(rows), "marked", len(own[0]), "x", a.marked, "steps", steps, flush=True)

    pieces, remap = word_pieces(a.encoder)
    net = Tagger(remap)
    if a.init:
        net.load_state_dict(torch.load(a.init))
    rates = [a.lr, 1e-3]
    opt = torch.optim.AdamW([{"params": net.m.parameters()}, {"params": net.head.parameters()}], lr=a.lr, weight_decay=0.01, foreach=True)
    last = os.path.join(a.out, "resume.pt")
    done, step = 0, 0
    if os.path.exists(last):
        q = torch.load(last)
        net.load_state_dict(q["net"])
        opt.load_state_dict(q["opt"])
        done = q["step"]
    t0, mean = time.time(), 0.0
    while step < steps:
        order = rng.permutation(len(items))
        batches = []
        for c in range(0, len(order), a.batch * 50):                    # sentences of similar length together
            part = sorted(order[c : c + a.batch * 50], key=lambda i: size[items[i][1]] if items[i][0] == 0 else len(own[0][items[i][1]]))
            some = [part[i : i + a.batch] for i in range(0, len(part), a.batch)]
            batches += [some[j] for j in rng.permutation(len(some))]
        for b in batches[: steps - step]:
            sents, labels = [], []
            for kind, i in (items[k] for k in b):
                t, y = (own[0][i], np.array(own[1][i], np.float32)) if kind else corpus(i)
                if a.bare and rng.random() < a.bare:
                    words = [k for k, x in enumerate(t) if is_word(x)]
                    if len(words) > 1:
                        t, y = [t[k] for k in words], y[words]
                sents.append(t)
                labels.append(y)
            step += 1
            if step <= done:
                continue
            x = batch(sents, pieces)
            y = np.full((len(b), x[3]), -1, np.float32)
            for r, v in enumerate(labels):
                y[r, : len(v)] = v
            known = torch.from_numpy((y >= 0).astype(np.float32))
            want = torch.from_numpy(np.clip(y, 0, 1)) * 0.96 + 0.02
            scale = min(1, step / 200) * max(0.02, 1 - step / steps)
            for g, rate in zip(opt.param_groups, rates):
                g["lr"] = rate * scale
            with torch.autocast("cpu", dtype=torch.bfloat16):
                z = net(*x)
            loss = (nn.functional.binary_cross_entropy_with_logits(z.float(), want, reduction="none") * known).sum() / known.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.m.parameters(), 1.0)
            opt.step()
            mean = 0.98 * mean + 0.02 * loss.item()
            if step % 300 == 0:
                torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step}, last + ".tmp")
                os.replace(last + ".tmp", last)
                print("step", step, f"{time.time() - t0:.0f} s loss {mean:.4f}", flush=True)
    print("corpus dev, natural rows:", measure(predict(net, [d[0] for d in dev], pieces), [d[1] for d in dev], range(len(dev))))
    if held[0]:
        print("marked, held out:", measure(predict(net, held[0], pieces), held[1], held[2]))
    torch.save(net.state_dict(), os.path.join(a.out, "tagger.pt"))
    if os.path.exists(last):
        os.remove(last)


def export(a) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import-untyped]

    _, remap = word_pieces(a.encoder)
    net = Tagger(remap)
    net.load_state_dict(torch.load(os.path.join(a.out, "tagger.pt")))
    net.eval()

    class States(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = net.m

        def forward(self, ids, mask):
            return self.m(input_ids=ids, attention_mask=mask).last_hidden_state

    ids = torch.tensor([[0, 5, 6, 2]])
    axes = {"ids": {0: "b", 1: "t"}, "mask": {0: "b", 1: "t"}, "h": {0: "b", 1: "t"}}
    big, name = os.path.join(a.out, "encoder_f32.onnx"), "ezafe_encoder.onnx"
    torch.onnx.export(States(), (ids, torch.ones_like(ids)), big, input_names=["ids", "mask"], output_names=["h"], dynamic_axes=axes, opset_version=17, dynamo=False)
    quantize_dynamic(big, os.path.join(a.export, name), weight_type=QuantType.QInt8, per_channel=True)      # per tensor loses accuracy
    torch.onnx.export(net.head, (torch.randn(3, 3 * DIM),), os.path.join(a.export, "ezafe.onnx"), input_names=["x"], output_names=["logit"],
                      dynamic_axes={"x": {0: "n"}, "logit": {0: "n"}}, opset_version=17, dynamo=False)
    path = Path(a.export) / "meta.json"
    meta = json.loads(path.read_text("utf-8"))
    meta |= {"ezafe_encoder": name, "ezafe_temperature": 1.0, "ezafe_bias": 0.0}
    path.write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
    if os.path.exists(kept := os.path.join(a.export, "model.pt")):                # the torch side of the parity test
        state = torch.load(kept, map_location="cpu")
        state.pop("ezafe", None)
        torch.save(state | {"tagger_head": net.head.state_dict()}, kept)
    print("written", name, f"{os.path.getsize(os.path.join(a.export, name)) / 1e6:.0f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=os.environ.get("PVE_SCRATCH", ""))
    ap.add_argument("--out", required=True)
    ap.add_argument("--export", default="", help="weights directory of the engine; nothing is trained")
    ap.add_argument("--encoder", default="", help="the pruned encoder (pt_prune.py): its tokenizer and pieces.npy")
    ap.add_argument("--own", default="", help="the output of prep_ezafe.py")
    ap.add_argument("--init", default="")
    ap.add_argument("--marked", type=int, default=0, help="copies of each marked sentence")
    ap.add_argument("--machine", type=float, default=0.35, help="share of the machine-written corpus rows that is used")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bare", type=float, default=0.0)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.environ.setdefault("HF_HOME", a.scratch + "/models/hf")
    a.encoder = a.encoder or a.scratch + "/work/structure/encoder_fa"
    a.own = a.own or a.scratch + "/work/structure/own_ezafe.json"
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    if a.export:
        export(a)
    else:
        train(a)


if __name__ == "__main__":
    main()
