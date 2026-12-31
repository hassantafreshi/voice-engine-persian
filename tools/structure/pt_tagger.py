"""Fine-tune the pretrained encoder: ezafe, and with --reading also the readings of the homographs.

  python tools/structure/pt_tagger.py --out RUN_A                                               # the corpus alone, about 3,600 steps
  python tools/structure/pt_tagger.py --out RUN --init RUN_A/tagger.pt --lr 3e-5 --machine 0 --limit 40000 --marked 6 --bare 0.3
  python tools/structure/pt_tagger.py --out RUN --export WEIGHTS_DIR                            # into the weights of the engine

  python tools/structure/pt_tagger.py --out RUN --init RUN_A/tagger.pt --lr 3e-5 --reading 250000 --rare 0.5 --marked 4 --limit 60000   # both tasks

First run: HomoRich train rows (CC0; labels derived from the phones, prep.py). Second run: the marked sentences of
prep_ezafe.py (part "train" only), --marked copies of each, mixed with corpus rows; --bare is the share of sentences read
without punctuation, as speech transcripts come. All layers are trained, in bfloat16. A run that was stopped goes on from its last
checkpoint (every 300 steps).
--reading N adds N labelled words, chosen and weighted as in pt_train.py (class Rows, same options), and its reading head.
The descriptions of the readings go through the same encoder and are trained too: what is learned must hold for a word that
was never labelled. --holdout N hides N words altogether, to measure that. The ezafe labels of these sentences count as well.
--part tune (default) reports what choices are made on; --part held the held-out sentences, once, for the finished recipe.
--export writes ezafe_encoder.onnx (int8 per channel) and ezafe.onnx, and names the encoder in meta.json; the weights of the
combiner are then fitted by ezafe_fit.py. After a run with --reading it writes a new encoder directory instead (encoder.onnx,
the tokenizer, ezafe.onnx): pt_feats.py --encoder DIR and pt_export.py --run RUN --encoder DIR make the weights from it.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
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
        self.reading: nn.Module | None = None

    def states(self, ids, mask, word, n):
        """-> [rows, n, DIM] word vectors, [rows, DIM] the mean over the sentence, as pve.structure.encoder.
        word: for each piece the running number of its word in the batch, the last number for none; n: words per row"""
        h = self.m(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        b, t, d = h.shape
        total = h.new_zeros(b * n + 1, d).index_add(0, word.reshape(-1), h.reshape(-1, d))
        count = h.new_zeros(b * n + 1).index_add(0, word.reshape(-1), h.new_ones(b * t))
        w = (total / count.clamp(min=1)[:, None])[:-1].reshape(b, n, d)
        m = mask[..., None].float()
        return w, (h * m).sum(1) / m.sum(1)

    def ezafe(self, w):
        return self.head(torch.cat([w, torch.cat([w[:, 1:], torch.zeros_like(w[:, :1])], 1)], -1))

    def forward(self, ids, mask, word, n):
        return self.ezafe(self.states(ids, mask, word, n)[0])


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


def describe(net: Tagger, texts: list[str], pieces) -> torch.Tensor:
    """[texts, DIM] the vectors of descriptions, as Encoder.text"""
    with torch.autocast("cpu", dtype=torch.bfloat16):
        return net.states(*batch([[t] for t in texts], pieces))[1].float()


class Reading:
    """The labelled words of pt_train.Rows as sentences for the encoder."""

    def __init__(self, rows, pieces):
        from pve.structure import features as F

        self.rows, self.pieces = rows, pieces
        self.text = [F.description(r[0], r[2], r[4]) for r in rows.D["readings"]]

    def sentence(self, item) -> tuple[list[str], int, int]:
        """the tokens, the place of the word, the sentence in the corpus (-1: a written one)"""
        p, i = item
        R = self.rows
        types = R.D["types"]
        if p == 2:
            return [types[t] for t in R.own[i][0]], int(R.own[i][1]), -1
        s = R.H["g_sent"][R.G[i]]
        return [types[t] for t in R.H["tok"][R.H["off"][s] : R.H["off"][s + 1]]], int(R.H["g_tok"][R.G[i]]), int(s)

    def choose(self, rng, n: int) -> list[tuple[int, int]]:
        """n labelled words in the shares of --mix, no row again before all of its pool were used"""
        out = []
        for p, (pool, share) in enumerate(zip(self.rows.pools, self.rows.mix)):
            want = round(n * share)
            if want:
                order = np.concatenate([rng.permutation(pool) for _ in range(want // len(pool) + 1)])
                out += [(p, int(i)) for i in order[:want]]
        return out

    def vectors(self, net: Tagger, items, size: int):
        """readings -> description vectors, for the words of these items whose every sound has a gloss; size: how many go
        through the encoder at once (sorted by length)"""
        ids = sorted({r for c in map(self.rows.candidates, items) if self.rows.complete(c) for r in c})
        texts = sorted({self.text[r] for r in ids}, key=lambda t: (len(t), t))
        at = {t: k for k, t in enumerate(texts)}
        table = torch.cat([describe(net, texts[k : k + size], self.pieces) for k in range(0, len(texts), size)] + [torch.zeros(1, DIM)])
        return lambda r: table[[at.get(self.text[k], len(texts)) for k in r]]

    def context(self, net: Tagger, items) -> torch.Tensor:
        out = torch.zeros(len(items), 2 * DIM)
        sents = [self.sentence(x) for x in items]
        order = sorted(range(len(items)), key=lambda i: len(sents[i][0]))
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            for a in range(0, len(order), 128):
                part = order[a : a + 128]
                w, s = net.states(*batch([sents[i][0] for i in part], self.pieces))
                out[part] = torch.cat([w[range(len(part)), [sents[i][1] for i in part]], s], 1).float()
        return out

    def report(self, net: Tagger, out: str) -> dict[str, str]:
        net.eval()
        with torch.no_grad():
            vector = self.vectors(net, self.rows.dev, 256)
            res = self.rows.report(net.reading, lambda items: self.context(net, items), vector, out)
        net.train()
        return res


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
    import pt_train
    from prep_ezafe import SECOND, optional

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    pieces, remap = word_pieces(a.encoder)
    rd = Reading(pt_train.Rows(a), pieces) if a.reading else None
    if rd:
        D = rd.rows.D
    else:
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
    use = ~machine | (rng.random(len(machine)) < a.machine)                      # whose ezafe labels are trained on
    rows = np.flatnonzero(good & (H["split"] == 0) & use)
    rng.shuffle(rows)
    rows = rows[: a.limit] if a.limit >= 0 else rows

    def corpus(i: int) -> tuple[list[str], np.ndarray]:
        return [types[t] for t in tok[off[i] : off[i + 1]]], label[off[i] : off[i + 1]]

    own = marked(a.own, "train") if a.marked else ([], [], [])
    words = [(x, *rd.sentence(x)) for x in rd.choose(rng, a.reading)] if rd else []
    items = [(0, int(i)) for i in rows] + [(1, k) for k in range(len(own[0]))] * a.marked + [(2, k) for k in range(len(words))]
    length = [size[i] if kind == 0 else len(own[0][i]) if kind == 1 else len(words[i][1]) for kind, i in items]
    steps = int(a.epochs * len(items) / a.batch)
    print("corpus sentences", len(rows), "marked", len(own[0]), "x", a.marked, "readings", len(words), "steps", steps, flush=True)

    def example(kind: int, i: int, dice) -> tuple[list[str], np.ndarray, int]:
        """tokens, ezafe labels, the place of the word whose reading is asked"""
        at = -1
        if kind == 0:
            t, y = corpus(i)
        elif kind == 1:
            t, y = own[0][i], np.array(own[1][i], np.float32)
        else:
            _, t, at, s = words[i]
            y = corpus(s)[1] if s >= 0 and use[s] and good[s] else np.full(len(t), OPTIONAL, np.float32)
        if a.bare and dice.random() < a.bare:
            kept = [k for k, x in enumerate(t) if is_word(x) or k == at]
            if len(kept) > 1:
                t, y, at = [t[k] for k in kept], y[kept], kept.index(at) if at >= 0 else -1
        return t, y, at

    net = Tagger(remap)
    if a.init:
        net.load_state_dict({k: v for k, v in torch.load(a.init).items() if not k.startswith("reading.")})
    groups = [{"params": list(net.m.parameters())}, {"params": list(net.head.parameters())}]
    rates = [a.lr, 1e-3]
    if rd:
        net.reading = pt_train.Head(DIM, rd.rows.n_ident)
        groups.append({"params": list(net.reading.parameters())})
        rates.append(1e-3)
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.01, foreach=True)
    last = os.path.join(a.out, "resume.pt")
    done, step = 0, 0
    if os.path.exists(last):
        q = torch.load(last)
        net.load_state_dict(q["net"])
        opt.load_state_dict(q["opt"])
        done = q["step"]
    t0, mean = time.time(), np.zeros(2)
    while step < steps:
        order = rng.permutation(len(items))
        batches = []
        for c in range(0, len(order), a.batch * 50):                    # sentences of similar length together
            part = sorted(order[c : c + a.batch * 50], key=lambda i: length[i])
            some = [part[i : i + a.batch] for i in range(0, len(part), a.batch)]
            batches += [some[j] for j in rng.permutation(len(some))]
        for b in batches[: steps - step]:
            step += 1
            if step <= done:
                continue
            dice = np.random.default_rng([a.seed, step])
            sents, labels, places = zip(*(example(items[k][0], items[k][1], dice) for k in b))
            x = batch(list(sents), pieces)
            y = np.full((len(b), x[3]), -1, np.float32)
            for r, v in enumerate(labels):
                y[r, : len(v)] = v
            known = torch.from_numpy((y >= 0).astype(np.float32))
            want = torch.from_numpy(np.clip(y, 0, 1)) * 0.96 + 0.02
            scale = min(1, step / 200) * max(0.02, 1 - step / steps)
            for g, rate in zip(opt.param_groups, rates):
                g["lr"] = rate * scale
            with torch.autocast("cpu", dtype=torch.bfloat16):
                w, s = net.states(*x)
                z = net.ezafe(w)
            ez = (nn.functional.binary_cross_entropy_with_logits(z.float(), want, reduction="none") * known).sum() / known.sum().clamp(min=1)
            loss, asked = a.ezafe * ez, [r for r, place in enumerate(places) if place >= 0]
            if rd and asked:
                some = [words[items[b[r]][1]][0] for r in asked]
                ctx = torch.cat([w[asked, [places[r] for r in asked]], s[asked]], 1).float()
                said = rd.rows.loss(net.reading, ctx, rd.rows.batch(some, True, dice, rd.vectors(net, some, 32)))
                loss = loss + said * len(asked) / a.batch
                mean[1] = 0.98 * mean[1] + 0.02 * said.item()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.m.parameters(), 1.0)
            opt.step()
            mean[0] = 0.98 * mean[0] + 0.02 * ez.item()
            if step % 300 == 0:
                torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step}, last + ".tmp")
                os.replace(last + ".tmp", last)
            if step % 100 == 0:
                print("step", step, f"{time.time() - t0:.0f} s ezafe {mean[0]:.4f} reading {mean[1]:.4f}", flush=True)
    torch.save(net.state_dict(), os.path.join(a.out, "tagger.pt"))
    if a.ezafe:
        natural = np.flatnonzero(good & (H["split"] == 1) & ~machine & ((np.arange(len(good)) % 4 == 0) == (a.part == "tune")))[:4000]
        dev = [corpus(i) for i in natural]
        print("corpus, natural rows,", a.part + ":", measure(predict(net, [d[0] for d in dev], pieces), [d[1] for d in dev], range(len(dev))), flush=True)
        if os.path.exists(a.own):
            texts, truth, group = marked(a.own, "tune" if a.part == "tune" else "dev")
            print("marked,", a.part + ":", measure(predict(net, texts, pieces), truth, group), flush=True)
    if rd:
        torch.save(rd.rows.checkpoint(net.reading), os.path.join(a.out, "final.pt"))
        for k, v in rd.report(net, a.out).items():
            print("reading,", a.part + ":", k, v, flush=True)
    if os.path.exists(last):
        os.remove(last)


def export(a) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import-untyped]

    _, remap = word_pieces(a.encoder)
    state = torch.load(os.path.join(a.out, "tagger.pt"))
    both = any(k.startswith("reading.") for k in state)
    net = Tagger(remap)
    net.load_state_dict({k: v for k, v in state.items() if not k.startswith("reading.")})
    net.eval()
    os.makedirs(a.export, exist_ok=True)

    class States(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = net.m

        def forward(self, ids, mask):
            return self.m(input_ids=ids, attention_mask=mask).last_hidden_state

    ids = torch.tensor([[0, 5, 6, 2]])
    axes = {"ids": {0: "b", 1: "t"}, "mask": {0: "b", 1: "t"}, "h": {0: "b", 1: "t"}}
    big, name = os.path.join(a.out, "encoder_f32.onnx"), "encoder.onnx" if both else "ezafe_encoder.onnx"
    torch.onnx.export(States(), (ids, torch.ones_like(ids)), big, input_names=["ids", "mask"], output_names=["h"], dynamic_axes=axes, opset_version=17, dynamo=False)
    quantize_dynamic(big, os.path.join(a.export, name), weight_type=QuantType.QInt8, per_channel=True)      # per tensor loses accuracy
    torch.onnx.export(net.head, (torch.randn(3, 3 * DIM),), os.path.join(a.export, "ezafe.onnx"), input_names=["x"], output_names=["logit"],
                      dynamic_axes={"x": {0: "n"}, "logit": {0: "n"}}, opset_version=17, dynamo=False)
    print("written", name, f"{os.path.getsize(os.path.join(a.export, name)) / 1e6:.0f} MB")
    if both:                                                     # an encoder directory for pt_feats.py and pt_export.py
        for fn in ("sentencepiece.bpe.model", "pieces.npy"):
            shutil.copyfile(os.path.realpath(os.path.join(a.encoder, fn)), os.path.join(a.export, fn))
        return
    path = Path(a.export) / "meta.json"
    meta = json.loads(path.read_text("utf-8"))
    meta |= {"ezafe_encoder": name, "ezafe_temperature": 1.0, "ezafe_bias": 0.0}
    path.write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
    if os.path.exists(kept := os.path.join(a.export, "model.pt")):                # the torch side of the parity test
        state = torch.load(kept, map_location="cpu")
        state.pop("ezafe", None)
        torch.save(state | {"tagger_head": net.head.state_dict()}, kept)


def main():
    from pt_train import options

    ap = argparse.ArgumentParser()
    options(ap)
    ap.add_argument("--out", required=True)
    ap.add_argument("--export", default="", help="weights directory of the engine; nothing is trained")
    ap.add_argument("--encoder", default="", help="the pruned encoder (pt_prune.py): its tokenizer and pieces.npy")
    ap.add_argument("--own", default="", help="the output of prep_ezafe.py")
    ap.add_argument("--init", default="")
    ap.add_argument("--marked", type=int, default=0, help="copies of each marked sentence")
    ap.add_argument("--machine", type=float, default=0.35, help="share of the machine-written corpus rows that is used")
    ap.add_argument("--limit", type=int, default=-1, help="corpus sentences for the ezafe alone, -1 all")
    ap.add_argument("--reading", type=int, default=0, help="labelled words for the readings, 0: ezafe only")
    ap.add_argument("--ezafe", type=float, default=1.0, help="weight of the ezafe loss, 0: readings only")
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
