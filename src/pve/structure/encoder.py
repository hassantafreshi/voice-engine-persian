"""The pretrained sentence encoder at run time: ONNX (int8) through onnxruntime and the SentencePiece tokenizer.

    enc = Encoder("/path/to/weights")          # encoder.onnx, sentencepiece.bpe.model, optionally pieces.npy
    words, sentence = enc.states(tokens)       # one vector per token (mean of its word pieces) and the mean of all

The model is multilingual-e5-small (MIT). Its tokenizer needs the `sentencepiece` package (Apache-2.0, a 2 MB wheel
without dependencies); nothing else is added to numpy and onnxruntime. `pieces.npy`, when present, maps the piece
ids of the tokenizer to the rows of a smaller embedding table (pieces Persian text does not use are left out and
read as unknown).
"""
from __future__ import annotations

import os

import numpy as np

BOS, EOS, UNK = 0, 2, 3
PREFIX = "query:"            # the model was trained with this word in front of every text
MAX_PIECES = 480


class Encoder:
    def __init__(self, path: str, threads: int = 1, file: str = "encoder.onnx"):
        import onnxruntime as ort  # type: ignore[import-untyped]
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor(model_file=os.path.join(path, "sentencepiece.bpe.model"))
        remap = os.path.join(path, "pieces.npy")
        self.remap = np.load(remap) if os.path.exists(remap) else None
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(os.path.join(path, file), so, providers=["CPUExecutionProvider"])
        self.dim = int(self.sess.get_outputs()[0].shape[-1])
        self._prefix = self._ids(PREFIX)
        self._cache: dict[str, list[int]] = {}

    def _ids(self, text: str) -> list[int]:
        ids = [i + 1 for i in self.sp.encode(text)] or [UNK]      # the model's ids are the tokenizer's plus one
        if self.remap is not None:
            ids = [int(self.remap[i]) for i in ids]
        return ids

    def pieces(self, token: str) -> list[int]:
        ids = self._cache.get(token)
        if ids is None:
            ids = self._ids(token)
            if len(self._cache) < 200000:
                self._cache[token] = ids
        return ids

    def _run(self, ids: list[int]) -> np.ndarray:
        x = np.array([ids], np.int64)
        return self.sess.run(None, {"ids": x, "mask": np.ones_like(x)})[0][0]

    def states(self, tokens: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """[T, dim] one vector per token, [dim] the mean over the sentence. A very long sentence is read in parts."""
        out = np.zeros((len(tokens), self.dim), np.float32)
        means: list[np.ndarray] = []
        weights: list[int] = []
        a = 0
        while a < len(tokens) or not means:
            ids = [BOS, *self._prefix]
            spans: list[tuple[int, int]] = []
            b = a
            while b < len(tokens):
                p = self.pieces(tokens[b])
                if spans and len(ids) + len(p) > MAX_PIECES:
                    break
                p = p[: MAX_PIECES - len(ids)]
                spans.append((len(ids), len(ids) + len(p)))
                ids += p
                b += 1
            h = self._run([*ids, EOS])
            for k, (s, e) in enumerate(spans):
                out[a + k] = h[s:e].mean(0)
            means.append(h.mean(0))
            weights.append(len(h))
            a = max(b, a + 1) if spans else len(tokens)
        return out, np.average(np.stack(means), axis=0, weights=weights).astype(np.float32)

    def text(self, text: str) -> np.ndarray:
        """[dim] the mean vector of a free text (the description of a reading)."""
        ids = [BOS, *self._prefix, *self._ids(text)[: MAX_PIECES], EOS]
        return self._run(ids).mean(0)
