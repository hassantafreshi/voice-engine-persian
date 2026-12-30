"""What was said in a recording: exact scores of all candidate pronunciations of a whole sentence.

Three phone recognisers (CTC over IPA) listen; none of them knows Persian words, so they cannot be led by the text.
The sentence is a chain of words, each word a set of alternative phone strings, and a forward-backward pass over
that graph gives for every alternative the probability that it was spoken, summed over all alternatives of the
other words. The backends are combined by the mean of their log-probabilities.

Models are looked up in $PVE_ASR (the directories of `MODELS`). The licence of the two ZIPA models forbids commercial
use: this is a measuring tool, it does not ship.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

MODELS = {"zipa-small": ("zipa-small-crctc-ns-no-diacritics-700k", "model.onnx"),
          "zipa-large": ("zipa-large-crctc-ns-no-diacritics-780k", "model.int8.onnx"),
          "w2v": ("w2v2-espeak", "m.int8.onnx")}                       # wav2vec2-xlsr-53-espeak-cv-ft exported to ONNX
BACKENDS = tuple(MODELS)

# our phone (or a class of phones, see SOFT) -> the recognisers' symbols that count as it
IPA = {"a": "a æ ɐ aː ä æː ʌ", "e": "e ɛ ɪ eː e̞ ɛː ə eɪ", "o": "o ɔ ʊ oː o̞ oʊ", "A": "ɑ ɑː ɒ ɔː o ɔ oː o̞ oʊ", "i": "i iː ɨ", "u": "u uː ɯ",
       "p": "p pː", "b": "b bː", "t": "t tː", "d": "d dː", "k": "k kː", "g": "ɡ g ɡː", "q": "ɣ q ɢ ʁ qː", "?": "ʔ ʕ", "f": "f", "v": "v ʋ",
       "s": "s", "z": "z", "S": "ʃ", "Z": "ʒ", "x": "x χ", "h": "h ħ ɦ", "C": "tʃ tʃː", "j": "dʒ dʒː", "m": "m", "n": "n", "l": "l", "r": "ɾ r ɹ",
       "y": "j", "w": "w ʊ u", "Y": "j ɪ i", "N": "n m ŋ"}
SYMBOLS = list(IPA)
COLUMN = {s: i + 1 for i, s in enumerate(SYMBOLS)}          # column 0 is the blank
OTHER = len(SYMBOLS) + 1                                    # column of "something else was said here"
FLOOR = 1e-12
OTHER_ENTER, OTHER_PHONE = 4.0, 2.0                         # what it costs, in nats, to give a word up; per word and per phone


# ------------------------------------------------------------------------------------------------ recognisers
class Recogniser:
    def __init__(self, name: str, root: Path, threads: int = 2):
        import onnxruntime as ort
        self.name = name
        where, file = MODELS[name]
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        self.model = ort.InferenceSession(str(root / where / file), o, providers=["CPUExecutionProvider"])
        if name == "w2v":
            vocab = json.loads((root / where / "vocab.json").read_text("utf-8"))
        else:
            vocab = {x.split()[0]: int(x.split()[1]) for x in (root / where / "tokens.txt").read_text("utf-8").splitlines() if len(x.split()) == 2}
        self.vocab = vocab

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        """16 kHz mono -> probabilities [frames, vocabulary]."""
        return self._w2v(wav) if self.name == "w2v" else self._zipa(wav)

    def columns(self, p: np.ndarray) -> np.ndarray:
        """[frames, 1 + phones]. The columns overlap where one symbol may stand for two phones; the mark of a word
        boundary counts as silence."""
        v, out = self.vocab, np.empty((len(p), 1 + len(SYMBOLS)), np.float32)
        out[:, 0] = p[:, [v[x] for x in ("<pad>", "<blk>", "▁") if x in v]].sum(1)
        for k, s in enumerate(SYMBOLS):
            c = [v[x] for x in IPA[s].split() if x in v]
            out[:, k + 1] = p[:, c].sum(1) if c else 0.0
        return np.maximum(out, FLOOR)

    def _w2v(self, wav: np.ndarray) -> np.ndarray:
        x = np.asarray(wav, np.float32)
        z = self.model.run(None, {"x": ((x - x.mean()) / (x.std() + 1e-7))[None]})[0][0]
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def _zipa(self, wav: np.ndarray) -> np.ndarray:
        import kaldi_native_fbank as knf
        o = knf.FbankOptions()
        o.frame_opts.dither, o.frame_opts.snip_edges, o.frame_opts.samp_freq = 0.0, False, 16000
        o.mel_opts.num_bins, o.mel_opts.high_freq = 80, -400
        fb = knf.OnlineFbank(o)
        fb.accept_waveform(16000, np.asarray(wav, np.float32).tolist())
        fb.input_finished()
        x = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)]).astype(np.float32)
        return np.exp(self.model.run(None, {"x": x[None], "x_lens": np.array([len(x)], np.int64)})[0][0])


class Listener:
    """The recognisers with a cache of what they heard."""

    def __init__(self, cache: Path | None = None, backends: tuple[str, ...] = BACKENDS, root: Path | None = None, threads: int = 2):
        self.cache = cache
        self.models = {b: Recogniser(b, root or Path(os.environ["PVE_ASR"]), threads) for b in backends}

    def hear(self, key: str, wav) -> dict[str, np.ndarray]:
        """`wav`: a function that returns 16 kHz mono samples; it is called only when the cache has no answer."""
        out, samples = {}, None
        for b, model in self.models.items():
            f = self.cache / b / f"{key}.npz" if self.cache else None
            if f and f.exists():
                p = np.load(f)["p"].astype(np.float32)
            else:
                samples = wav() if samples is None else samples
                p = model(samples)
                if f:
                    f.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(f, p=np.where(p < 1e-6, 0, p).astype(np.float16))
            out[b] = model.columns(p)
        return out


# ------------------------------------------------------------------------------------------------ the graph
@dataclass(slots=True)
class Alt:
    """One way to say a word: [(symbol, may be left out)]. The words are chained by `Graph`."""
    phones: list[tuple[str, bool]]
    tag: object = None
    prior: float = 0.0                  # natural log, only relative to the other alternatives of the word


GIVE_UP = Alt([("*", False)], None, -OTHER_ENTER)           # a word of which none of the known pronunciations fits


@dataclass
class Graph:
    words: list[list[Alt]]
    split: bool = True                  # True: C is t S and j is d Z (the recogniser has no affricates)
    emit: list[int] = field(default_factory=list)
    owner: list[int] = field(default_factory=list)          # running number of the alternative, -1 for blanks between words

    def __post_init__(self) -> None:
        arcs: set[tuple[int, int]] = set()
        self.enter: dict[tuple[int, int], float] = {}       # arcs into an alternative from outside
        self.first: list[int] = []
        joint = self._state(0, -1)
        self.first.append(joint)
        arcs.add((joint, joint))
        exits: list[int] = []                               # tokens that may end the previous word
        n = 0
        for alts in self.words:
            following = self._state(0, -1)
            arcs.add((following, following))
            ends: list[int] = []
            for alt in alts:
                toks = self._expand(alt.phones)
                weight = float(np.exp(alt.prior))
                ids = [self._state(COLUMN.get(s, OTHER), n) for s, _ in toks]
                blanks = [self._state(0, n) for _ in toks[:-1]]
                for j, s in enumerate(ids):
                    arcs.add((s, s))
                    if j < len(blanks):
                        arcs |= {(s, blanks[j]), (blanks[j], blanks[j])}
                    for i in range(j + 1, len(ids)):
                        if self.emit[s] != self.emit[ids[i]]:
                            arcs.add((s, ids[i]))
                        arcs.add((blanks[j], ids[i]))
                        if not toks[i][1]:
                            break
                    if all(o for _, o in toks[:j]):         # may start the word
                        self.enter[joint, s] = weight
                        self.enter |= {(e, s): weight for e in exits if self.emit[e] != self.emit[s]}
                        if joint == 0:
                            self.first.append(s)
                    if all(o for _, o in toks[j + 1:]):     # may end it
                        ends.append(s)
                        arcs.add((s, following))
                n += 1
            joint, exits = following, ends
        self.last = [joint, *exits]
        self.count = n
        m = len(self.emit)
        inner = np.array(sorted(arcs))
        outer = np.array(sorted(self.enter))
        weights = np.array([self.enter[x] for x in sorted(self.enter)])
        both = np.concatenate([inner, outer])
        self.step = csr_matrix((np.concatenate([np.ones(len(inner)), weights]), (both[:, 1], both[:, 0])), shape=(m, m))       # row = to
        self.back = self.step.T.tocsr()
        self.into = csr_matrix((weights, (outer[:, 1], outer[:, 0])), shape=(m, m))
        self.start = np.zeros(m)
        for s in self.first:
            self.start[s] = self.enter.get((0, s), 1.0)

    def _state(self, column: int, owner: int) -> int:
        self.emit.append(column)
        self.owner.append(owner)
        return len(self.emit) - 1

    def _expand(self, phones: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
        if not self.split:
            return phones
        out = []
        for s, o in phones:
            out += [("t", o), ("S", o)] if s == "C" else [("d", o), ("Z", o)] if s == "j" else [(s, o)]
        return out

    def run(self, p: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        """-> (log-probability of every alternative given that the sentence was said, log-likelihood of the sentence,
        [the frame around which each alternative is centred])."""
        other = p[:, :1] + np.exp(-OTHER_PHONE) * (1 - p[:, :1])
        em = np.concatenate([p, other], 1)[:, self.emit].astype(np.float64)
        T, m = em.shape
        a, c = np.zeros((T, m)), np.zeros(T)
        x = self.start * em[0]
        for t in range(T):
            if t:
                x = (self.step @ a[t - 1]) * em[t]
            c[t] = x.sum()
            if not c[t] > 0:
                return np.full(self.count, -np.inf), -np.inf, np.full(self.count, -1.0)
            a[t] = x / c[t]
        b = np.zeros(m)
        b[self.last] = 1.0
        z = a[-1] @ b
        if not z > 0:
            return np.full(self.count, -np.inf), -np.inf, np.full(self.count, -1.0)
        b /= z
        owner = np.array(self.owner)
        mass, centre = np.zeros(m), np.zeros(m)
        for t in range(T - 1, -1, -1):
            if t:
                w = (self.into @ a[t - 1]) * em[t] * b / c[t]
                mass += w
                centre += t * w
                b = self.back @ (em[t] * b) / c[t]
            else:
                mass += self.start * em[0] * b / c[0]
        total, when = np.zeros(self.count), np.zeros(self.count)
        inside = owner >= 0
        np.add.at(total, owner[inside], mass[inside])
        np.add.at(when, owner[inside], centre[inside])
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(total), float(np.log(c).sum() + np.log(z)), when / total


def listen(heard: dict[str, np.ndarray], words: list[list[Alt]]) -> tuple[list[np.ndarray], float]:
    """Score a sentence. -> (per word the combined log-probability of each alternative, -log-likelihood per phone)."""
    graphs = {split: Graph(words, split) for split in {b != "w2v" for b in heard}}
    total, cost = 0.0, 0.0
    for b, p in heard.items():
        lp, ll, _ = graphs[b != "w2v"].run(p)
        total = total + np.maximum(lp, -400.0)
        cost -= ll
    total = total / len(heard)
    size = sum(min(sum(not o for _, o in a.phones) for a in alts) for alts in words)
    out, n = [], 0
    for alts in words:
        out.append(total[n:n + len(alts)])
        n += len(alts)
    return out, cost / len(heard) / max(size, 1)


def free(p: np.ndarray) -> str:
    """What the recogniser hears without any text, for people to look at."""
    names = ["", *SYMBOLS]
    skip = {COLUMN[s] for s in "wYN"}
    order = np.array([0 if k in skip else 1 for k in range(p.shape[1])])
    q = p * order
    q[:, COLUMN["A"]] *= 0.55                                # its column includes o
    out, prev = [], 0
    for k in q.argmax(1):
        if k != prev and k:
            out.append(names[k])
        prev = k
    return "".join(out)
