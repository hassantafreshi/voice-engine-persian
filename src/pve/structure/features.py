"""Feature preparation for the structural model. No torch here: numpy only.

The model reads a sentence as a sequence of TOKENS that follow the word boundaries of the text
(words, and punctuation marks as tokens of their own). Inside a token it sees characters, plus the
identity of the token when it is a frequent one. A candidate reading is described by its phones, its
part(s) of speech, a few flags and the words of its gloss, never by a per-word class id: this is what
lets the model score a reading of a word it never met in training.
"""
from __future__ import annotations

import math
import re
import unicodedata
import zlib

import numpy as np

ZW = "\u200c"
_DIAC = re.compile("[\u064b-\u0652\u0670\u0640]")
_TRANS = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه", "أ": "ا", "إ": "ا", "ؤ": "و",
                        "\u200f": None, "\u200e": None, "\u00ad": None})
_PUNCT_CLASS = {".": ".", "…": ".", "،": "،", ",": "،", "؟": "؟", "?": "؟", "!": "!", ":": ":", "؛": "؛", ";": "؛",
                '"': '"', "«": '"', "»": '"', "“": '"', "”": '"', "'": '"', "(": "(", ")": ")", "[": "(", "]": ")",
                "-": "-", "–": "-", "—": "-", "ـ": "-"}
_LETTERS = "ءآئابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی"
CHARS = list(_LETTERS) + [ZW, "0", "a", ".", "،", "؟", "!", ":", "؛", '"', "(", ")", "-", "*"]
PAD, UNK, MASK = 0, 1, 2
CHAR_ID = {c: i + 3 for i, c in enumerate(CHARS)}
N_CHARS = len(CHARS) + 3
MAX_CHARS = 20

PHONES = "aeoAiupbtdkgq?fvszSZxhCjmnlryw"
PHONE_ID = {c: i + 2 for i, c in enumerate(PHONES)}
N_PHONES = len(PHONES) + 2
MAX_PHONES = 20

UPOS = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN", "PUNCT",
        "SCONJ", "SYM", "VERB", "X"]
UPOS_ID = {p: i for i, p in enumerate(UPOS)}
# reading description: multi-hot over UPOS, then flags
R_FLAGS = ["no_pos", "literary", "colloquial", "has_gloss"]
R_MORPH = ["Person=1", "Person=2", "Person=3", "Number=Plur", "Tense=Past", "Tense=Pres", "Mood=Imp", "Mood=Sub", "Polarity=Neg",
           "VerbForm=Part", "Clitic", "Ezafe", "Aspect=Imp"]
N_RFEAT = len(UPOS) + len(R_FLAGS) + len(R_MORPH)
GLOSS_BUCKETS = 1 << 15
MAX_GLOSS = 12
_STOP = frozenset(["the", "of", "a", "an", "to", "in", "and", "or", "for", "by", "on", "at", "as", "is", "be", "it", "with", "from", "that", "this", "into", "از", "به", "که", "را", "و", "در", "یا", "با", "است", "برای", "آن", "این", "یک", "هر", "بر", "تا", "هم", "نیز", "ای"])
_GLOSS_TOK = re.compile(r"[^\W\d_]+")


def clean(text: str) -> str:
    """Character normalisation; diacritics removed. Punctuation is kept."""
    t = unicodedata.normalize("NFC", str(text)).translate(_TRANS)
    return _DIAC.sub("", t)


_TOK = re.compile(r"[\w\u200c]+|[^\w\s\u200c]")


def tokenize(text: str) -> list[tuple[str, bool]]:
    """Text -> [(token, is_word)]. Words are whitespace-delimited runs (ZWNJ stays inside a word);
    every punctuation mark becomes its class character; runs of the same mark collapse."""
    out: list[tuple[str, bool]] = []
    for m in _TOK.finditer(clean(text).replace("_", " ")):
        s = m.group()
        if s[0].isalnum() or s[0] == ZW:
            s = re.sub(ZW + "+", ZW, s).strip(ZW)
            if s:
                out.append((s, True))
        else:
            c = _PUNCT_CLASS.get(s, "*")
            if not out or out[-1] != (c, False):
                out.append((c, False))
    return out


def punct_class(s: str) -> str:
    return _PUNCT_CLASS.get(s[:1], "*")


def char_ids(tok: str) -> np.ndarray:
    a = np.zeros(MAX_CHARS, np.int64)
    k = 0
    for c in tok:
        if k >= MAX_CHARS:
            break
        if c.isdigit():
            c = "0"
        elif c.isascii() and c.isalpha():
            c = "a"
        a[k] = CHAR_ID.get(c, UNK)
        k += 1
    if k == 0:
        a[0] = UNK
    return a


def phone_ids(phones: str) -> np.ndarray:
    a = np.zeros(MAX_PHONES, np.int64)
    for k, c in enumerate(phones[:MAX_PHONES]):
        a[k] = PHONE_ID.get(c, 1)
    return a


def gloss_ids(gloss: str | None) -> np.ndarray:
    a = np.zeros(MAX_GLOSS, np.int64)
    if not gloss:
        return a
    k = 0
    seen = set()
    for w in _GLOSS_TOK.findall(clean(gloss).lower()):
        if len(w) < 2 or w in _STOP or w in seen:
            continue
        seen.add(w)
        a[k] = 1 + zlib.crc32(w.encode("utf-8")) % (GLOSS_BUCKETS - 1)
        k += 1
        if k >= MAX_GLOSS:
            break
    return a


def reading_feats(pos, register: str = "", has_gloss: bool = False, feats: dict | None = None) -> np.ndarray:
    """pos: a tag, several joined by | , or a list. feats: the UD-style features of the reading (AltPOS adds tags)."""
    a = np.zeros(N_RFEAT, np.float32)
    if isinstance(pos, str):
        pos = [p for p in re.split(r"[|,/ ]+", pos) if p]
    pos = list(pos)
    if feats and feats.get("AltPOS"):
        pos += [p for p in re.split(r"[|,/ ]+", feats["AltPOS"]) if p]
    n = 0
    for p in pos:
        i = UPOS_ID.get(p)
        if i is not None:
            a[i] = 1.0
            n += 1
    b = len(UPOS)
    if n == 0:
        a[b] = 1.0
    if register == "literary":
        a[b + 1] = 1.0
    elif register == "colloquial":
        a[b + 2] = 1.0
    if has_gloss:
        a[b + 3] = 1.0
    if feats:
        b += len(R_FLAGS)
        for k, name in enumerate(R_MORPH):
            key, _, val = name.partition("=")
            v = feats.get(key)
            if v is not None and (not val or str(v) == val):
                a[b + k] = 1.0
    return a


def describe(readings) -> tuple[list[str], str, str, dict]:
    """The readings that share one sound, as one candidate: (pos tags, register, gloss, features).
    `readings`: objects with pos, lemma, sense, feats, register (ir.Reading)."""
    pos: list[str] = []
    feats: dict = {}
    gloss = ""
    register = None
    for r in readings:
        for p in re.split(r"[|,/ ]+", (r.pos or "") + " " + r.feats.get("AltPOS", "")):
            if p and p not in pos:
                pos.append(p)
        for k, v in r.feats.items():
            if k != "AltPOS":
                feats.setdefault(k, v)
        for x in (r.sense, r.lemma):
            if x and x not in gloss:
                gloss = (gloss + " " + x).strip()
        register = (r.register or "") if register is None or not r.register else register
    return pos, register or "", gloss, feats


def sense_flags(readings, sounds) -> list[bool]:
    """For each sound of a word (lists of reading indices): does it have a gloss? Ways to say one word
    (feats["VariantOf"], a glottal stop, a doubled consonant) share their gloss, as in pve.lexicon.all_glossed;
    all(flags) is that function's answer for the word."""
    from ..lexicon.pool import loose

    key = [loose(r.feats.get("VariantOf", r.phones)) for r in readings]
    glossed = {k for k, r in zip(key, readings) if r.sense and not r.pruned_by}
    return [any(key[j] in glossed for j in ids) for ids in sounds]


def description(form: str, pos, gloss: str) -> str:
    """The text of a candidate whose vector is compared with the sentence."""
    return f"{form} ({' '.join(pos)}): {gloss}"


N_EXT = 4


def ext_feats(word: float | None, shape: float | None) -> np.ndarray:
    """What the linear scorers say about a candidate: [word, has word, shape, has shape] (log-probabilities)."""
    a = np.zeros(N_EXT, np.float32)
    if word is not None and not math.isnan(word):
        a[0], a[1] = max(float(word), -12.0), 1.0
    if shape is not None and not math.isnan(shape):
        a[2], a[3] = max(float(shape), -12.0), 1.0
    return a


def stream(sentence) -> list[str]:
    """The tokens the model reads for an ir.Sentence: one per Word, in order, plus the terminal when the last
    word is not a punctuation mark."""
    tokens: list[str] = []
    for w in sentence.words:
        kind = getattr(w.kind, "value", w.kind)
        src = w.norm or w.text
        if kind == "punct":
            tokens.append(punct_class(clean(src)) if src else "*")
        elif kind == "word":
            parts = [t for t, isw in tokenize(src) if isw]
            tokens.append(ZW.join(parts) if parts else "*")
        elif kind == "number":
            tokens.append("0" * max(1, min(len(src), 8)))
        elif kind == "latin":
            tokens.append("a" * max(1, min(len(src), 8)))
        else:
            tokens.append("*")
    if tokens and sentence.terminal and getattr(sentence.words[-1].kind, "value", sentence.words[-1].kind) != "punct":
        tokens.append(punct_class(sentence.terminal))
    return tokens


def canonical(phones: str) -> str:
    """Same folding as pve.phonemes.canonical (kept here so that tools can run without the package)."""
    vowels = "aeoAiu"
    p = phones.replace("ei", "ey").replace("ou", "ow")
    if p[:1] == "?" and p[1:2] in vowels:
        p = p[1:]
    out: list[str] = []
    for i, c in enumerate(p):
        if out and out[-1] == c and c not in vowels:
            continue
        if c == "y" and out and out[-1] == "i" and p[i + 1 : i + 2] and p[i + 1] in vowels:
            continue
        out.append(c)
    return "".join(out)
