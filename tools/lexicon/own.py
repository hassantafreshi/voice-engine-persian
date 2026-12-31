"""The project's own dictionary: entries written by an AI model and reviewed by a second one -> own.tsv.

Input, one JSON object per line:
  words*.jsonl    {"word", "readings": [{"phones", "pos", "usual", "gloss_en", "kind", ...}], "sure", "stem"}
  senses*.jsonl   {"word", "readings": [{"phones", "phones_full", "pos", "lemma", "gloss_en", "gloss_fa", "usual",
                   "register", "real", "variant_of", "sure"}]}

What the writers do and the lexicon needs otherwise:
* a written ezafe («وزرای»، «کتاب‌های») is given without its -ye, or with it; here always "phones+ye";
* an inflected form also teaches its stem («مشروطه‌خواهان» -> «مشروطه‌خواه») when no other source lists the stem: the grammar
  builds the other forms of it. Its gloss stays behind: "his or her face" is no meaning of «صورت»;
* a free variant points to the main reading (`VariantOf`), a reading the reviewer rejects has the weight 0.
"""
from __future__ import annotations

import collections
import json
import re
import sys
from collections.abc import Collection
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE)]
from convert import regular

from pve.lexicon.nouns import ENDINGS, sound_class
from pve.lexicon.pool import strict
from pve.lexicon.spelling import ZWNJ, consistent, fold, well_formed
from pve.lexicon.verbs import _squeeze
from pve.phonemes import is_valid

SURE, UNSURE = 6.0, 1.5              # weight of an entry, in occurrences: as much as one careful dictionary, or a hint
POS = {"X": "", "LETTER": ""}
REGISTER = {"colloquial": "colloquial", "literary": "literary"}
Row = list[Any]                            # [phones, pos, weight, register, sense, feats]


def rows(paths):
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def clean(text: str) -> str:
    return re.sub(r"[\t\n|]+", " ", text or "").strip(" ;,.")


def sense_of(r: dict) -> str:
    return " / ".join(x for x in (clean(r.get("gloss_en", "")), clean(r.get("gloss_fa", ""))) if x)


def written_ezafe(word: str, ph: str) -> str:
    """phones -> phones+ye when the last letter of the word is nothing but the ezafe."""
    if word[-1:] != "ی" or len(word) < 3:
        return ph
    base = word[:-1].rstrip(ZWNJ)
    if ph.endswith("ye") and ph[-3:-2] in tuple("Aueo") and consistent(base, ph[:-2]):
        ph = ph[:-2]
    elif not (ph[-1] in "Aueo" and consistent(base, ph)):
        return ph
    return ph + "+ye"


def ends_well(word: str, ph: str) -> bool:
    """Is the last sound one that the last letter can write? The ending was cut off without its vowel in surat-eS -> surate,
    hame-aS -> hama, kufti-am -> kuftiy."""
    if ph.endswith("iy") or ph[-1] == "a" and len(word) > 2:
        return False
    return ph[-1] not in "aeo" or word[-1] == "و" or word[-1] == "ه" and ph[-1] != "o"


def stem_of(word: str, stem: str, ph: str) -> str | None:
    """The sound of `stem`, when `word` is that stem with an ending of the grammar."""
    ezafe = ph.endswith("+ye")
    ph = ph.removesuffix("+ye")
    if stem.endswith("ه") and word.startswith(stem[:-1]) and not word.startswith(stem):      # زنده: زندگان، زندگی; جمله: جملات
        for let, tail in (("گان", "gAn"), ("گی", "gi"), ("ات", "At")):
            if word.startswith(let, len(stem) - 1) and (k := ph.rfind(tail)) > 0:
                base = ph[:k] + ("e" if tail == "At" else "")
                return base if base.endswith("e") and consistent(stem, base) and well_formed(base) else None
    if not word.startswith(stem) or word == stem:
        return None
    rest = _squeeze(word[len(stem):].lstrip(ZWNJ))[0]
    found: dict[str, float] = {}
    for table in ENDINGS.values():
        for end in table.get(rest, ()):
            if ezafe != (dict(end.feats).get("Ezafe") == "ye"):
                continue
            tail = end.phones.lstrip("<")
            if not ph.endswith(tail):
                continue
            base = ph[: len(ph) - len(tail)] + ("e" if end.phones[:1] == "<" else "")
            if ENDINGS[sound_class(stem, base)] is table and consistent(stem, base) and well_formed(base) and ends_well(stem, base):
                found[base] = max(found.get(base, 0.0), end.weight)
    return max(found, key=found.__getitem__) if found else None


def build(directory: Path, problems: list[str] | None = None, listed: Collection[str] = ()) -> dict[str, list[Row]]:
    """`listed`: the words of the other sources, which need no stem from here."""
    problems = [] if problems is None else problems
    out: dict[str, list[Row]] = {}
    stems: dict[str, dict[str, Row]] = collections.defaultdict(dict)

    def readings(d: dict) -> list[Row]:
        word, got = fold(d["word"]), []
        given = {r["phones"]: r.get("phones_full") or r["phones"] for r in d["readings"]}
        for r in d["readings"]:
            ph = regular(word, written_ezafe(word, r.get("phones_full") or r["phones"]))
            bare = ph.removesuffix("+ye")
            spelled = word[:-1].rstrip(ZWNJ) if ph != bare else word
            if not is_valid(bare) or not consistent(spelled, bare):
                if r.get("real", True):                      # «انداز» after a consonant, «ک گ»: two people read it, so it stays
                    problems.append(f"{word}\t{ph}\tdoes not fit its spelling")
                if not is_valid(bare):
                    continue
            real = r.get("real", True)
            sure = r.get("sure", d.get("sure", True)) and d.get("sure", True)
            usual = float(r.get("usual") or 0.0) if real else 0.0
            feats = {}
            if v := r.get("variant_of"):
                feats["VariantOf"] = regular(word, written_ezafe(word, given.get(v, v))).removesuffix("+ye")
                if feats["VariantOf"] == bare:
                    del feats["VariantOf"]
            if word.startswith("ال") and r.get("kind") == "fragment" and bare[:2] in ("?o", "?a"):
                feats["Liaison"] = "1"                       # «حجت الاسلام»: the ? goes after a word
            row: Row = [ph, POS.get(r["pos"], r["pos"]), usual * (SURE if sure else UNSURE), REGISTER.get(r.get("register", ""), ""),
                        sense_of(r) if real else "", feats]
            got.append(row)
        if len({g[0] for g in got}) < len(got):              # two spellings of one reading that are the same now: gerA, garA
            merged: dict[str, Row] = {}
            for g in sorted(got, key=lambda g: ("VariantOf" in g[5], -g[2])):
                if g[0] in merged:
                    merged[g[0]][2] += g[2]
                else:
                    merged[g[0]] = g
            got = list(merged.values())
        main = {g[0].removesuffix("+ye") for g in got if g[2] > 0 and "VariantOf" not in g[5]}
        for g in got:                                        # a variant of a variant, or of a reading that is not there
            if "VariantOf" in g[5] and g[5]["VariantOf"] not in main:
                del g[5]["VariantOf"]
        by = {g[0]: g for g in got}
        for g in got:                                        # begozArad is the word, begzArad the quick way to say it
            full = by.get(g[5].get("VariantOf", ""))
            if full and g[0].startswith(("begz", "bogz")) and g[2] > full[2]:
                g[2], full[2] = full[2], g[2]
        return got

    for kind in ("words", "senses"):
        for d in rows(sorted(directory.rglob(f"{kind}_*.jsonl"))):
            if "readings" not in d:
                continue
            word, got = fold(d["word"]), readings(d)
            if not got or not any(g[2] > 0 for g in got):
                continue
            lemma = {strict(regular(word, r.get("phones_full") or r["phones"])): fold(r.get("lemma") or d.get("stem") or "") for r in d["readings"]}
            for g in got:
                bare = strict(g[0].removesuffix("+ye"))
                stem = lemma.get(bare) or lemma.get(bare + "ye") or ""
                if not stem or stem == word or g[2] <= 0 or g[1] == "VERB" and kind == "senses":
                    continue
                base = stem_of(word, stem, g[0])
                if base is None:
                    if kind == "words":
                        problems.append(f"{word}\t{g[0]}\tis not {stem} + an ending")
                    continue
                g[5]["Form"] = "1"
                old = stems[stem].get(strict(base))
                feats = {}
                if "VariantOf" in g[5] and (main := stem_of(word, stem, g[5]["VariantOf"] + ("+ye" if g[0].endswith("+ye") else ""))):
                    feats["VariantOf"] = main
                if old is None or old[2] < g[2]:
                    stems[stem][strict(base)] = [base, g[1], g[2], g[3], "", feats]
            if word in out:                                  # in both lists: the second look has the glosses
                problems.append(f"{word}\t-\tin both lists")
            out[word] = got
    for stem, by in stems.items():
        if stem not in out and stem not in listed:           # seen in one form: that says nothing about the other readings of the stem
            out[stem] = [[ph, pos, 0.5 * w, reg, sense, {**feats, "Part": "1"}] for ph, pos, w, reg, sense, feats in by.values()]
    return out


def write(table: dict[str, list[Row]], path: Path) -> tuple[int, int, int]:
    lines = []
    for word, items in table.items():
        cells = []
        for ph, pos, w, reg, sense, feats in sorted(items, key=lambda r: -r[2]):
            f = [ph, pos, f"{round(w, 2):g}", {"literary": "l", "colloquial": "c"}.get(reg, ""), sense,
                 ",".join(f"{k}={v}" for k, v in feats.items())]
            while f[-1] == "":
                f.pop()
            cells.append("|".join(f))
        lines.append((word.encode() + b"\t", "\t".join(cells).encode()))
    lines.sort()
    tmp = path.with_suffix(".new")
    tmp.write_bytes(b"".join(k + v + b"\n" for k, v in lines))
    tmp.replace(path)
    return len(lines), sum(map(len, table.values())), path.stat().st_size
