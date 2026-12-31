"""Own sentences with every ezafe marked -> tokens and labels for the ezafe tagger (pt_tagger.py, ezafe_fit.py).

  python tools/structure/prep_ezafe.py [--marked DIR] [--out FILE.json]

DIR holds final*.tsv: id, class, sentence, with "+" after every word that carries an ezafe. The result is a list of
{id, cls, text, part, sents: [{tok, y, words}]}; y is 1, 0 or -1 (not a word, an inner word of a spoken number, or a place
where both are standard). A fifth of the sentences is "dev" (held out for the report), a tenth "tune" (the weights of the
combiner), the rest "train"; near copies (half of the words shared) go to the same part, and a sentence keeps its part when
others are added.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/passes")]

COMPOUNDS = """اتاق خواب|اتاق عمل|کیف پول|کیف دستی|قاب عکس|دستمال کاغذی|دستمال توالت|عینک آفتابی|عینک دودی|ماشین لباسشویی|ماشین ظرفشویی
|ماشین لباس‌شویی|ماشین ظرف‌شویی|کارت ملی|کارت پستال|کارت بانکی|آزمایش خون|فشار خون|قند خون|گروه خون|آخر هفته|صندلی عقب|صندلی جلو|سطل آشغال
|سطل زباله|کیسه زباله|کیسه خواب|همسایه بالایی|همسایه پایینی|همسایه کناری|طبقه بالا|طبقه پایین|آش رشته|گل گاوزبان|صبح زود|شماره تلفن|شماره موبایل
|تخم مرغ|سیب زمینی|بادام زمینی|رئیس جمهور|رییس جمهور|امام رضا|امام حسین|امام علی|آب لیمو|آب میوه|آب انار|آب پرتقال|آب هویج|آب نمک|پدر بزرگ
|مادر بزرگ|گوشی موبایل|تلفن همراه|خمیر دندان|پیچ گوشتی|چراغ قوه|پله برقی|جارو برقی|کمربند ایمنی|تخته سیاه|کوله پشتی|گوجه فرنگی|توت فرنگی
|نخود فرنگی|لباس خواب|تخت خواب|رخت خواب|نان سنگک|نون سنگک|نان بربری|نون بربری|نان لواش|نون لواش|نان خامه‌ای|کتاب درسی|مداد رنگی
|میز ناهارخوری|سالن انتظار|فلش مموری|جعبه ابزار"""
WRITERS = """ابوالفضل بیهقی|ابوالقاسم انجوی|احمد شاملو|امین فقیری|بزرگ علوی|بیژن نجدی|جلال آل‌احمد|رسول پرویزی|سهراب سپهری|سیاوش کسرایی
|سیمین دانشور|صادق هدایت|عباس یمینی‌شریف|عبدالحسین زرین‌کوب|علی‌اکبر دهخدا|علی‌محمد افغانی|غلامحسین ساعدی|فروغ فرخزاد
|محمود دولت‌آبادی|منوچهر آتشی|نادر ابراهیمی|هوشنگ مرادی‌کرمانی|پروین اعتصامی|عباس صفوی|محمود غزنوی|اسماعیل سامانی"""                          # first name and surname: heard with and without
ENDING = re.compile("\u200c?(مون|تون|شون|مان|تان|شان|هام|هایم|اش|ام|ات|مو|تو|شو|ها|م|ت|ش|و|ای|ی)$")
SECOND: dict[str, set[str]] = {}
for _pair in (COMPOUNDS + "|" + WRITERS).replace("\n", "").split("|"):
    _a, _b = _pair.split(" ")
    SECOND.setdefault(_a, set()).add(_b)


def optional(a: str, b: str) -> bool:
    """Is «a b» a fixed compound or a full name, said with and without ezafe?"""
    second = SECOND.get(a.replace("ۀ", "ه").removesuffix("\u200cی"), set())
    return b in second or ENDING.sub("", b) in second


def unmark(marked: str) -> tuple[str, set[int]]:
    """The plain text and the offsets at which a marked word ends."""
    text, ends = "", set()
    for ch in marked:
        if ch == "+":
            ends.add(len(text))
        else:
            text += ch
    return text, ends


def parts(rows: list[dict], old: dict[str, str]) -> None:
    """Give every row its part; `old`: the part of the sentences that have one."""
    parent = list(range(len(rows)))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    words = [set(re.findall(r"[\w\u200c]+", r["text"])) for r in rows]
    where: dict[str, list[int]] = {}
    for i, ws in enumerate(words):
        shared = Counter(j for w in ws for j in where.get(w, ()))
        for j, n in shared.items():
            if n >= 0.5 * len(ws | words[j]):
                parent[root(i)] = root(j)
        for w in ws:
            where.setdefault(w, []).append(i)
    key: dict[int, str] = {}
    first: dict[int, str] = {}
    for i, r in enumerate(rows):
        g = root(i)
        key[g] = min(key.get(g, "~"), hashlib.sha1(r["text"].encode()).hexdigest())
        if r["id"] in old:
            first[g] = old[r["id"]]
    for i, r in enumerate(rows):
        h = int(key[root(i)], 16)
        new = "dev" if h % 5 == 0 else "tune" if h // 5 % 8 == 0 else "train"
        r["part"] = old.get(r["id"]) or first.get(root(i), new)


def main():
    scratch = os.environ.get("PVE_SCRATCH", "")
    ap = argparse.ArgumentParser()
    ap.add_argument("--marked", default=scratch + "/data/own/ezafe")
    ap.add_argument("--out", default=scratch + "/work/structure/own_ezafe.json")
    a = ap.parse_args()
    from public import public_lexicon

    from pve.structure import features as F
    from pve.text import parse

    lex = public_lexicon()
    rows, lost = [], 0
    for path in sorted(Path(a.marked).glob("final*.tsv")):
        for line in path.read_text("utf-8").splitlines():
            name, cls, marked = line.split("\t")
            text, ends = unmark(marked)
            sents, seen = [], set()
            for s in lex.annotate(parse(text)).sentences:
                tok, w = F.stream(s), s.words
                y = [-1] * len(tok)
                for i, x in enumerate(w):
                    after = w[i + 1] if i + 1 < len(w) else None
                    if x.kind.value == "punct" or after and (after.start, after.end) == (x.start, x.end):
                        continue
                    hit = {e for e in ends if x.start < e <= x.end}
                    seen |= hit
                    y[i] = -1 if after and optional(x.text, after.text) else int(bool(hit))
                sents.append({"tok": tok, "y": y, "words": [x.text for x in w]})
            if seen != ends:
                lost += 1
                continue
            rows.append({"id": name, "cls": cls, "text": text, "sents": sents})
    old = {r["id"]: r["part"] for r in json.loads(Path(a.out).read_text("utf-8"))} if os.path.exists(a.out) else {}
    parts(rows, old)
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False), "utf-8")
    print(len(rows), "sentences,", lost, "with a mark that is not at the end of a word,", dict(Counter(r["part"] for r in rows)))


if __name__ == "__main__":
    main()
