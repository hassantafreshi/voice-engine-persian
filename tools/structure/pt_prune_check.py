"""How far does the pruned encoder move the vectors of Persian words when a sentence holds pieces it left out?

  python tools/structure/pt_prune_check.py --full ENC_DIR --small PRUNED_DIR [--text FILE] [--raw]

The sentences go through the engine's front end, so the encoder gets what it gets in the product: Latin words as
"aaa", digits as "000", signs as "*", Arabic letters and diacritics normalised. --raw skips that and gives it the
written tokens, the worst case for a caller that uses the encoder alone. For each test sentence (Latin words, digits, emoji, Arabic letters, diacritics, half-spaces, rare names inside
Persian text; with --text also the lines of FILE) the cosine between the two encoders is reported for the words
whose pieces were all kept, and for the sentence vector. Words that lost a piece are counted apart.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
CASES = [
    "امروز با Google Chrome و نسخهٔ جدید Python کار کردم و خیلی راضی بودم",
    "قیمت این گوشی ۱۲٬۵۰۰٬۰۰۰ تومان و 256GB حافظه دارد",
    "دیشب فیلم خوبی دیدیم 😀🎬 و بعد به خانه برگشتیم",
    "كتاب علي را به يك دوست قديمي دادم",
    "مَرد مِهرَبان کِتابِ خوبی را به مُعَلِّم داد",
    "می‌خواستم کتاب‌هایشان را به کتاب‌خانه‌ی دانش‌گاه ببرم",
    "آقای خاچاطوریان و خانم ژیلبرتو زوبیزارتا در کنفرانس اووئا سخنرانی کردند",
    "ایمیلم ali.reza_1987@example.com است و سایت https://example.org/fa را ببینید",
    "او گفت: «Das ist gut» و بعد به فارسی ادامه داد که همه چیز خوب است",
    "دمای هوا −۵°C بود و ۳۰٪ احتمال بارش برف وجود داشت",
    "日本語 را در دانشگاه خواند و بعد به توکیو رفت",
    "شرکت‌های OpenAI، Microsoft و Яндекс در این حوزه فعال‌اند",
    "ڕێگا و ژیان دو واژهٔ کوردی‌اند که در این شعر آمده‌اند",
    "ہمارا گھر نام یک فیلم پاکستانی است که دیشب پخش شد",
    "ٱلسَّلَامُ عَلَیْکُم گفت و وارد مسجد شد",
    "شماره حساب IR820540102680020817909002 را برای او فرستادم",
    "کد تخفیف ABX-٤٥٦ تا ۱۴۰۳/۱۲/۲۹ ساعت ۱۰:۳۰ اعتبار دارد",
]


def main():
    from pve.structure import features as F
    from pve.structure.encoder import UNK, Encoder
    from pve.text import parse

    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True)
    ap.add_argument("--small", required=True)
    ap.add_argument("--text", default="")
    ap.add_argument("--raw", action="store_true")
    a = ap.parse_args()
    full, small = Encoder(a.full), Encoder(a.small)
    cases = [(s, True) for s in CASES]
    if a.text:
        cases += [(s, False) for s in Path(a.text).read_text("utf-8").split("\n") if s.strip()]
    cos = lambda x, y: float((x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))
    worst = {True: (1.0, "", ""), False: (1.0, "", "")}
    kept, lost, sents, touched = [], 0, [], 0
    if a.raw:
        streams = [(text, crafted, [t for t, isw in F.tokenize(F.clean(text)) if isw or t.strip()]) for text, crafted in cases]
    else:
        streams = [(text, crafted, F.stream(x)) for text, crafted in cases for x in parse(text).sentences]
    for text, crafted, tokens in streams:
        if not tokens:
            continue
        wf, sf = full.states(tokens)
        ws, ss = small.states(tokens)
        cut = [UNK in small.pieces(t) and UNK not in full.pieces(t) for t in tokens]
        touched += any(cut)
        sents.append(cos(sf, ss))
        for t, c, x, y in zip(tokens, cut, wf, ws):
            if c:
                lost += 1
                continue
            v = cos(x, y)
            kept.append(v)
            if v < worst[crafted][0]:
                worst[crafted] = (v, t, text)
        if crafted:
            print(f"{min((cos(x, y) for c, x, y in zip(cut, wf, ws) if not c), default=1.0):.3f} worst kept word, sentence vector {sents[-1]:.3f}, words with a lost piece {[t for t, c in zip(tokens, cut) if c]} of {len(tokens)}: {text}")
    kept = np.array(kept)
    print(f"sentences {len(sents)}, with a lost piece {touched}; words with all pieces kept {len(kept)}: cosine mean {kept.mean():.4f}, 1st percentile {np.percentile(kept, 1):.3f}, "
          f"minimum {kept.min():.3f}; words with a lost piece {lost}; sentence vectors: mean {np.mean(sents):.4f}, minimum {min(sents):.3f}")
    for crafted, (v, t, text) in worst.items():
        if t:
            print("worst case,", "test sentences:" if crafted else "text file:", f"{v:.3f} for «{t}» in: {text}")


if __name__ == "__main__":
    main()
