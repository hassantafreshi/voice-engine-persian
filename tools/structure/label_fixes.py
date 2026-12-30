"""Systematic label faults of HomoRich (train and dev rows only), found by judging 150 dev errors by hand.

  python tools/structure/label_fixes.py OUT.jsonl

1 causative and other verbs in «-اند»: the label is the present («-Anad») also where the form is a plain past («-And»).
  A bare form (no «می», no «ب/ن» prefix) is past; a «می» form is decided by time words in the sentence, else dropped.
2 «کره»: foal (korre) before an animal, globe (kore) before a planet or country, where the label says the other.
3 «لیلی» labelled as the game (lili) where it is a person's name (no «بازی» in the sentence).
Each line: split, src, text, word (index in the row's words), spelling, old, new (null = drop the row for this word), rule.
"""
from __future__ import annotations
import json, sys, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/eval")]
import sets as T
PAST = set("دیروز دیشب پارسال قبلا قبلاً پریروز بود بودند بودم بودیم داشت داشتند کرد کردند شد شدند گفت رفت آمد".split())
PRES = set("امروز الان اکنون همیشه معمولا معمولاً است هست هستند دارد دارند می‌کند می‌کنند می‌شود می‌شوند می‌تواند هر".split())
ANIMAL = set("خر اسب الاغ اسبی خری شتر".split()); GLOBE = set("زمین مریخ ماه جنوبی شمالی خاکی جغرافیایی".split())
ZW = "\u200c"; out = []; stat = collections.Counter()
for split in ("train", "dev"):
    for r in T.homorich_rows(split):
        if not r["al"]: continue
        t, pw = r["t"], r["pw"]; ts = set(t)
        for i, (w, p) in enumerate(zip(t, pw)):
            new = "same"; rule = ""
            if w.endswith("اند") and len(w) >= 5 and (p.endswith("Anad") or p.endswith("And")) and "توان" not in w and not w.endswith("داند") and not p.endswith("Andand"):
                mi = w.startswith("می") or w.startswith("نمی") or (i and t[i - 1] in ("می", "نمی")) or p.startswith("mi") or p.startswith("nemi")
                pre = (w[0] in "بن") and p[:1] in "bn" and p[:2] in ("be", "bo", "na", "ne", "bi", "ni")
                past = bool(ts & PAST - {w}); pres = bool(ts & PRES)
                if "همی" in ts: pass                       # classical verse: the bare form is a present there
                elif not mi and not pre:
                    if p.endswith("Anad"): new, rule = p[:-2] + "d", "bare form in -And is a past"
                elif mi:
                    if p.endswith("Anad") and past and not pres: new, rule = p[:-2] + "d", "mi- form, past time words"
                    elif p.endswith("And") and pres and not past: new, rule = p[:-1] + "ad", "mi- form, present time words"
                    elif not (p.endswith("Anad") and pres and not past) and not (p.endswith("And") and past and not pres): new, rule = None, "mi- form, tense not decidable from the sentence"
            elif w == "کره" and i + 1 < len(t):
                if t[i + 1] in ANIMAL and p.startswith("kore"): new, rule = "korre" + p[4:], "foal before an animal"
                elif t[i + 1] in GLOBE and p.startswith("korre"): new, rule = "kore" + p[5:], "globe before a planet or country"
            elif w.replace(ZW, "") == "لیلی" and p.startswith("lili") and not any("بازی" in x for x in t): new, rule = "leyli" + p[4:], "a person's name, not the game"
            if new != "same":
                out.append(dict(split=split, src=r["src"], text=r["g"], word=i, spelling=w, old=p, new=new, rule=rule)); stat[(split, rule)] += 1
with open(sys.argv[1], "w", encoding="utf-8") as f:
    for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
print(len(out), "rows"); [print("  ", k, v) for k, v in sorted(stat.items())]
