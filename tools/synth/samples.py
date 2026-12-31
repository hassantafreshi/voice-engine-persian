"""Render the sample sentences with every voice, for listening: python tools/synth/samples.py out/ [voice ...]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from pve.engine import Engine

SAMPLES = [
    ("01_homographs", "علی سوار کشتی شد و برای تماشای کشتی به ورزشگاه رفت.", {}),
    ("02_ezafe_chain", "کتاب قدیمی پدربزرگ دوست من روی میز بزرگ اتاق پذیرایی است.", {}),
    ("03_yes_no_question", "آیا امشب به خانه‌ی ما می‌آیید؟", {}),
    ("04_wh_question", "چرا دیروز به جلسه نیامدی؟", {}),
    ("05_numbers_date", "جلسه روز ۱۵ مهر ۱۴۰۴ ساعت ۱۰:۳۰ با حضور ۲۵ نفر برگزار می‌شود.", {}),
    ("06_news", "دولت امروز اعلام کرد که قیمت بنزین تا پایان سال تغییر نخواهد کرد.", {"style": "news"}),
    ("07_calm", "چشم‌هایت را ببند، آرام نفس بکش و به صدای باران گوش بده.", {"style": "calm"}),
    ("08_cheerful", "چه خبر خوبی! بالاخره موفق شدی، تبریک می‌گویم!", {"style": "cheerful"}),
    ("09_sad", "دیگر هیچ‌کس در آن خانه‌ی قدیمی زندگی نمی‌کند.", {"style": "sad"}),
    ("10_emphasis", "من این کتاب را خریدم، نه آن یکی را.", {"emphasis": ["این"]}),
    ("11_long", "وقتی به ایستگاه رسیدیم، قطار تازه حرکت کرده بود و ما مجبور شدیم دو ساعت دیگر در سرمای زمستان منتظر بمانیم، اما هیچ‌کدام از ما ناراحت نبود.", {}),
    ("12_formal", "خواهشمند است مدارک خود را تا پایان هفته به دبیرخانه تحویل دهید.", {"style": "formal"}),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, help="directory; every voice gets one of its own inside")
    ap.add_argument("voice", nargs="*", default=["mana", "parisa", "reza_ibrahim"])
    a = ap.parse_args()
    out, names = a.out, a.voice
    engine = Engine.load(voice=names[0])
    for v in names:
        (out / v).mkdir(parents=True, exist_ok=True)
        for name, text, more in SAMPLES:
            s = engine.say(text, voice=v, **more)
            s.save(out / v / f"{name}.wav")
            print(f"{v}/{name}  {s.seconds:.1f} s  {engine.phonemes(text)}" if v == names[0] else f"{v}/{name}  {s.seconds:.1f} s")


if __name__ == "__main__":
    main()
