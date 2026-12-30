"""Does a voice say what it is told? Measurements through the product's own code path.

    python tools/synth/measure.py obey  --voice mana --n 60         forced contrasts: one short vowel exchanged
    python tools/synth/measure.py ezafe --voice mana                an ezafe said that was not asked for, and the cures
    python tools/synth/measure.py window --voice mana               phone errors over speed, pitch, range
    python tools/synth/measure.py stress --voice mana               is the prefix of a verb heard as stressed? true label against last-vowel label
    python tools/synth/measure.py latency --voice mana              time to the first sound and to the last, through the Engine
"""
from __future__ import annotations

import argparse
import os
import time
from dataclasses import replace

import numpy as np
from common import (
    FRAMES,
    HELD_OUT,
    NEUTRAL,
    WRITTEN,
    homographs,
    judge,
    listeners,
    phrase,
    sample,
    voice,
    written,
)

from pve.codegen.phones_piper import Form
from pve.codegen.phones_speech import read_notation
from pve.codegen.phones_tiny import Variant
from pve.phonemes import ezafe_form
from pve.synth.base import Phrase
from pve.synth.check import Checked, Doubt
from pve.synth.listen import CONFIDENT, errors, fold
from pve.synth.style import Prosody


def obey(a) -> None:
    """With --accurate the first recogniser drives the self-check and the others judge, so that no judge checks itself."""
    b, ears = voice(a.voice), listeners()
    items = sample(homographs(), a.n, a.seed)
    tries = []
    if a.accurate:
        if len(ears) < 2:
            raise SystemExit("--accurate needs two recognisers in PVE_VERIFIER")
        checker, ears = ears[0], ears[1:]
    compiler = None
    if b.kind == "pokka":
        from pve.compiler import Compiler
        compiler = Compiler.load()
    n = good = sure = heard = 0
    bad = []
    for x in items:
        for f in WRITTEN if compiler else HELD_OUT if a.held_out else FRAMES:
            made = written(compiler, f, x) if compiler else phrase(f, x.word)
            if made is None:
                continue
            ph, at = made
            n += 1
            speak = Checked(b, checker, find=lambda _, at=at, x=x: [Doubt(at, x.rivals)]) if a.accurate else b
            m = judge(ears, speak.render(ph, NEUTRAL), ph, at, [x.word.phones, *x.rivals])
            if a.accurate:
                tries.append(speak.last.verdict.tries)
            good += m > 0
            sure += abs(m) >= CONFIDENT
            heard += m >= CONFIDENT
            if m <= 0:
                bad.append(f"{x.word.phones}({m:.1f})")
    print(f"{a.voice}{', checked' if a.accurate else ''}: {good}/{n} = {100 * good / n:.1f} % said as asked; of the {sure} confident judgements {100 * heard / max(sure, 1):.1f} %"
          + (f"; {np.mean(tries):.2f} renderings on average" if tries else "") + f"; wrong: {' '.join(bad)}", flush=True)


# A noun and an adjective or noun after it. Without ezafe the sentence says "this book is good", with it "this good book is".
SITES = """ket'Ab x'ub|xAn'e boz'org|h'ava? s'ard|dAstAn kut'Ah|S'ahr Sol'uq|goft'ogu tulAn'i|qaz'A xoSmaz'e|dar'axt bol'and|kelAs'e d'ars|rang'e s'abz|livAn-e ?'Ab|mASin jad'id|otAq tAr'ik|dast'e r'Ast
film jAl'eb|mard'om mehrab'An|xiyAb'An xal'vat|kAr s'axt|r'uz ?AftAb'i|sed'A ?ArAm|lebAs s'efid|gol zib'A|mAdar mehrab'An|madres'e nazd'ik|bAzAr Sol'uq|javAb dor'ost|dars ?AsAn|pul kam|bAq sarsabz|dust qadim'i"""


def _sites() -> list[tuple[str, str]]:
    pairs = [p.replace("-e", "").replace("'", "").replace("kelAse", "kelAs").replace("range", "rang").replace("daste", "dast").replace("hava?", "havA").split() for p in SITES.replace("\n", "|").split("|")]
    return [(x, y) for x, y in pairs if x[-1] != "e"]           # after -e an ezafe cannot be heard


def _with(ph: Phrase, i: int, **k) -> Phrase:
    ws = list(ph.words)
    ws[i] = replace(ws[i], **k)
    return replace(ph, words=tuple(ws))


def ezafe(a) -> None:
    b, ears = voice(a.voice), listeners()
    form = None
    if a.seam or a.hold != 1.0 or a.stress == 0:
        form = Form(bare=a.stress == 0, seam=a.seam, hold=a.hold) if b.kind == "piper" else Variant(() if a.stress == 0 else None, (), a.seam, a.hold)
    frames = {"predicate": "?in {} {} ?ast .", "with a verb": "man {} {} didam ."}
    for name, f in frames.items():
        for asked in (False, True):
            said, llr = 0, []
            sites = _sites()
            for x, y in sites:
                ph = Phrase(read_notation(f.format(x + ("-" + ezafe_form(x) if asked else ""), y))[0].words)
                raw = b.render(ph, NEUTRAL, {1: form} if form else {})
                words = [w.said for w in ph.words]
                m = float(np.mean([e.ezafe(e.hear(raw.audio, raw.rate), words, 1, x) for e in ears]))
                llr.append(m)
                said += m > 0
            sure = [m for m in llr if abs(m) >= CONFIDENT]
            print(f"{a.voice}, {name}, ezafe {'asked for' if asked else 'NOT asked for'}: heard in {said}/{len(sites)} = {100 * said / len(sites):.0f} %"
                  f" (confident: {sum(m > 0 for m in sure)}/{len(sure)}), median log-odds {np.median(llr):+.1f}", flush=True)


SENTENCES = """?'emruz havA-ye tehr'An ?AftAb'i ?'ast .
ket'Ab-e x'ub-e barAd'ar-e boz'org-e m'an ru-ye m'iz ?ast .
ZAl'e CA'y va gow'je xar'id va qAz-e qerm'ez rA p'oxt .
dAneSmand'An dar pAy'An-e jadv'al-e tAze?'i rA mo?arref'i k'ardand .
lotf'an d'ar rA beband'id va panjar'e rA bA'z kon'id .
qeym'at-e ?'in mahs'ul s'e mily'un tum'An ?ast .
diS'ab m'ard-e p'ir ?az k'uh ?oft'Ad .
madres'e-ye dust'An-e m'A dar xiyAbAn-e jomhur'i ?ast .""".replace("CA'y", "C'Ay").replace("bA'z", "b'Az").replace("gow'je", "gowj'e")


def errors_of(b, ears, p: Prosody) -> float:
    e = n = 0
    for line in read_notation(SENTENCES):
        ph = Phrase(line.words)
        raw = b.render(ph, p)
        want = fold("".join(fold(w.said) for w in ph.words))
        for ear in ears:
            e += errors(want.replace("?", ""), ear.decode(ear.hear(raw.audio, raw.rate)).replace("?", ""))
            n += len(want.replace("?", ""))
    return 100 * e / n


def window(a) -> None:
    b, ears = voice(a.voice), listeners()
    tests = [("speed", (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4)), ("pitch", (-5, -4, -2, 0, 2, 3, 4)), ("range", (0.3, 0.4, 1.0, 1.6, 2.0))]
    for name, values in tests:
        print(f"{a.voice} {name}: " + "  ".join(f"{v}: {errors_of(b, ears, replace(NEUTRAL, **{name: v})):.1f}" for v in values) + "   phone errors in %", flush=True)


VERBS = "?'u h'ar r'uz be madres'e {} .|m'an ?in kAr rA {} ."
FORMS = "m'iravad n'emiravad b'eravad n'araft m'ixAnad n'emixAnad b'exAnad m'inevisad m'iguyad n'emiguyad"


def stress(a) -> None:
    """Pitch of the first half of a prefixed verb above its second half, with the stress label on the prefix (its true
    place) and on the last vowel (as both voices were trained)."""
    from pve.codegen.phones_speech import last_vowel
    from pve.synth.clone import pitch
    b = voice(a.voice)
    for name, true in (("true place", True), ("last vowel", False)):
        rows = []
        for f in VERBS.split("|"):
            for v in FORMS.split():
                ph = Phrase(read_notation(f.format(v))[0].words)
                at = next(i for i, w in enumerate(ph.words) if w.phones == v.replace("'", ""))
                w = ph.words[at]
                place = w.stress if true else last_vowel(w.phones)
                raw = b.render(ph, NEUTRAL, {at: Form(place) if b.kind == "piper" else Variant(((place, 1),))})
                x, y = (int(t * raw.rate) for t in raw.spans[at])
                half = (y - x) // 2
                first, last = (pitch(np.tile(p, 3), raw.rate) for p in (raw.audio[x : x + half], raw.audio[x + half : y]))
                if first and last:
                    rows.append(12 * np.log2(first / last))
        print(f"{a.voice}, label on the {name}: first half {np.median(rows):+.1f} semitones above the second (n={len(rows)})", flush=True)


CLAUSE = "علی سوار کشتی شد."
TWELVE = "فردا صبح زود با دوستان قدیمی‌ام به کوه‌های شمال تهران می‌رویم."
LONG = """خانهٔ پدربزرگ در انتهای کوچه‌ای باریک بود و حیاط بزرگی داشت که پر از درخت انار و انجیر بود. هر سال تابستان، وقتی مدرسه‌ها تعطیل می‌شد، همهٔ نوه‌ها آنجا جمع می‌شدند و تا شب بازی می‌کردند. \
مادربزرگ عصرها فرش قرمزی را کنار حوض پهن می‌کرد، چای تازه دم می‌کرد و برای ما قصه می‌گفت. قصه‌های او دربارهٔ شاهزاده‌ها و دیوها نبود؛ از مردم همان شهر می‌گفت، از زلزله، از سال‌های قحطی و از عروسی‌هایی که هفت شب طول می‌کشید.
سال‌ها بعد که برگشتم، کوچه را پهن کرده بودند و جای خانه یک ساختمان پنج‌طبقه ساخته بودند. از درخت‌ها فقط یکی مانده بود، همان انار کنار دیوار. نگهبان ساختمان گفت که هر پاییز میوه می‌دهد و همسایه‌ها آن را بین خود تقسیم می‌کنند. \
یک انار از او گرفتم، در جیبم گذاشتم و تا ایستگاه قطار پیاده رفتم. در راه به این فکر می‌کردم که شاید خاطره‌ها هم مثل همان درخت باشند: کسی آن‌ها را نمی‌کارد، کسی مراقبشان نیست، اما هر سال دوباره بار می‌دهند و سهم هر کس را جدا نگه می‌دارند.""".replace("\\\n", "")


def latency(a) -> None:
    """Every text is new to the cache. First: until the first chunk is in the caller's hands."""
    from pve.engine import Engine
    e = Engine.load(voice=a.voice, accurate=a.accurate)
    e.say("سلام")
    for name, text in (("clause", CLAUSE), ("12 words", TWELVE), (f"{len(LONG)} characters", LONG)):
        first, total, cpu, seconds = [], [], [], 0.0
        for _ in range(a.repeat):
            e.cache.clear()
            c, t = time.process_time(), time.perf_counter()
            stream = e.stream(text)
            chunks = [next(stream)]
            first.append(time.perf_counter() - t)
            chunks += stream
            total.append(time.perf_counter() - t)
            cpu.append(time.process_time() - c)
            seconds = sum(len(x.audio) for x in chunks) / 24000
        q = lambda v: f"{1000 * np.median(v):.0f}/{1000 * np.quantile(v, 0.95):.0f}"
        print(f"{a.voice}, {name}: first sound {q(first)} ms, all {q(total)} ms, cpu {1000 * np.median(cpu):.0f} ms, {seconds:.1f} s of sound in {len(chunks)} chunks"
              f"   (p50/p95 of {a.repeat}, {os.environ.get('PVE_THREADS', '2')} threads, load {os.getloadavg()[0]:.1f})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("obey", "ezafe", "window", "stress", "latency"))
    ap.add_argument("--voice", default="mana")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--held-out", action="store_true")
    ap.add_argument("--seam", default="", help='ezafe: "," puts a silent comma after the word')
    ap.add_argument("--hold", type=float, default=1.0, help="ezafe: length factor of the last consonant")
    ap.add_argument("--stress", type=int, default=-9, help="ezafe: 0 = no stress label")
    ap.add_argument("--repeat", type=int, default=20, help="latency")
    ap.add_argument("--accurate", action="store_true", help="obey, latency: with the self-check")
    a = ap.parse_args()
    t = time.time()
    {"obey": obey, "ezafe": ezafe, "window": window, "stress": stress, "latency": latency}[a.what](a)
    print(f"({time.time() - t:.0f} s, load {os.getloadavg()[0]:.1f})")
