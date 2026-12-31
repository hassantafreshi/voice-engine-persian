"""An answer key written from the text alone, before anybody has seen what the engine makes of it.

The sheet shows each sentence cut at the spaces, by this file and not by the engine, in random order and without
source or speaker. Beside every numbered piece the reader writes how it has to be said in standard Persian of Iran:

    # 12                      sentence 12 of the sheet
    3 ketAb +                 one right reading; + an ezafe follows, - none, ~ both are right
    4 mehrabAn/mehrabun -     several right readings
    5 ? -                     cannot be told from the text; left out and counted
    6 . -                     has no sound of its own: the ی of «خانه ی» (its ezafe stands with the word before)

`check` refuses a key with a missing piece. The key is compared with the engine piece by piece: where one of the two
joins or splits what the other does not, the pieces are put together until their borders meet.
"""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from candidates import _easy, class_of, heard, is_free, tokens
from collect import Row
from compare import CLASSES, EZAFE_YES, GROUPS, LINKS, STYLES, UNKNOWN, differs, ezafe_sure, heard_sound
from pve.ir import Ezafe
from pve.passes.view import loose

_LINE = re.compile(r"(\d+) (\?|\.|[?a-zA-Z]+(?:/[?a-zA-Z]+)*) ([-+~])")
_PHONES = re.compile(r"[aAeiouwpbtdkgq?fvszSZxhCjmnlry]+")
VERDICTS = ("the recording sides with the key", "the recording sides with the engine", "the recording does not decide")
DRAWS = 2000


@dataclass(frozen=True, slots=True)
class Entry:
    start: int
    end: int
    readings: tuple[str, ...] = ()          # () = cannot be told; ("",) = no sound of its own
    ezafe: str = "-"


def pieces(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in re.finditer(r"\S+", text) if re.search(r"[^\W_]", m[0])]


def sheet(texts: list[str]) -> str:
    return "\n".join(f"# {n}\n{t}\n" + "\n".join(f"{i} {t[a:b]}" for i, (a, b) in enumerate(pieces(t))) + "\n" for n, t in enumerate(" ".join(t.split("\n")) for t in texts))


def parse(typed: str, texts: list[str]) -> list[list[Entry]]:
    """The typed key, complete and well formed, or ValueError."""
    found: dict[int, dict[int, tuple[str, str]]] = defaultdict(dict)
    n = -1
    for line in filter(None, map(str.strip, typed.splitlines())):
        if line[0] == "#":
            n = int(line[1:])
            if n in found:
                raise ValueError(f"sentence {n} twice")
            found[n] = {}
            continue
        m = _LINE.fullmatch(line)
        if not m or m[2] not in ("?", ".") and not all(_PHONES.fullmatch(x) for x in m[2].split("/")):
            raise ValueError(f"sentence {n}: {line!r}")
        if int(m[1]) in found[n]:
            raise ValueError(f"sentence {n}: piece {m[1]} twice")
        found[n][int(m[1])] = m[2], m[3]
    if sorted(found) != list(range(len(texts))):
        raise ValueError(f"{len(found)} sentences for {len(texts)}")
    out = []
    for n, t in enumerate(texts):
        spans = pieces(t)
        if sorted(found[n]) != list(range(len(spans))):
            raise ValueError(f"sentence {n}: {len(found[n])} pieces for {len(spans)}")
        read = {"?": (), ".": ("",)}
        out.append([Entry(a, b, read.get(found[n][i][0], tuple(found[n][i][0].split("/"))), found[n][i][1]) for i, (a, b) in enumerate(spans)])
    return out


@dataclass(slots=True)
class Judged:
    """One word of the comparison: pieces of the key and words of the engine between common borders."""
    segment: int
    style: str
    cls: str
    known: bool
    sound: bool | None                      # right? None = the key cannot tell
    ezafe: bool | None                      # right? None = the key allows both
    asked_ezafe: bool
    sound_verdict: str = VERDICTS[2]        # for a difference: whom the recording supports
    ezafe_verdict: str = VERDICTS[2]


def judge(n: int, row: Row, key: list[Entry]) -> list[Judged]:
    hs = heard(row.utterance)
    out, i, k = [], 0, 0
    while i < len(hs) and k < len(key):
        mine, theirs = [i], [k]
        i, k = i + 1, k + 1
        while True:                                                                # until the borders meet
            a, b = hs[mine[-1]].token.word.end, key[theirs[-1]].end
            if k < len(key) and key[k].start < a:
                theirs.append(k)
                k += 1
            elif i < len(hs) and hs[i].token.word.start < b:
                mine.append(i)
                i += 1
            else:
                break
        out.append(_one(n, row, [(hs[x], row.words[x]) for x in mine], [key[x] for x in theirs]))
    return out


def _one(n: int, row: Row, words: list, key: list[Entry]) -> Judged:
    ws = [h.token.word for h, _ in words]
    asked = "".join(w.reading.phones + (w.ezafe.value if x + 1 < len(ws) else "") for x, w in enumerate(ws))
    right = [""]
    for x, e in enumerate(key):
        sounding = [y for y, f in enumerate(key) if f.readings != ("",)]
        inner = {"-": ("",), "+": ("e", "ye"), "~": ("", "e", "ye")}[e.ezafe] if sounding and x < sounding[-1] else ("",)
        right = [r + p + z for r in right for p in e.readings for z in inner]
    t = words[0][0].token if len(words) == 1 else None
    same = lambda a, b: _same(t, loose(a), loose(b))                                # noqa: E731
    marks = [e.ezafe for e in key if e.readings != ("",)]
    want = marks[-1] if marks else "~"
    has = ws[-1].ezafe != Ezafe.NONE
    j = Judged(n, row.segment.style, class_of(words[0][0]), all(w.known for _, w in words), any(same(asked, r) for r in right) if right else None,
               None if want == "~" else has == (want == "+"), has)
    said = words[-1][1]
    if j.sound is False and len(words) == 1 and row.fits and differs(said)[1]:
        h = heard_sound(said)
        j.sound_verdict = VERDICTS[0] if any(same(h, r) for r in right) else VERDICTS[1] if same(h, asked) else VERDICTS[2]
    if j.ezafe is False and row.fits and not (said.last or said.blind) and ezafe_sure(said):
        j.ezafe_verdict = VERDICTS[1] if (said.ezafe >= EZAFE_YES) == has else VERDICTS[0]
    return j


def _same(t, a: str, b: str) -> bool:
    return a == b or _easy(a, False) == _easy(b, False) or tokens(a) == tokens(b) or t is not None and is_free(t, a, b)


def table(judged: Iterable[Judged], segments: int) -> dict:
    """{style or "all": {class: {"n", "different", "raw", "raw interval"}}} and, for the differences, whom the
    recording supports. Intervals from resampling whole recordings."""
    js = list(judged)
    weights = np.random.default_rng(7).multinomial(segments, np.full(segments, 1 / segments), DRAWS).astype(float)

    def cell(items: list[tuple[int, bool]]) -> dict:
        m = np.zeros((2, segments))
        for s, wrong in items:
            m[0, s] += 1
            m[1, s] += wrong
        if not items:
            return {"n": 0}
        lo, hi = np.percentile((weights @ m[1]) / np.maximum(weights @ m[0], 1), [2.5, 97.5])
        return {"n": len(items), "different": int(m[1].sum()), "raw": round(float(m[1].sum() / m[0].sum()), 4), "raw interval": [round(float(lo), 4), round(float(hi), 4)]}

    out: dict = {}
    for style in ("all", *STYLES):
        own = [j for j in js if style in ("all", j.style)]
        if not own:
            continue
        sound, link = [j for j in own if j.sound is not None], [j for j in own if j.ezafe is not None]
        out[style] = {GROUPS[0]: cell([(j.segment, not j.sound) for j in sound]), GROUPS[1]: cell([(j.segment, not j.ezafe) for j in link]),
                      GROUPS[2]: cell([(j.segment, not j.sound or j.ezafe is False) for j in sound])}
        out[style] |= {c: cell([(j.segment, not j.sound) for j in sound if j.cls == c]) for c in CLASSES}
        out[style] |= {c: cell([(j.segment, not j.ezafe) for j in link if j.asked_ezafe == (c == LINKS[1])]) for c in LINKS}
        out[style][UNKNOWN] = cell([(j.segment, not j.sound) for j in sound if not j.known])
        for what, g in (("sound", GROUPS[0]), ("ezafe", GROUPS[1])):
            wrong = [getattr(j, what + "_verdict") for j in own if getattr(j, what) is False]
            out[style][g] |= {v: wrong.count(v) for v in VERDICTS}
        out[style]["cannot be told"] = {"n": sum(j.sound is None for j in own)}
    return out
