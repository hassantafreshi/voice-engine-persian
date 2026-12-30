"""Rates with honest intervals, seen through an instrument that errs.

A comparison looks at N places. At some the instrument is sure (`decided`), at a part of those it says "different"
(`wrong`). It also says so of a share `fa` of the places that are in truth alike, and only of a share `tp` of those
that do differ; both are measured on words whose truth is known (`Error`). The true share is then
(wrong/decided - fa) / (tp - fa), taken for all N. The interval comes from resampling whole recordings, because the
words of one speaker are not independent, together with the uncertainty of fa and tp themselves.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterable
from dataclasses import dataclass

import numpy as np

DRAWS = 2000


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, float(c - h)), min(1.0, float(c + h))


@dataclass(slots=True)
class Error:
    """The instrument on places of one kind: alarms among those alike, alarms among those different."""
    alike: tuple[int, int] = (0, 0)         # (alarms, places)
    different: tuple[int, int] = (0, 0)

    @property
    def fa(self) -> float:
        return self.alike[0] / self.alike[1] if self.alike[1] else 0.0

    @property
    def tp(self) -> float:
        return self.different[0] / self.different[1] if self.different[1] else 1.0

    def draw(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
        beta = lambda k, m: rng.beta(k + 0.5, m - k + 0.5, n) if m else np.full(n, np.nan)          # noqa: E731
        fa, tp = beta(*self.alike), beta(*self.different)
        return np.nan_to_num(fa, nan=0.0), np.nan_to_num(tp, nan=1.0)

    def json(self) -> dict:
        lo, hi = wilson(*self.alike)
        lo2, hi2 = wilson(*self.different)
        return {"alike": self.alike[1], "false alarm": round(self.fa, 4), "false alarm interval": [round(lo, 4), round(hi, 4)],
                "different": self.different[1], "found": round(self.tp, 4), "found interval": [round(lo2, 4), round(hi2, 4)]}


@dataclass(frozen=True, slots=True)
class Place:
    segment: int
    kind: str                               # which Error applies
    decided: bool
    wrong: bool


class Table:
    def __init__(self, errors: dict[str, Error], segments: int, seed: int = 7):
        self.errors, self.n = errors, max(segments, 1)
        rng = np.random.default_rng(seed)
        self.weights = rng.multinomial(self.n, np.full(self.n, 1 / self.n), DRAWS).astype(float)      # [draw, segment]
        self.draws = {k: e.draw(rng, DRAWS) for k, e in errors.items()}

    def cell(self, places: Iterable[Place], base: Iterable[Place] | None = None) -> dict:
        """`base`: the places the rate is per, when they are more than those looked at."""
        kinds: dict[str, np.ndarray] = defaultdict(lambda: np.zeros((3, self.n)))
        for p in places:
            m = kinds[p.kind]
            m[0, p.segment] += 1
            m[1, p.segment] += p.decided
            m[2, p.segment] += p.decided and p.wrong
        if not kinds:
            return {"n": 0}
        if base is None:
            size = sum(m[0] for m in kinds.values())
        else:
            size = np.zeros(self.n)
            for p in base:
                size[p.segment] += 1
        total = {k: m.sum(1) for k, m in kinds.items()}
        n, decided, wrong = (int(sum(t[i] for t in total.values())) for i in range(3))
        point = sum(self._true(t[0], t[1], t[2], self.errors[k].fa, self.errors[k].tp) for k, t in total.items())
        spread = np.zeros(DRAWS)
        for k, m in kinds.items():
            a, b, c = (self.weights @ m[i] for i in range(3))
            spread += self._true(a, b, c, *self.draws[k])
        spread /= np.maximum(self.weights @ size, 1)
        lo, hi = np.percentile(np.clip(spread, 0, 1), [2.5, 97.5])
        rlo, rhi = wilson(wrong, decided)
        whole = float(size.sum())
        return {"n": int(whole), "looked at": n, "decided": decided, "different": wrong, "raw": round(wrong / max(decided, 1), 4), "raw interval": [round(rlo, 4), round(rhi, 4)],
                "true": round(float(np.clip(point / max(whole, 1), 0, 1)), 4), "true interval": [round(float(lo), 4), round(float(hi), 4)]}

    @staticmethod
    def _true(n, decided, wrong, fa, tp):
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(decided > 0, wrong / np.maximum(decided, 1e-9), fa)
            return n * np.minimum((share - fa) / np.maximum(tp - fa, 0.05), 1.0)


def group(items: Iterable[tuple[Hashable, Place]]) -> dict[Hashable, list[Place]]:
    out: dict[Hashable, list[Place]] = defaultdict(list)
    for k, p in items:
        out[k].append(p)
    return out
