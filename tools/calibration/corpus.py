"""The subtitled recordings, and the lock on their test half.

`dev(manifest)` gives the development segments. The test segments can be had only through `Exam`, which only
final.py opens; it leaves a seal behind and refuses to open a second time, and it lets numbers out, no text.
"""
from __future__ import annotations

import json
import re
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


MEASURE_ONLY = ("persian-colloquial-spontaneous-test",      # its card: a test set, do not train on it
                "persian-radio")                            # the broadcaster's rights are not verified
LICENCES = {"youtube": "CC-BY-4.0 (card of the collection; the licence of the single video is not checked)"}


@dataclass(frozen=True, slots=True)
class Segment:
    id: str
    text: str
    audio: str                # 16 kHz mono
    register: str             # "formal" | "colloquial"
    source: str
    speaker: str
    duration: float
    cer: float                # recogniser against subtitle, from the collection
    split: str
    licence: str = ""

    @property
    def may_teach(self) -> bool:
        """May labels be made from it? Not from a set that is published as a test set, nor from unverified broadcasts."""
        return not any(x in self.source for x in MEASURE_ONLY)

    @property
    def style(self) -> str:
        """Who speaks how: "formal" read or broadcast, "colloquial read", "colloquial spontaneous"."""
        if self.register == "formal":
            return "formal"
        return "colloquial read" if "read-speech" in self.source else "colloquial spontaneous"


def _rows(manifest: Path, split: str) -> list[Segment]:
    out = []
    for line in manifest.read_text("utf-8").splitlines():
        r = json.loads(line)
        if r["split"] == split:
            out.append(Segment(r["id"], r["text"], r["audio"], r["register"], r["source"], r["speaker_group"], r["duration"], r["cer"], split, LICENCES.get(r["source"]) or r["licence"]))
    return out


def dev(manifest: Path) -> list[Segment]:
    return _rows(manifest, "dev")


def _grams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    ws = re.findall(r"[^\W_]+", text.replace("\u200c", " "))
    return {tuple(ws[i : i + n]) for i in range(max(len(ws) - n + 1, 1))}


class Exam:
    """The one permitted look at the test half. Leaves out what is not new: a speaker of the development half, and any
    text that shares five words in a row with a sentence that was read during development."""

    OWNER = "final.py"

    def __init__(self, manifest: Path, seal: Path, read: Iterable[str] = ()):
        caller = Path(sys._getframe(1).f_code.co_filename).name
        if caller != self.OWNER:
            raise PermissionError(f"the test split is opened by {self.OWNER} only, not by {caller}")
        if seal.exists() and "published" in json.loads(seal.read_text("utf-8")):
            raise PermissionError(f"the test split was used once already: {seal.read_text('utf-8').strip()}")
        known = dev(manifest)
        speakers, seen = {s.speaker for s in known}, set().union(*(_grams(t) for t in (*read, *(s.text for s in known))))
        every = _rows(manifest, "test")
        new = [s for s in every if s.speaker not in speakers]
        self.segments = [s for s in new if not _grams(s.text) & seen]
        self.left_out = {"known speaker": len(every) - len(new), "text seen before": len(new) - len(self.segments)}
        self.seal = seal
        seal.write_text(json.dumps({"opened": _now(), "segments": len(self.segments)}), "utf-8")

    def publish(self, report: dict, path: Path, labels: frozenset[str]) -> None:
        """Write the report if every string in it is a known label: no sentence and no word of the test leaves.
        After this the test cannot be opened again."""
        def check(x) -> None:
            if isinstance(x, dict):
                for k, v in x.items():
                    check(k)
                    check(v)
            elif isinstance(x, (list, tuple)):
                for v in x:
                    check(v)
            elif isinstance(x, str) and x not in labels:
                raise ValueError("the test report may hold numbers and known labels only")
        check(report)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
        self.seal.write_text(json.dumps(json.loads(self.seal.read_text("utf-8")) | {"published": _now()}), "utf-8")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
