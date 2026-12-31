"""The subtitled recordings, and the lock on their test half.

`dev(manifest)` gives the development segments. The test segments can be had only through `Exam`, which only
final.py opens. It leaves a seal behind that names the engine and the tools as they were (`fingerprint`) and later the
answer key; with any of them changed it does not open again, and never after the report is written. The texts leave it
once, for the reader who writes the key; of the results it lets numbers out, no text.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def sources() -> dict[str, list[str] | dict[str, str]]:
    """What is known of the collections, by parts of their names. They are named in a file outside the repository, $PVE_SPEECH_SOURCES:
    {"measure only": [published as test sets, or rights not verified], "read aloud": [...], "licences": {name: licence}}"""
    path = os.environ.get("PVE_SPEECH_SOURCES")
    if not path:
        raise SystemExit("set PVE_SPEECH_SOURCES to the file that says which recordings may only be measured")
    d = json.loads(Path(path).read_text("utf-8"))
    return {k: d[k] for k in ("measure only", "read aloud", "licences")}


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
        return not any(x in self.source for x in sources()["measure only"])

    @property
    def style(self) -> str:
        """Who speaks how: "formal" read or broadcast, "colloquial read", "colloquial spontaneous"."""
        if self.register == "formal":
            return "formal"
        return "colloquial read" if any(x in self.source for x in sources()["read aloud"]) else "colloquial spontaneous"


def _rows(manifest: Path, split: str) -> list[Segment]:
    out = []
    for line in manifest.read_text("utf-8").splitlines():
        r = json.loads(line)
        if r["split"] == split:
            out.append(Segment(r["id"], r["text"], r["audio"], r["register"], r["source"], r["speaker_group"], r["duration"], r["cer"], split, sources()["licences"].get(r["source"]) or r["licence"]))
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

    def __init__(self, manifest: Path, seal: Path, read: Iterable[str] = (), engine: str = "", commit: str = ""):
        caller = Path(sys._getframe(1).f_code.co_filename).name
        if caller != self.OWNER:
            raise PermissionError(f"the test split is opened by {self.OWNER} only, not by {caller}")
        if seal.exists() and "published" in json.loads(seal.read_text("utf-8")):
            raise PermissionError(f"the test split was used once already: {seal.read_text('utf-8').strip()}")
        old = json.loads(seal.read_text("utf-8")) if seal.exists() else {}
        now = {"engine": engine, "manifest": hashlib.sha256(manifest.read_bytes()).hexdigest()}
        if old and {k: old.get(k) for k in now} != now:
            raise PermissionError("the engine, the tools or the list of recordings changed after the test texts were read")
        known = dev(manifest)
        speakers, seen = {s.speaker for s in known}, set().union(*(_grams(t) for t in (*read, *(s.text for s in known))))
        every = _rows(manifest, "test")
        new = [s for s in every if s.speaker not in speakers]
        self.segments = [s for s in new if not _grams(s.text) & seen]
        self.left_out = {"known speaker": len(every) - len(new), "text seen before": len(new) - len(self.segments)}
        self.seal = seal
        random.Random(1).shuffle(self.segments)
        if not old:
            self._note(opened=_now(), segments=len(self.segments), commit=commit, **now)

    def _note(self, **more) -> None:
        old = json.loads(self.seal.read_text("utf-8")) if self.seal.exists() else {}
        self.seal.write_text(json.dumps(old | more), "utf-8")

    def seal_key(self, key: bytes) -> None:
        if "key" in json.loads(self.seal.read_text("utf-8")):
            raise PermissionError("the key is sealed already")
        self._note(key=hashlib.sha256(key).hexdigest(), sealed=_now())

    def start(self, key: bytes) -> None:
        """Before the engine reads the first sentence. Every start is on record, also of runs that broke off."""
        old = json.loads(self.seal.read_text("utf-8"))
        if old.get("key") != hashlib.sha256(key).hexdigest():
            raise PermissionError("this is not the key that was sealed" if "key" in old else "seal the key first")
        self._note(starts=[*old.get("starts", ()), _now()])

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
        self._note(published=_now())


def fingerprint(*folders: Path) -> str:
    """Of every file under these folders, by name and content."""
    h = hashlib.sha256()
    for folder in folders:
        for p in sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
            h.update(f"{p.relative_to(folder)}\0".encode() + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
