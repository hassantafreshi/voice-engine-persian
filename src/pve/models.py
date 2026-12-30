"""The voices: what exists, under which licence, where the files are, and how they get here.

    r = Registry()                      # data/voices.json and the clones on this machine
    r.fetch("mana")                     # the only function that uses the network; `pve models fetch`
    r.backend("mana")                   # a loaded voice; ModelMissing when its files are not here

Files live under $PVE_MODELS (default: $XDG_DATA_HOME/pve/models), cloned voices under $PVE_CLONES (default: clones/
beside them). Nothing is downloaded at import or while speaking: a missing file is an error that names the command.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .synth.base import Backend
    from .synth.clone import Converter

log = logging.getLogger("pve")
MANIFEST = Path(__file__).resolve().parent / "data" / "voices.json"
DEFAULT_VOICE = "mana"               # the best voice whose licence needs no further word from anyone
CONVERTER = "s3gen-turbo-q4"         # what cloning needs beside a base voice


class ModelMissing(FileNotFoundError):
    """A file of the voice is not on this machine."""


class UnknownVoice(KeyError):
    def __str__(self) -> str:
        return str(self.args[0])


class DownloadError(RuntimeError):
    pass


def models_dir() -> Path:
    if there := os.environ.get("PVE_MODELS"):
        return Path(there)
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "pve" / "models"


def clones_dir() -> Path:
    there = os.environ.get("PVE_CLONES")
    return Path(there) if there else models_dir() / "clones"


@dataclass(frozen=True, slots=True)
class File:
    path: str                        # below the models directory
    url: str
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class Model:
    id: str
    files: tuple[File, ...]
    licence: str
    source: str
    package: str = ""                # a Python package this model needs


@dataclass(frozen=True, slots=True)
class Voice:
    id: str
    name: str
    gender: str
    backend: str
    model: str
    speaker: str | int | None
    gain_db: float                   # fixed gain to -18 LUFS, measured once
    licence: str
    licence_status: str              # "clean" | "needs-confirmation"
    attribution: str
    note: str = ""
    base: str = ""                   # for a clone: the voice that speaks before the conversion
    f0: float = 0.0                  # median pitch in Hz, to find the nearest base voice

    def json(self) -> dict:
        d = {k: getattr(self, k) for k in ("id", "name", "gender", "backend", "licence", "licence_status", "attribution", "note")}
        return d | ({"base": self.base} if self.base else {})


@dataclass(slots=True)
class Registry:
    directory: Path = field(default_factory=models_dir)
    manifest: Path = MANIFEST
    clones: Path = Path()                    # default: $PVE_CLONES, else beside the models
    models: dict[str, Model] = field(init=False)
    voices: dict[str, Voice] = field(init=False)
    _loaded: dict[str, Backend] = field(init=False, default_factory=dict)
    _s3gen: Converter | None = field(init=False, default=None)
    _warned: set[str] = field(init=False, default_factory=set)
    _lock: threading.RLock = field(init=False, default_factory=threading.RLock)

    def __post_init__(self) -> None:
        self.directory = Path(self.directory)
        self.clones = Path(self.clones) if self.clones != Path() else clones_dir() if "PVE_CLONES" in os.environ else self.directory / "clones"
        d = json.loads(self.manifest.read_text("utf-8"))
        self.models = {k: Model(k, tuple(File(**f) for f in m["files"]), m["licence"], m["source"], m.get("package", "")) for k, m in d["models"].items()}
        self.voices = {v["id"]: Voice(**v) for v in d["voices"]}

    # --------------------------------------------------------------------------------- what there is
    def voice(self, voice_id: str) -> Voice:
        if v := self.voices.get(voice_id):
            return v
        if v := self.cloned().get(voice_id):
            return v
        raise UnknownVoice(f"unknown voice {voice_id!r}; there are {', '.join([*self.voices, *self.cloned()])}")

    def cloned(self) -> dict[str, Voice]:
        from .synth.clone import read_clones
        return read_clones(self.clones)

    def needs(self, voice_id: str) -> list[str]:
        """Ids of the models a voice is made of."""
        v = self.voice(voice_id)
        return [*self.needs(v.base), v.model] if v.base else [v.model]

    def path(self, model: str, end: str) -> Path:
        """The file of a model whose name ends so. Raises ModelMissing when any file of the model is absent or cut off."""
        self.require(model)
        return self.directory / next(f.path for f in self.models[model].files if f.path.endswith(end))

    def missing(self, model: str) -> list[File]:
        """By size, which is quick; `check` reads the files."""
        return [f for f in self.models[model].files if not (p := self.directory / f.path).is_file() or p.stat().st_size != f.size]

    def ready(self, voice_id: str) -> bool:
        return not any(self.missing(m) for m in self.needs(voice_id))

    def require(self, model: str) -> None:
        if gone := self.missing(model):
            raise ModelMissing(f"{gone[0].path} is not in {self.directory}. Run `pve models fetch {model}` first (or set PVE_MODELS).")

    # --------------------------------------------------------------------------------- loading
    def backend(self, voice_id: str) -> Backend:
        """The voice, loaded once and shared by all threads."""
        v = self.voice(voice_id)
        with self._lock:
            if voice_id not in self._loaded:
                self._loaded[voice_id] = self._load(v)
                if v.licence_status != "clean" and v.id not in self._warned:
                    self._warned.add(v.id)
                    log.warning("voice %s: its licence needs confirmation (%s)", v.id, v.note)
            return self._loaded[voice_id]

    def _load(self, v: Voice) -> Backend:
        if v.backend == "s3gen":
            from .synth.clone import Converted, Target
            return Converted(self.backend(v.base), self.converter(), Target.load(self.clones / v.id / "target.npz"))
        if v.backend == "tiny-ava":
            from .synth.tiny import TinyAva
            return TinyAva(self.path(v.model, ".onnx"), str(v.speaker))
        if v.backend == "piper":
            from .synth.piper import Piper
            return Piper(self.path(v.model, ".onnx"), v.speaker if isinstance(v.speaker, int) else None, v.id)
        if v.backend == "pokka":
            from .synth.pokka import Pokka
            return Pokka(self.path(v.model, "config.json").parent, str(v.speaker))
        raise ValueError(f"voice {v.id}: no backend {v.backend!r} in this version")

    def converter(self) -> Converter:
        from .synth.clone import Converter
        with self._lock:
            if self._s3gen is None:
                self._s3gen = Converter(self.path(CONVERTER, "speech_encoder_q4.onnx").parent)
            return self._s3gen

    def forget(self, voice_id: str) -> None:
        with self._lock:
            self._loaded.pop(voice_id, None)

    # --------------------------------------------------------------------------------- files
    def fetch(self, names: Iterable[str] = (), report: Callable[[str], None] = lambda s: None) -> None:
        """Download what is missing of these voices or models (default: every voice with a clean licence and no extra
        package). Every file is checked against the size and the sha256 of the manifest before it gets its name."""
        wanted: dict[str, None] = {}
        for n in names or [v.id for v in self.voices.values() if v.licence_status == "clean" and not self.models[v.model].package]:
            wanted.update(dict.fromkeys([n] if n in self.models else self.needs(n)))
        for m in wanted:
            for f in self.missing(m):
                report(f"{f.path}  {f.size / 1e6:.1f} MB")
                _download(f, self.directory / f.path)
            report(f"{m}: complete, licence {self.models[m].licence}")

    def check(self, model: str) -> list[str]:
        """Files of a model whose content is not what the manifest says."""
        return [f.path for f in self.models[model].files if not (p := self.directory / f.path).is_file() or _sha256(p) != f.sha256]


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _download(f: File, to: Path, tries: int = 3) -> None:
    to.parent.mkdir(parents=True, exist_ok=True)
    part = to.with_name(f"{to.name}.{os.getpid()}.part")
    why = ""
    try:
        for n in range(tries):
            if n:
                time.sleep(2.0**n)
            h, size = hashlib.sha256(), 0
            try:
                with urllib.request.urlopen(urllib.request.Request(f.url, headers={"User-Agent": "pve"}), timeout=60) as r, part.open("wb") as out:
                    while block := r.read(1 << 20):
                        size += len(block)
                        if size > f.size:
                            break
                        h.update(block)
                        out.write(block)
            except OSError as e:
                why = str(e)
                continue
            if size == f.size and h.hexdigest() == f.sha256:
                part.replace(to)
                return
            why = "its content is not what the manifest promises"
    finally:
        part.unlink(missing_ok=True)
    raise DownloadError(f"{f.url}: {why}")


__all__ = ["CONVERTER", "DEFAULT_VOICE", "DownloadError", "File", "Model", "ModelMissing", "Registry", "UnknownVoice", "Voice", "clones_dir", "models_dir"]
