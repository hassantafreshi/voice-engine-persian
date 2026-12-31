"""The command `pve`.

    pve say "علی سوار کشتی شد." -o out.wav --voice mana --style calm
    pve phones "..."                    the pronunciation, in the notation that `pve say --notation` reads
    pve explain "..." [--word کشتی]     why each word is read as it is
    pve voices                          voices, licences, whether their files are here
    pve credits [--json]                who made the data, the voices and the models; what a product must show
    pve models fetch [voice ...]        download the files (checked by sha256); pve models check
    pve serve --port 5000               the HTTP server
    pve clone clip.wav --name "..." --speaker "..." --consent "..."
    pve report "text" word --reading koSti [--ezafe | --no-ezafe] [--accept] [--scope project:NAME]
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from .models import DEFAULT_VOICE, DownloadError, ModelMissing, Registry, UnknownVoice


def corrections_dir() -> Path:
    there = os.environ.get("PVE_CORRECTIONS")
    return Path(there) if there else Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "pve" / "corrections"


def _scopes(a) -> tuple[str, ...]:
    from .server import scopes_from_env
    if isinstance(a.scope, str):                                       # `pve report`: where to store, beside the active ones
        return scopes_from_env()
    return tuple(a.scope or scopes_from_env())


def _engine(a, voice: str | None = None):
    from .engine import Engine
    return Engine.load(voice or a.voice, corrections=corrections_dir(), scopes=_scopes(a))


def _text(a) -> str:
    return sys.stdin.read() if a.text == "-" else a.text


def _text_side(scopes: Sequence[str] = ()):
    """An engine without a voice: for commands that make no sound."""
    from .compiler import Compiler
    from .engine import Engine
    return Engine(Compiler.load(), Registry(), corrections=corrections_dir(), scopes=scopes)


def say(a) -> None:
    style = {k: v for k in ("speed", "pitch", "range", "energy", "pause") if (v := getattr(a, k)) is not None} | {"preset": a.style}
    speech = _engine(a).say(_text(a), style=style, emphasis=a.emphasis, notation=a.notation, colloquial=a.colloquial, accurate=a.accurate)
    if str(a.output) == "-":
        sys.stdout.buffer.write(speech.encode("wav"))
        return
    speech.save(a.output)
    print(f"{a.output}: {speech.seconds:.2f} s")


def phones(a) -> None:
    print(_text_side(_scopes(a)).phonemes(_text(a), colloquial=a.colloquial))


def explain(a) -> None:
    print(_text_side(_scopes(a)).explain(_text(a), a.word))


def voices(a) -> None:
    r = Registry()
    for v in [*r.voices.values(), *r.cloned().values()]:
        print(f"{v.id:14} {v.gender:7} {'here' if r.ready(v.id) else 'not fetched':12} {v.licence}{'' if v.licence_status == 'clean' else '  (' + v.licence_status + ')'}")
        for line in filter(None, (v.note, v.attribution)):
            print(f"{'':14} {line}")


def credits(a) -> None:
    import json

    from .credits import as_text
    from .credits import credits as collect
    found = collect(Registry())
    print(json.dumps(found, ensure_ascii=False, indent=1) if a.json else as_text(found))


def models(a) -> None:
    r = Registry()
    if a.action == "fetch":
        r.fetch(a.names, print)
        return
    bad = {m: r.check(m) for m in r.models if not a.names or m in a.names or any(m in r.needs(n) for n in a.names if n in r.voices)}
    for m, files in bad.items():
        print(f"{m}: " + ("complete" if not files else "missing or damaged: " + ", ".join(files)))
    if a.names and any(bad.values()):
        raise SystemExit(1)


def serve(a) -> None:
    from .engine import Engine
    from .scopes import check_scopes
    from .server import Config
    from .server import serve as run
    config = Config.from_env(host=a.host, port=a.port, voice=a.voice_given, workers=a.workers, scopes=tuple(a.scope) or None)
    check_scopes(config.scopes)                                        # a mistyped one is an error now, not in the loading thread
    run(config, lambda: Engine.load(config.voice, corrections=corrections_dir(), scopes=config.scopes))


def clone(a) -> None:
    from .synth.clone import CloneStore
    consent = {"granted": True, "speaker": a.speaker, "statement": a.consent}
    voice, advice = CloneStore(Registry()).create(a.clip.read_bytes(), a.name, consent, a.gender, a.base)
    print(voice.id)
    for x in advice:
        print("note: " + x, file=sys.stderr)


def report(a) -> None:
    word = int(a.word) if a.word.isascii() and a.word.isdigit() else a.word
    diagnosis, broken = _text_side(_scopes(a)).report(a.text, word, a.reading, a.ezafe, accept=a.accept, scope=a.scope)
    print(diagnosis)
    if diagnosis.golden and diagnosis.golden in broken:
        print("not accepted: a mark in the text, another correction or the grammar is stronger, so it would not repair its own sentence")
    elif broken:
        print("not accepted: these sentences would change\n    " + "\n    ".join(broken))
    elif a.accept:
        print("accepted" if diagnosis.override else "nothing to correct" if diagnosis.layer == "none" else "recorded; no correction can repair this")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pve", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name: str, run, help: str) -> argparse.ArgumentParser:
        q = sub.add_parser(name, help=help)
        q.set_defaults(run=run)
        return q

    def scope(q: argparse.ArgumentParser) -> None:
        q.add_argument("--scope", action="append", default=[], metavar="ID", help='corrections with this scope count too, such as "project:NAME" or "doc:42"; may be repeated (default: $PVE_SCOPES)')

    q = add("say", say, "speak a text into a file")
    q.add_argument("text", help='"-" reads standard input')
    q.add_argument("-o", "--output", type=Path, default=Path("out.wav"), help="the ending gives the format: .wav .mp3 .opus .pcm; - writes WAV to standard output")
    q.add_argument("--voice", default=os.environ.get("PVE_VOICE", DEFAULT_VOICE))
    q.add_argument("--style", default="neutral", help="neutral calm cheerful news formal sad excited")
    for name, what in (("speed", "factor"), ("pitch", "semitones"), ("range", "factor on the melody"), ("energy", "dB"), ("pause", "factor on pauses")):
        q.add_argument("--" + name, type=float, help=what)
    q.add_argument("--emphasis", action="append", default=[], help="a word to stress; may be repeated")
    q.add_argument("--notation", action="store_true", help="the text is phones, as `pve phones` writes them")
    q.add_argument("--colloquial", action="store_true", help="Tehrani reductions")
    q.add_argument("--accurate", action="store_true", help="listen to the result and repeat what was misread (needs PVE_VERIFIER)")
    scope(q)
    q = add("phones", phones, "the pronunciation of a text")
    q.add_argument("text")
    scope(q)
    q.add_argument("--colloquial", action="store_true")
    q = add("explain", explain, "why the words are read as they are")
    q.add_argument("text")
    q.add_argument("--word")
    scope(q)
    q = add("credits", credits, "who made the data, the voices and the models, and what a product must show")
    q.add_argument("--json", action="store_true")
    add("voices", voices, "list the voices")
    q = add("models", models, "download or check the voice files")
    q.add_argument("action", choices=("fetch", "check"))
    q.add_argument("names", nargs="*", help="voices or models; without any: the voices with a clean licence")
    q = add("serve", serve, "run the HTTP server")
    q.add_argument("--host")
    q.add_argument("--port", type=int)
    q.add_argument("--voice", dest="voice_given")
    q.add_argument("--workers", type=int, help="syntheses at once")
    scope(q)
    q = add("clone", clone, "make a voice from a recording of 5 to 10 seconds")
    q.add_argument("clip", type=Path)
    q.add_argument("--name", required=True)
    q.add_argument("--speaker", required=True, help="whose voice it is")
    q.add_argument("--consent", required=True, help="the words of the speaker's agreement, or where it is kept")
    q.add_argument("--gender", default="", choices=("", "female", "male"))
    q.add_argument("--base", default="", help="the voice underneath; default: the nearest in pitch")
    q = add("report", report, "report a misread word")
    q.add_argument("text")
    q.add_argument("word", help="as written, or its number among the spoken words from 0")
    q.add_argument("--reading", default="", help="the right phones")
    q.add_argument("--ezafe", action=argparse.BooleanOptionalAction, default=None)
    q.add_argument("--accept", action="store_true", help="obey the correction from now on")
    q.add_argument("--scope", default="", metavar="ID", help='store the correction for this scope alone, such as "project:NAME" or "doc:42", and judge the text in it ($PVE_SCOPES count too)')
    return p


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    a = _parser().parse_args(argv)
    try:
        a.run(a)
    except (ModelMissing, UnknownVoice, DownloadError, ValueError, OSError, RuntimeError) as e:
        raise SystemExit(f"pve: {e}") from None


if __name__ == "__main__":
    main()
