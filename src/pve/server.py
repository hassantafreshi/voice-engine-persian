"""The engine over HTTP. Standard library only: the work is computation in a few threads, not many connections, so a
framework would add dependencies and no speed.

The plain interface:
    POST /synthesize {"text"}      -> audio/wav, 16-bit mono 24 kHz
    POST /stream     {"text"}      -> the same samples without a header, chunked, the rate in X-Sample-Rate
    GET  /health                   -> 200 "ok" once the voice is warm, 503 "loading" before
    optional fields: "voice", "style" (preset or object), "speed", "tone" (used when it is the name of a preset),
    "emphasis", "notation", "colloquial", "accurate", "scope" (an id or a list of ids like "project:NAME" or "doc:42", whose
    corrections count for this request); all other fields are ignored, so clients of other servers need no change.

The shape of ElevenLabs, so that a client changes only its base URL and key:
    POST /v1/text-to-speech/{voice_id}[/stream]?output_format=mp3_44100_128    {"text", "voice_settings": {"speed", "style"}}
    GET  /v1/voices, GET /v1/voices/{voice_id}, POST /v1/voices/add (multipart), DELETE /v1/voices/{voice_id}

And what is ours:
    GET  /voices                   voices with licence, attribution and whether their files are here
    GET  /credits                  who made the data, the voices and the models; "notices" is what a product must show
    POST /analyze {"text"}         words, readings, probabilities, flags; optional "nbest", "scope"
    POST /feedback {"text", "word", "reading"?, "ezafe"?, "accept"?, "scope"?}     a mistake for the calibration; with a
                                   "scope" (one id) the correction is judged in it and stored for it alone
    POST /voices {"name", "audio_base64", "consent": {"granted": true, "speaker", "statement"}, "gender"?}
    DELETE /voices/{voice_id}

A request is answered whole or with an error, never with half a sentence and status 200. The text is never logged.

Environment: PORT (5000), PVE_HOST, PVE_VOICE, PVE_API_KEY (then every call but /health needs it, as "xi-api-key" or
"Authorization: Bearer"), PVE_WORKERS (syntheses at once), PVE_QUEUE (requests that may wait), PVE_CORRECTIONS
(directory of the corrections, where /feedback writes the text it is sent; without it ~/.local/share/pve/corrections),
PVE_SCOPES (ids separated by commas whose corrections count in every request), PVE_ACCEPT_FEEDBACK=1 (a correction with
"accept" is obeyed at once, by everyone's requests).
Making and deleting voices needs PVE_API_KEY to be set.
"""
from __future__ import annotations

import base64
import binascii
import hmac
import json
import logging
import math
import os
import queue
import re
import select
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np

from .credits import credits
from .engine import Engine
from .models import DEFAULT_VOICE, ModelMissing, UnknownVoice
from .scopes import check_scopes
from .synth import audio as dsp
from .synth.clone import ClipError, ConsentError
from .synth.style import PRESETS, Style

MAX_CHARS, MAX_BODY, MAX_CLIP = 2000, 64 * 1024, 20 * 1024 * 1024
BAD_TEXT = f'a JSON object with "text" is needed, 1 to {MAX_CHARS} characters'
OWN = re.compile(r"/(synthesize|stream|analyze|feedback)")
ELEVEN = re.compile(r"/v1/text-to-speech/([^/]+)(/stream)?")
VOICE = re.compile(r"(?:/v1)?/voices/([^/]+)")
FORMAT = re.compile(r"(wav|pcm|mp3|opus)(?:_(\d{4,6}))?(?:_(\d{2,3}))?")
RATES = (8000, 16000, 22050, 24000, 32000, 44100, 48000)

log = logging.getLogger("pve.server")


class Refused(Exception):
    def __init__(self, code: int, message: str, kind: str = "invalid_request", headers: dict[str, str] | None = None):
        super().__init__(message)
        self.code, self.message, self.kind, self.headers = code, message, kind, headers or {}


class ClientGone(Exception):
    pass


def scopes_from_env() -> tuple[str, ...]:
    return tuple(x.strip() for x in os.environ.get("PVE_SCOPES", "").split(",") if x.strip())


@dataclass
class Config:
    host: str = "127.0.0.1"
    port: int = 5000
    voice: str = DEFAULT_VOICE
    api_key: str = ""
    workers: int = 2                         # syntheses at once
    waiting: int = 16                        # requests that may wait for one of them
    accept_feedback: bool = False
    scopes: tuple[str, ...] = ()             # for Engine.load: ids whose corrections always count
    client_timeout: float = 30.0             # seconds a client may be silent

    @classmethod
    def from_env(cls, **given: Any) -> Config:
        from .synth.base import threads

        e = os.environ
        c = cls(e.get("PVE_HOST", "127.0.0.1"), int(e.get("PORT", "5000")), e.get("PVE_VOICE", DEFAULT_VOICE), e.get("PVE_API_KEY", ""),
                int(e.get("PVE_WORKERS", "0")) or max(1, (os.cpu_count() or 2) // threads()), int(e.get("PVE_QUEUE", "16")), e.get("PVE_ACCEPT_FEEDBACK", "") == "1",
                scopes_from_env())
        for k, v in given.items():
            if v is not None:
                setattr(c, k, v)
        return c


@dataclass(frozen=True, slots=True)
class Speak:
    """One request for speech, checked."""
    text: str
    voice: str
    style: Style
    options: dict[str, Any] = field(default_factory=dict)


class Service:
    """The engine, how many may use it at once, and whether it is ready. The handler below only speaks HTTP."""

    def __init__(self, config: Config, load: Callable[[], Engine]):
        self.config, self._load, self.ready = config, load, threading.Event()
        self.engine: Engine | None = None
        self._free, self._waiting, self._lock = threading.Semaphore(config.workers), 0, threading.Lock()

    def warm(self) -> None:
        engine = self._load()
        engine.say("سلام")
        self.engine = engine
        self.ready.set()

    @contextmanager
    def turn(self, gone: Callable[[], bool] = lambda: False) -> Iterator[None]:
        """Wait for a worker. Refuses when too many wait; gives up when the client did."""
        with self._lock:
            if self._waiting >= self.config.waiting + self.config.workers:
                raise Refused(503, "busy, try again shortly", "busy", {"Retry-After": "1"})
            self._waiting += 1
        try:
            while not self._free.acquire(timeout=0.25):
                if gone():
                    raise ClientGone
            try:
                if gone():
                    raise ClientGone
                yield
            finally:
                self._free.release()
        finally:
            with self._lock:
                self._waiting -= 1

    def chunks(self, r: Speak, gone: Callable[[], bool]) -> Iterator[np.ndarray]:
        """Sound as it is made. A worker is held while there is something to compute, not while the client is slow to
        read: the chunks wait in memory for it."""
        out: queue.SimpleQueue = queue.SimpleQueue()
        stop, engine = threading.Event(), self.engine
        assert engine is not None                                              # the handler asks for it only when `ready`

        def make() -> None:
            try:
                with self.turn(lambda: stop.is_set() or gone()):
                    for c in engine.stream(r.text, voice=r.voice, style=r.style, ahead=0, **r.options):
                        out.put(c.audio)
                        if stop.is_set():
                            return
                out.put(None)
            except BaseException as e:                                          # noqa: BLE001 - raised in the thread that answers
                out.put(e)

        threading.Thread(target=make, name="pve-make", daemon=True).start()
        try:
            while (x := out.get()) is not None:
                if isinstance(x, BaseException):
                    raise x
                yield x
        finally:
            stop.set()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "pve", ""
    service: Service

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(self.service.config.client_timeout)

    def log_message(self, *a) -> None:                                          # requests are logged by `_speak`, without text
        pass

    # --------------------------------------------------------------------------------- answers
    def _send(self, code: int, kind: str, data: bytes, headers: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, value: Any, code: int = 200, headers: dict[str, str] | None = None) -> None:
        self._send(code, "application/json; charset=utf-8", json.dumps(value, ensure_ascii=False).encode(), headers)

    def _refuse(self, e: Refused) -> None:
        body = {"detail": {"status": e.kind, "message": e.message}} if self.path.startswith("/v1/") else {"error": e.message}
        self._json(body, e.code, e.headers)

    def _gone(self) -> bool:
        """Did the client hang up? Asked of the kernel, so that nothing is read from a connection another thread uses."""
        hung_up = getattr(select, "POLLRDHUP", 0) | select.POLLHUP | select.POLLERR
        poll = select.poll()
        try:
            poll.register(self.connection, hung_up)
            return bool(poll.poll(0))
        except (OSError, ValueError):                                             # already closed on our side
            return True

    def _chunk(self, data: bytes) -> None:
        """One piece of a chunked answer; the empty one ends it."""
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    # --------------------------------------------------------------------------------- requests
    def do_GET(self) -> None:
        self._answer(self._get)

    def do_POST(self) -> None:
        self._answer(self._post)

    def do_DELETE(self) -> None:
        self._answer(self._delete)

    def _answer(self, work: Callable[[str], None]) -> None:
        self._started = self._read = False
        # an unread body would be taken for the next request on this connection
        has_body = self.headers.get("Content-Length", "0") != "0" or "Transfer-Encoding" in self.headers
        try:
            path = urlsplit(self.path).path
            if path == "/health" and self.command == "GET":
                return self._send(200, "text/plain", b"ok") if self.service.ready.is_set() else self._send(503, "text/plain", b"loading")
            self._authorise()
            work(path)
        except (ClientGone, BrokenPipeError, ConnectionResetError, TimeoutError):
            log.info("the client hung up")
            self.close_connection = True
        except Exception as e:
            if has_body and not self._read:
                self.close_connection = True
            refused = _as_refusal(e)
            if refused.code == 500:
                log.error("failed: %s", type(e).__name__, exc_info=log.isEnabledFor(logging.DEBUG))
            if self._started:                                                    # the status is gone: the unfinished stream tells the client
                self.close_connection = True
                return
            try:
                self._refuse(refused)
            except OSError:
                self.close_connection = True

    def _authorise(self) -> None:
        key = self.service.config.api_key
        given = self.headers.get("xi-api-key") or self.headers.get("Authorization", "").removeprefix("Bearer ")
        if key and not hmac.compare_digest(given.encode(), key.encode()):
            raise Refused(401, "the API key is missing or wrong", "invalid_api_key")

    def _engine(self) -> Engine:
        if self.service.engine is None:
            raise Refused(503, "loading", "loading", {"Retry-After": "2"})
        return self.service.engine

    def _body(self, limit: int = MAX_BODY, message: str = BAD_TEXT) -> bytes:
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            n = 0
        if not 0 < n <= limit:
            self.close_connection = True
            raise Refused(400, message)
        data = self.rfile.read(n)
        if len(data) < n:
            raise ClientGone
        self._read = True
        return data

    def _object(self, limit: int = MAX_BODY, message: str = BAD_TEXT) -> dict[str, Any]:
        try:
            d = json.loads(self._body(limit, message))
        except (ValueError, RecursionError):
            raise Refused(400, message) from None
        if not isinstance(d, dict):
            raise Refused(400, message)
        return d

    # --------------------------------------------------------------------------------- routes
    def _get(self, path: str) -> None:
        if path == "/voices":
            r = self._engine().registry
            return self._json({"default": self.service.config.voice, "styles": list(PRESETS), "voices": [v.json() | {"ready": r.ready(v.id)} for v in self._engine().voices()]})
        if path == "/credits":
            return self._json(credits(self._engine().registry))
        if path == "/v1/voices":
            return self._json({"voices": [_eleven_voice(v) for v in self._engine().voices() if self._engine().registry.ready(v.id)]})
        if path == "/v1/models":
            return self._json([{"model_id": "pve", "name": "Persian voice engine", "can_do_text_to_speech": True, "languages": [{"language_id": "fa", "name": "Persian"}]}])
        if path.startswith("/v1/") and (m := VOICE.fullmatch(path)):
            return self._json(_eleven_voice(self._engine().registry.voice(unquote(m[1]))))
        raise Refused(404, "not found", "not_found")

    def _post(self, path: str) -> None:
        if m := ELEVEN.fullmatch(path):
            engine = self._engine()
            form, rate, bitrate = _format(parse_qs(urlsplit(self.path).query).get("output_format", ["mp3_44100_128"])[0])
            return self._speak(_eleven_request(self._object(), unquote(m[1])), engine, form, rate, bitrate, bool(m[2]))
        if path in ("/voices", "/v1/voices/add"):
            return self._clone()
        if not (m := OWN.fullmatch(path)):
            raise Refused(404, "not found", "not_found")
        engine = self._engine()
        d = self._object()
        if m[1] == "analyze":
            return self._json(engine.analyse(_text(d), nbest=min(10, max(0, _whole(d.get("nbest", 0)))), scopes=_scopes(d)))
        if m[1] == "feedback":
            return self._feedback(d, engine)
        r = _own_request(d, self.service.config.voice)
        return self._speak(r, engine, "pcm", dsp.RATE, 0, True) if m[1] == "stream" else self._speak(r, engine, "wav", dsp.RATE, 0, False)

    def _delete(self, path: str) -> None:
        if not (m := VOICE.fullmatch(path)):
            raise Refused(404, "not found", "not_found")
        self._guard_voices()
        self._engine().delete_voice(unquote(m[1]))
        self._json({"status": "ok"})

    def _speak(self, r: Speak, engine: Engine, form: str, rate: int, bitrate: int, stream: bool) -> None:
        t0 = time.perf_counter()
        engine.registry.voice(r.voice)                                           # 404 before any waiting
        if form in ("mp3", "opus") and not dsp.ffmpeg():
            raise Refused(501, f"{form} needs ffmpeg on the server; ask for pcm_24000 or wav_24000", "unsupported_output_format")
        seconds, first = 0.0, 0.0

        def counted() -> Iterator[np.ndarray]:
            nonlocal seconds
            for x in self.service.chunks(r, self._gone):
                seconds += len(x) / dsp.RATE
                yield x

        parts = dsp.encode_stream(counted(), form, rate, bitrate)
        headers = {"X-Sample-Rate": str(rate)}
        if stream:
            for b in parts:
                if not first:                                                    # nothing is promised before there is sound
                    first = time.perf_counter() - t0
                    self._start(dsp.FORMATS[form], headers)
                self._chunk(b)
            if not first:
                self._start(dsp.FORMATS[form], headers)
            self._chunk(b"")
        else:
            self._send(200, dsp.FORMATS[form], b"".join(parts), headers)
        log.info("speak voice=%s format=%s chars=%d audio_s=%.2f first_s=%.3f took_s=%.3f", r.voice, form, len(r.text), seconds, first, time.perf_counter() - t0)

    def _start(self, kind: str, headers: dict[str, str]) -> None:
        self._started = True
        self.send_response(200)
        self.send_header("Content-Type", kind)
        for k, v in headers.items():
            self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _feedback(self, d: dict[str, Any], engine: Engine) -> None:
        if engine.corrections is None:
            raise Refused(501, "this engine was loaded without a directory for corrections", "not_supported")
        word, reading, ezafe = d.get("word"), d.get("reading", ""), d.get("ezafe")
        if isinstance(word, bool) or not isinstance(word, (str, int)) or not isinstance(reading, str) or ezafe not in (None, True, False):
            raise Refused(400, '"word" is the word as written or its number, "reading" its right phones, "ezafe" true or false')
        scope = d.get("scope") or ""
        if not isinstance(scope, str):
            raise Refused(400, "scope must be one id: the correction is stored under it")
        accept = d.get("accept") is True
        if accept and not self.service.config.accept_feedback:
            raise Refused(403, "this server records corrections but does not obey them by itself (PVE_ACCEPT_FEEDBACK)", "forbidden")
        diagnosis, broken = engine.report(_text(d), word, reading, ezafe, accept=accept, scope=scope)
        self._json({"layer": diagnosis.layer, "reason": diagnosis.reason, "advice": diagnosis.advice, "said": diagnosis.got, "p": diagnosis.p, "override": diagnosis.override,
                    "accepted": accept and diagnosis.override is not None and not broken, "would_break": broken})

    # --------------------------------------------------------------------------------- cloning
    def _guard_voices(self) -> None:
        if not self.service.config.api_key:
            raise Refused(403, "voices can be made and deleted only on a server with PVE_API_KEY set", "forbidden")

    def _clone(self) -> None:
        self._guard_voices()
        engine = self._engine()
        kind = self.headers.get("Content-Type", "")
        if kind.startswith("multipart/form-data"):
            fields, files = _multipart(self._body(MAX_CLIP, "the recording is missing or larger than 20 MB"), kind)
            clip = files[0] if files else b""
            consent: dict[str, Any] = {k.removeprefix("consent_"): v for k, v in fields.items() if k.startswith("consent_")}
            consent["granted"] = consent.get("granted", "").lower() in ("true", "1", "yes")
            d: dict[str, Any] = {**fields, "consent": consent}
        else:
            d = self._object(MAX_CLIP, 'a JSON object with "name", "audio_base64" and "consent" of at most 20 MB is needed')
            try:
                clip = base64.b64decode(d.get("audio_base64") or "", validate=True)
            except (TypeError, ValueError, binascii.Error):
                raise Refused(400, "audio_base64 is not base64") from None
        if not all(isinstance(d.get(k, ""), str) for k in ("name", "gender", "base")):
            raise Refused(400, "name, gender and base are strings")
        with self.service.turn(self._gone):
            voice, advice = engine.clone(clip, d.get("name", ""), d.get("consent") or {}, d.get("gender", ""), d.get("base", ""))
        self._json({"voice_id": voice.id, "requires_verification": False, "voice": voice.json(), "advice": list(advice)})


# ------------------------------------------------------------------------------------------------ reading requests
def _text(d: dict[str, Any]) -> str:
    text = d.get("text")
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_CHARS:
        raise Refused(400, BAD_TEXT)
    return text


def _scopes(d: dict[str, Any]) -> frozenset[str]:
    given = d.get("scope")
    if not isinstance(given, (str, list, type(None))):
        raise Refused(400, "scope must be an id or a list of ids")
    return check_scopes(given or ())


def _whole(x: Any) -> int:
    return x if isinstance(x, int) and not isinstance(x, bool) else 0


def _own_request(d: dict[str, Any], default: str) -> Speak:
    text, voice, style = _text(d), d.get("voice") or default, d.get("style")
    if not isinstance(voice, str):
        raise Refused(400, "voice must be the id of a voice")
    if style is None and d.get("tone") in PRESETS:                                # a tone we do not know is said neutrally
        style = d["tone"]
    if not isinstance(style, (str, dict, type(None))):
        raise Refused(400, "style must be the name of a style or an object")
    if d.get("speed") is not None:
        style = {**({"preset": style} if isinstance(style, str) else style or {}), "speed": d["speed"]}
    options: dict[str, Any] = {k: True for k in ("notation", "accurate", "colloquial") if d.get(k) is True}
    if isinstance(words := d.get("emphasis"), list) and all(isinstance(x, (str, int)) for x in words):
        options["emphasis"] = words
    if scopes := _scopes(d):
        options["scopes"] = scopes
    return Speak(text, voice, Style.of(style), options)


def _eleven_request(d: dict[str, Any], voice: str) -> Speak:
    """`style` of ElevenLabs is a number from 0 to 1, more expression; ours by name works too. The rest of their
    settings has no counterpart and is ignored."""
    s = d.get("voice_settings") or {}
    if not isinstance(s, dict):
        raise Refused(400, "voice_settings must be an object")
    how = s.get("style")
    style: dict[str, Any] = {"preset": how} if isinstance(how, str) else {"range": 1 + 0.4 * min(max(how, 0.0), 1.0)} if isinstance(how, (int, float)) and not math.isnan(how) else {}
    if s.get("speed") is not None:
        style["speed"] = s["speed"]
    return Speak(_text(d), voice, Style.of(style))


def _format(name: str) -> tuple[str, int, int]:
    m = FORMAT.fullmatch(name)
    rate = int(m[2] or (44100 if m[1] == "mp3" else 24000)) if m else 0
    if m is None or rate not in RATES or m[1] == "mp3" and rate not in (16000, 22050, 24000, 32000, 44100, 48000) or m[3] and not 16 <= int(m[3]) <= 320:
        raise Refused(400, "output_format is one of wav_24000, pcm_16000, pcm_22050, pcm_24000, pcm_44100, mp3_22050_32, mp3_44100_128, opus_48000_64 ...", "invalid_output_format")
    return m[1], rate, int(m[3] or 0)


def _eleven_voice(v) -> dict[str, Any]:
    return {"voice_id": v.id, "name": v.name, "category": "cloned" if v.base else "premade", "description": v.note,
            "labels": {"gender": v.gender, "language": "fa", "licence": v.licence, "licence_status": v.licence_status, "attribution": v.attribution}}


def _multipart(body: bytes, content_type: str) -> tuple[dict[str, str], list[bytes]]:
    m = re.search(r'boundary="?([^";]{1,200})"?', content_type)
    if not m:
        raise Refused(400, "the form has no boundary")
    fields: dict[str, str] = {}
    files: list[bytes] = []
    for part in (b"\r\n" + body).split(b"\r\n--" + m[1].encode())[1:]:
        head, gap, data = part.partition(b"\r\n\r\n")
        if part.startswith(b"--") or not gap:
            continue
        name = re.search(r'\bname="([^"]*)"', head.decode("utf-8", "replace"))
        if b"filename=" in head:
            files.append(data)
        elif name:
            fields[name[1]] = data.decode("utf-8", "replace")
    return fields, files


def _as_refusal(e: Exception) -> Refused:
    if isinstance(e, Refused):
        return e
    if isinstance(e, UnknownVoice):
        return Refused(404, str(e), "voice_not_found")
    if isinstance(e, ConsentError):
        return Refused(403, str(e), "consent_required")
    if isinstance(e, ClipError):
        return Refused(400, str(e), "invalid_recording")
    if isinstance(e, ModelMissing):
        return Refused(503, "the files of this voice are not on the server", "voice_not_installed")
    if isinstance(e, ValueError):                                                 # our own checks of styles, phones, corrections
        return Refused(400, str(e))
    return Refused(500, "synthesis failed", "internal_error")


# ------------------------------------------------------------------------------------------------ running
class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def handle_error(self, request, client_address) -> None:
        log.info("connection lost: %s", type(sys.exc_info()[1]).__name__)


def make_server(service: Service) -> Server:
    return Server((service.config.host, service.config.port), type("BoundHandler", (Handler,), {"service": service}))


def serve(config: Config, load: Callable[[], Engine]) -> None:
    """Answers /health from the first moment. A voice that cannot be loaded ends the process, so that whoever
    runs it starts it again instead of saying "loading" for ever."""
    service = Service(config, load)
    server = make_server(service)

    def warm() -> None:
        t = time.perf_counter()
        try:
            service.warm()
        except BaseException as e:                                               # noqa: BLE001
            log.critical("cannot load the voice %s: %s: %s", config.voice, type(e).__name__, e)
            os._exit(1)
        log.info("ready after %.1f s, voice %s, http://%s:%d", time.perf_counter() - t, config.voice, *server.server_address[:2])

    threading.Thread(target=warm, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = ["Config", "Refused", "Server", "Service", "make_server", "serve"]
