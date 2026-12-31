"""The HTTP server with a voice that needs no files."""
import base64
import http.client
import json
import logging
import threading
import time

import numpy as np
import pytest
from test_synth_units import NONE, FakeVoice

from pve.compiler import Compiler
from pve.engine import Engine
from pve.models import Registry
from pve.server import Config, Service, make_server
from pve.synth.audio import ffmpeg, read_wav

TEXT = "علی سوار کشتی شد."


class Slow(FakeVoice):
    gate = None

    def render(self, phrase, p, forms=NONE):
        if self.gate is not None:
            self.gate.wait(10)
        return super().render(phrase, p)


class Client:
    def __init__(self, port, **headers):
        self.port, self.headers = port, headers

    def __call__(self, method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body, ensure_ascii=False).encode()
        c.request(method, path, data, {**self.headers, **headers})
        r = c.getresponse()
        out = r.read()
        c.close()
        return r.status, dict(r.getheaders()), out


@pytest.fixture(scope="module")
def compiler():
    return Compiler.load()


@pytest.fixture
def start(tmp_path, compiler):
    servers = []

    def run(warm=True, **config):
        registry = Registry(tmp_path)
        voice = Slow()
        registry._loaded["mana"] = voice
        service = Service(Config(port=0, **config), lambda: Engine(compiler, registry, "mana", corrections=tmp_path / "corrections"))
        if warm:
            service.warm()
        server = make_server(service)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        client = Client(server.server_address[1])
        client.service, client.voice = service, voice
        return client

    yield run
    for s in servers:
        s.shutdown()
        s.server_close()


def test_health_says_loading_then_ok(start):
    ask = start(warm=False)
    assert ask("GET", "/health")[::2] == (503, b"loading")
    assert ask("POST", "/synthesize", {"text": TEXT})[0] == 503
    ask.service.warm()
    assert ask("GET", "/health")[::2] == (200, b"ok")


def test_synthesize_and_stream_carry_the_same_sound(start):
    ask = start()
    code, headers, wav = ask("POST", "/synthesize", {"text": TEXT, "length_scale": 1.1, "seed": 4, "tone": "unknown"})
    assert code == 200 and headers["Content-Type"] == "audio/wav"
    x, rate = read_wav(wav)
    assert rate == 24000 and len(x) > 6000 and wav[22:24] == b"\x01\x00" and wav[34:36] == b"\x10\x00"
    code, headers, raw = ask("POST", "/stream", {"text": TEXT})
    assert code == 200 and headers["X-Sample-Rate"] == "24000" and headers["Transfer-Encoding"] == "chunked"
    assert raw == wav[44:]


@pytest.mark.parametrize("body", [b"", b"{", b"[]", b'{"text": ""}', b'{"text": "  "}', b'{"text": 5}', json.dumps({"text": "a" * 2001}).encode(), b"[" * 5000,
                                  json.dumps({"text": "a", "pad": "x" * 65536}).encode()])
def test_bad_bodies_get_400(start, body):
    ask = start()
    for path in ("/synthesize", "/stream"):
        code, _, out = ask("POST", path, body)
        assert code == 400 and "2000" in json.loads(out)["error"]


@pytest.mark.parametrize("extra,code", [({"voice": "nobody"}, 404), ({"voice": "parisa"}, 503), ({"style": "angry"}, 400), ({"speed": "fast"}, 400), ({"accurate": True}, 400),
                                        ({"notation": True}, 400), ({"style": {"preset": "calm", "pitch": 1}, "speed": 1.1}, 200)])
def test_our_fields_are_checked(start, monkeypatch, extra, code):
    monkeypatch.delenv("PVE_VERIFIER", raising=False)
    assert start()("POST", "/synthesize", {"text": TEXT, **extra})[0] == code


def test_a_connection_can_be_used_again_after_an_error(start):
    c = http.client.HTTPConnection("127.0.0.1", start().port, timeout=20)
    for body, code in (({"text": ""}, 400), ({"text": TEXT}, 200), ({"text": TEXT, "style": "x"}, 400), ({"text": TEXT}, 200)):
        c.request("POST", "/synthesize", json.dumps(body))
        r = c.getresponse()
        assert r.status == code
        r.read()


def test_text_is_never_logged(start, caplog):
    caplog.set_level(logging.DEBUG)
    ask = start()
    ask("POST", "/synthesize", {"text": TEXT})
    ask("POST", "/synthesize", {"text": TEXT, "style": "x"})
    assert "chars=17" in caplog.text and "کشتی" not in caplog.text


def test_unknown_paths(start):
    ask = start()
    assert ask("GET", "/")[0] == ask("POST", "/v1/nothing", {"text": TEXT})[0] == ask("DELETE", "/x")[0] == 404


# ------------------------------------------------------------------------------------------------ load
def test_too_many_requests_are_told_so(start):
    ask = start(workers=1, waiting=1)
    ask.voice.gate = threading.Event()
    codes = []
    ts = [threading.Thread(target=lambda n=n: codes.append(ask("POST", "/synthesize", {"text": TEXT + " " + "بله " * n}))) for n in range(1, 5)]
    for t in ts:
        t.start()
    time.sleep(0.6)
    assert ask("GET", "/health")[0] == 200
    ask.voice.gate.set()
    for t in ts:
        t.join()
    assert sorted(c for c, _, _ in codes) == [200, 200, 503, 503]
    assert next(h for c, h, _ in codes if c == 503)["Retry-After"]


def test_a_client_that_left_is_not_served(start):
    ask = start(workers=1)
    ask.voice.gate = threading.Event()
    before = len(ask.voice.said)
    first = threading.Thread(target=ask, args=("POST", "/synthesize", {"text": TEXT}))
    first.start()
    time.sleep(0.3)
    c = http.client.HTTPConnection("127.0.0.1", ask.port, timeout=20)
    c.request("POST", "/synthesize", json.dumps({"text": "یک متن دیگر."}))
    time.sleep(0.3)
    c.close()
    time.sleep(0.6)
    ask.voice.gate.set()
    first.join()
    time.sleep(0.4)
    assert len(ask.voice.said) == before + 1


def test_a_failure_in_the_middle_of_a_stream_is_visible(start):
    ask = start()
    render = ask.voice.render

    def fail_second(phrase, p, forms=NONE):
        if len(ask.voice.said) > 1:
            raise RuntimeError("broken")
        return render(phrase, p)

    ask.voice.render = fail_second
    with pytest.raises(http.client.IncompleteRead):
        ask("POST", "/stream", {"text": TEXT + " " + "این یک جمله‌ی دیگر است."})
    code, _, out = ask("POST", "/synthesize", {"text": "حرف تازه‌ای بزن."})
    assert code == 500 and json.loads(out) == {"error": "synthesis failed"}


# ------------------------------------------------------------------------------------------------ ElevenLabs shape
def test_eleven_shape(start):
    ask = start(api_key="k1")
    body = {"text": TEXT, "model_id": "eleven_multilingual_v2", "voice_settings": {"stability": 0.5, "speed": 1.1, "style": 0.3}}
    assert ask("POST", "/v1/text-to-speech/mana?output_format=pcm_24000", body)[0] == 401
    ask.headers = {"xi-api-key": "k1"}
    code, headers, pcm = ask("POST", "/v1/text-to-speech/mana?output_format=pcm_16000", body)
    assert code == 200 and headers["Content-Type"] == "application/octet-stream"
    code, _, streamed = ask("POST", "/v1/text-to-speech/mana/stream?output_format=pcm_16000", body)
    assert code == 200 and np.array_equal(np.frombuffer(pcm, "<i2"), np.frombuffer(streamed, "<i2"))
    code, _, out = ask("POST", "/v1/text-to-speech/nobody?output_format=pcm_24000", body)
    assert code == 404 and json.loads(out)["detail"]["status"] == "voice_not_found"
    assert ask("POST", "/v1/text-to-speech/mana?output_format=ulaw_8000", body)[0] == 400
    assert ask("GET", "/health")[0] == 200                            # needs no key
    code, _, out = ask("GET", "/v1/voices", Authorization="Bearer k1")
    assert code == 200 and isinstance(json.loads(out)["voices"], list)


@pytest.mark.skipif(not ffmpeg(), reason="ffmpeg is not installed")
def test_eleven_default_is_mp3(start):
    code, headers, out = start()("POST", "/v1/text-to-speech/mana", {"text": TEXT})
    assert code == 200 and headers["Content-Type"] == "audio/mpeg" and (out[:3] == b"ID3" or out[0] == 0xFF)


# ------------------------------------------------------------------------------------------------ the rest
def test_analyze_and_voices(start):
    ask = start()
    code, _, out = ask("POST", "/analyze", {"text": TEXT, "nbest": 2})
    d = json.loads(out)
    assert code == 200 and d["notation"].startswith("?al'i ") and d["sentences"][0]["words"][2]["candidates"]
    d = json.loads(ask("GET", "/voices")[2])
    status = {v["id"]: v["licence_status"] for v in d["voices"]}
    assert status["mana"] == status["reza_ibrahim"] == "clean" and status["parisa"] == "needs-confirmation"
    assert not status.keys() & {"amir", "ganji", "magnoliasis", "voa_man"}


def test_feedback(start, tmp_path):
    case = {"text": "او در کشتی برنده شد.", "word": "کشتی", "reading": "koSti"}
    ask = start()
    code, _, out = ask("POST", "/feedback", case)
    assert code == 200 and json.loads(out)["accepted"] is False
    assert (tmp_path / "corrections" / "cases.jsonl").exists()
    assert ask("POST", "/feedback", {**case, "accept": True})[0] == 403
    assert ask("POST", "/feedback", {**case, "reading": "کشتی"})[0] == 400
    assert ask("POST", "/feedback", {"text": TEXT})[0] == 400


def test_scoped_corrections_count_only_when_named(start, tmp_path, caplog):
    (tmp_path / "corrections").mkdir()
    (tmp_path / "corrections" / "overrides.jsonl").write_text(
        '{"word": "بهرادپور", "reading": "behrodpor", "scope": "project:one"}\n{"word": "بهرادپور", "reading": "bohradpur", "scope": "doc:42"}\n', "utf-8")
    ask = start()
    say = lambda **more: json.loads(ask("POST", "/analyze", {"text": "بهرادپور آمد.", **more})[2])["notation"].split()[0].replace("'", "")
    plain = say()
    assert plain not in ("behrodpor", "bohradpur") and say(scope="project:other") == plain
    assert say(scope="project:one") == "behrodpor" and say(scope=["project:one", "doc:42"]) == "bohradpur" and say() == plain
    assert "doc:42 (1), project:one (1)" in caplog.text and "بهرادپور" not in caplog.text
    assert ask("POST", "/synthesize", {"text": TEXT, "scope": "doc:42"})[0] == 200
    for bad in ("one", "user", "project:", 5, [5], {"a": 1}):
        assert ask("POST", "/synthesize", {"text": TEXT, "scope": bad})[0] == 400, bad


def test_feedback_for_one_scope(start):
    ask = start(accept_feedback=True)
    case = {"text": "بهرادپور آمد.", "word": "بهرادپور", "reading": "behrodpor"}
    say = lambda **more: json.loads(ask("POST", "/analyze", {"text": case["text"], **more})[2])["notation"].split()[0].replace("'", "")
    plain = say()
    d = json.loads(ask("POST", "/feedback", {**case, "scope": "project:one", "accept": True})[2])
    assert d["accepted"] and d["override"]["scope"] == "project:one"
    assert say(scope="project:one") == "behrodpor" and say() == plain != "behrodpor"
    assert json.loads(ask("POST", "/feedback", {**case, "scope": "project:one"})[2])["layer"] == "none"
    assert json.loads(ask("POST", "/feedback", case)[2])["layer"] != "none"
    for bad in ("one", ["project:one"], 5):
        assert ask("POST", "/feedback", {**case, "scope": bad})[0] == 400, bad


def test_feedback_hears_a_glide(start):
    ask = start(accept_feedback=True)
    case = {"text": "زرلیو آمد.", "word": "زرلیو", "scope": "project:demo", "accept": True}
    say = lambda: json.loads(ask("POST", "/analyze", {"text": case["text"], "scope": case["scope"]})[2])["notation"].split()[0].replace("'", "")
    guessed = say()                                     # nobody lists the word: which short vowels it gets is the guesser's business
    assert guessed.endswith("liyo")
    reading = case["reading"] = guessed.replace("iyo", "io")
    d = json.loads(ask("POST", "/feedback", case)[2])
    assert d["accepted"] and d["layer"] != "none" and say() == reading
    d = json.loads(ask("POST", "/feedback", case)[2])
    assert not d["accepted"] and d["layer"] == "none" and d["said"] == reading


def test_scopes_of_the_whole_server(monkeypatch):
    monkeypatch.setenv("PVE_SCOPES", "project:one, doc:42")
    assert Config.from_env().scopes == ("project:one", "doc:42")
    assert Config.from_env(scopes=("project:two",)).scopes == ("project:two",)


def test_credits_name_data_and_voices(start):
    ask = start(api_key="k")
    assert ask("GET", "/credits")[0] == 401
    d = json.loads(ask("GET", "/credits", **{"xi-api-key": "k"})[2])
    assert any("wiktionary.org" in x for x in d["notices"]) and any("geonames.org" in x for x in d["notices"])
    assert {"wiktionary.tsv", "scorers.npz", "structure/"} <= {f["file"] for f in d["data"]} and "dehkhoda.tsv" not in {f["file"] for f in d["data"]}
    assert {v["id"] for v in d["voices"]} >= {"mana", "reza_ibrahim"}


def test_an_accepted_correction_is_obeyed(start):
    ask = start(accept_feedback=True)
    say = lambda: json.loads(ask("POST", "/analyze", {"text": "بهرادپور آمد."})[2])["notation"].split()[0].replace("'", "")
    assert say() != "behrodpor"
    d = json.loads(ask("POST", "/feedback", {"text": "بهرادپور آمد.", "word": "بهرادپور", "reading": "behrodpor", "accept": True})[2])
    assert d["accepted"] and say() == "behrodpor"


def test_cloning_needs_a_key_and_consent(start):
    clip = base64.b64encode(b"RIFFxxxx").decode()
    assert start()("POST", "/voices", {"name": "x", "audio_base64": clip})[0] == 403
    ask = start(api_key="k")
    ask.headers = {"xi-api-key": "k"}
    code, _, out = ask("POST", "/voices", {"name": "x", "audio_base64": clip})
    assert code == 403 and "consent" in json.loads(out)["error"]
    form = b'--B\r\nContent-Disposition: form-data; name="name"\r\n\r\nx\r\n--B\r\nContent-Disposition: form-data; name="files"; filename="a.wav"\r\n\r\nRIFF\r\n\x00\r\n--B--\r\n'
    code, _, out = ask("POST", "/v1/voices/add", form, **{"Content-Type": "multipart/form-data; boundary=B"})
    assert code == 403 and json.loads(out)["detail"]["status"] == "consent_required"
    assert ask("DELETE", "/v1/voices/mana")[0] == 404                 # only cloned voices can be deleted
