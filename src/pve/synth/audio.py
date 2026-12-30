"""Signal steps between a voice and a listener. Numpy only; every function is pure, so the same input gives the same bytes.

Loudness is set by a FIXED gain per voice, never per chunk: a chunk of a stream does not know how loud the next one
will be, and normalising each of them pumps audibly.
"""
from __future__ import annotations

import io
import shutil
import subprocess
import wave
from collections.abc import Iterable, Iterator
from functools import lru_cache
from math import gcd

import numpy as np

RATE = 24000                     # the engine's own format: float32, mono
CEILING = 10 ** (-1 / 20)        # -1 dBFS
FORMATS = {"wav": "audio/wav", "pcm": "application/octet-stream", "mp3": "audio/mpeg", "opus": "audio/ogg"}


# ------------------------------------------------------------------------------------------------ resample
@lru_cache(maxsize=16)
def _bank(up: int, down: int, zeros: int = 40) -> tuple[np.ndarray, int]:
    """Kaiser-windowed sinc for the ratio up/down as one row of taps per output phase."""
    cut = min(1.0, up / down) * 0.955
    half = int(np.ceil(zeros / min(1.0, up / down)))
    t = np.arange(-half + 1, half + 1)[None, :] - (np.arange(up)[:, None] / up)
    h = cut * np.sinc(cut * t) * np.i0(8.0 * np.sqrt(np.clip(1 - (t / half) ** 2, 0, 1))) / np.i0(8.0)
    return (h / h.sum(1, keepdims=True)).astype(np.float32), half


def resample(x: np.ndarray, rate: int, to: int, stretch: float = 1.0) -> np.ndarray:
    """`stretch` != 1 also moves the pitch by 1/stretch (the clip gets longer), for voices without pitch control."""
    up, down = to, rate
    if stretch != 1.0:
        up, down = round(to * stretch / 50), round(rate / 50)            # 50 Hz grid: under a cent of error
    g = gcd(up, down)
    up, down = up // g, down // g
    if up == down or not len(x):
        return x.astype(np.float32, copy=False)
    bank, half = _bank(up, down)
    n = len(x) * up // down
    pad = np.concatenate([np.zeros(half, np.float32), x.astype(np.float32, copy=False), np.zeros(half + 1, np.float32)])
    windows = np.lib.stride_tricks.sliding_window_view(pad, 2 * half)
    out = np.empty(n, np.float32)
    for phase in range(min(up, n)):                                      # outputs phase, phase+up, ... share their taps
        first = phase * down
        k = np.arange(phase, n, up)
        at = (k * down) // up
        out[k] = windows[at + 1] @ bank[first % up]
    return out


# ------------------------------------------------------------------------------------------------ level
def _response(freqs: np.ndarray, b: tuple[float, ...], a: tuple[float, ...], rate: int) -> np.ndarray:
    z = np.exp(-2j * np.pi * freqs / rate)
    return np.polyval(b[::-1], z) / np.polyval(a[::-1], z)


def loudness(x: np.ndarray, rate: int = RATE) -> float:
    """Integrated loudness in LUFS (ITU-R BS.1770-4: K-weighting, 400 ms blocks, both gates)."""
    if rate != 48000:
        x = resample(x, rate, 48000)
    n = len(x)
    if n < 4800:
        return -70.0
    f = np.fft.rfftfreq(n, 1 / 48000)
    shelf = _response(f, (1.53512485958697, -2.69169618940638, 1.19839281085285), (1.0, -1.69065929318241, 0.73248077421585), 48000)
    high = _response(f, (1.0, -2.0, 1.0), (1.0, -1.99004745483398, 0.99007225036621), 48000)
    y = np.fft.irfft(np.fft.rfft(x) * shelf * high, n) ** 2
    size, hop = min(19200, n), 4800
    c = np.concatenate([[0.0], np.cumsum(y)])
    starts = np.arange(0, n - size + 1, hop)
    power = (c[starts + size] - c[starts]) / size
    level = -0.691 + 10 * np.log10(power + 1e-12)
    keep = level > -70
    if not keep.any():
        return -70.0
    gate = -0.691 + 10 * np.log10(power[keep].mean()) - 10
    keep &= level > gate
    return float(-0.691 + 10 * np.log10(power[keep].mean()))


def tilt(x: np.ndarray, db: float, rate: int = RATE, corner: float = 2000.0) -> np.ndarray:
    """First-order high shelf: `db` at the top, nothing at the bottom. Brighter or softer voice."""
    if not db or not len(x):
        return x
    g, w = 10 ** (db / 20), np.tan(np.pi * corner / rate)
    n = 1 << int(np.ceil(np.log2(len(x) + 256)))
    h = _response(np.fft.rfftfreq(n, 1 / rate), ((g + w) / (1 + w), (w - g) / (1 + w)), (1.0, (w - 1) / (1 + w)), rate)
    return np.fft.irfft(np.fft.rfft(x, n) * h, n)[: len(x)].astype(np.float32)


def _sliding_max(x: np.ndarray, half: int) -> np.ndarray:
    size = 2 * half + 1
    n = len(x)
    pad = np.zeros(((n + 2 * half) // size + 1) * size, x.dtype)
    pad[half : half + n] = x
    blocks = pad.reshape(-1, size)
    left = np.maximum.accumulate(blocks, 1).ravel()
    right = np.maximum.accumulate(blocks[:, ::-1], 1)[:, ::-1].ravel()
    return np.maximum(right[:n], left[size - 1 : size - 1 + n])


def limit(x: np.ndarray, rate: int = RATE, ceiling: float = CEILING, look: float = 0.004) -> np.ndarray:
    """Peak limiter that sees `look` seconds ahead: the gain is down before the peak arrives."""
    level = np.abs(x)
    if not len(x) or level.max() <= ceiling:
        return x
    half = int(look * rate)
    gain = np.minimum(1.0, ceiling / np.maximum(_sliding_max(level, half), 1e-9))
    c = np.cumsum(np.concatenate([np.full(half + 1, gain[0]), gain, np.full(half, gain[-1])], dtype=np.float64))
    smooth = (c[2 * half + 1 :] - c[: -2 * half - 1]) / (2 * half + 1)
    return np.clip(x * smooth, -ceiling, ceiling).astype(np.float32)


def bounds(x: np.ndarray, rate: int = RATE, threshold_db: float = -50.0, keep: float = 0.02) -> tuple[int, int]:
    """First and last sample worth keeping: the silence a model puts around speech is cut, `keep` seconds stay."""
    h = max(1, int(0.005 * rate))
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    frames = max(1, len(x) // h)
    e = (c[h : frames * h + 1 : h] - c[: frames * h - h + 1 : h]) / h if len(x) >= h else np.zeros(1)
    loud = np.flatnonzero(e > 10 ** (threshold_db / 10))
    if not len(loud):
        return 0, len(x)
    k = int(keep * rate)
    return max(0, int(loud[0]) * h - k), min(len(x), int(loud[-1] + 1) * h + k)


def fade(x: np.ndarray, rate: int = RATE, seconds: float = 0.005) -> np.ndarray:
    n = min(int(seconds * rate), len(x) // 2)
    if n:
        w = np.linspace(0, 1, n, dtype=np.float32)
        x = x.copy()
        x[:n] *= w
        x[-n:] *= w[::-1]
    return x


def silence(seconds: float, rate: int = RATE) -> np.ndarray:
    return np.zeros(round(max(0.0, seconds) * rate), np.float32)


# ------------------------------------------------------------------------------------------------ formats
def pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def wav(x: np.ndarray | bytes, rate: int = RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(x if isinstance(x, bytes) else pcm16(x))
    return buf.getvalue()


def read_wav(data: bytes) -> tuple[np.ndarray, int]:
    """PCM WAV of 8 to 32 bits, or float; channels are averaged."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    at, form, body = 12, None, None
    while at + 8 <= len(data):
        tag, size = data[at : at + 4], int.from_bytes(data[at + 4 : at + 8], "little")
        chunk = data[at + 8 : at + 8 + size]
        if tag == b"fmt ":
            form = chunk
        elif tag == b"data":
            body = chunk
            break
        at += 8 + size + (size & 1)
    if form is None or body is None or len(form) < 16:
        raise ValueError("the WAV file has no audio")
    kind, channels, rate, bits = (int.from_bytes(form[a:b], "little") for a, b in ((0, 2), (2, 4), (4, 8), (14, 16)))
    if kind == 0xFFFE and len(form) >= 26:
        kind = int.from_bytes(form[24:26], "little")
    if not 1 <= channels <= 8 or not 4000 <= rate <= 192000:
        raise ValueError("the WAV file has an unusual header")
    width = bits // 8
    body = body[: len(body) - len(body) % (width * channels or 1)]
    if kind == 3 and bits == 32:
        x: np.ndarray = np.frombuffer(body, "<f4").astype(np.float32)
    elif kind == 1 and bits == 16:
        x = np.frombuffer(body, "<i2").astype(np.float32) / 32768
    elif kind == 1 and bits == 32:
        x = np.frombuffer(body, "<i4").astype(np.float32) / 2147483648
    elif kind == 1 and bits == 24:
        b = np.frombuffer(body, np.uint8).reshape(-1, 3).astype(np.int32)
        x = ((b[:, 0] << 8 | b[:, 1] << 16 | b[:, 2] << 24) >> 8).astype(np.float32) / 8388608
    elif kind == 1 and bits == 8:
        x = (np.frombuffer(body, np.uint8).astype(np.float32) - 128) / 128
    else:
        raise ValueError("this kind of WAV is not supported; convert it to 16-bit PCM")
    return np.nan_to_num(x.reshape(-1, channels).mean(1)), rate


def ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def decode(data: bytes, rate: int = RATE, seconds: float = 120.0) -> tuple[np.ndarray, int]:
    """Audio of any kind a person may upload. WAV is read here, the rest needs ffmpeg."""
    if data[:4] == b"RIFF":
        return read_wav(data)
    if not (exe := ffmpeg()):
        raise ValueError("only WAV can be read here: ffmpeg is not installed")
    run = subprocess.run([exe, "-v", "error", "-nostdin", "-protocol_whitelist", "pipe", "-i", "pipe:0", "-t", str(seconds), "-f", "f32le", "-ac", "1", "-ar", str(rate), "pipe:1"],
                         input=data, capture_output=True, timeout=60, check=False)
    if run.returncode or not run.stdout:
        raise ValueError("the file is not audio that ffmpeg can read")
    return np.frombuffer(run.stdout, "<f4").astype(np.float32), rate


_CODEC = {"mp3": ("-f", "mp3", "-c:a", "libmp3lame"), "opus": ("-f", "ogg", "-c:a", "libopus")}


def encode(x: np.ndarray, form: str = "wav", rate: int = RATE, bitrate: int = 0) -> bytes:
    return b"".join(encode_stream([x], form, rate, bitrate))


def encode_stream(chunks: Iterable[np.ndarray], form: str = "pcm", rate: int = RATE, bitrate: int = 0) -> Iterator[bytes]:
    """24 kHz float chunks -> bytes of the format at `rate`. pcm is sent chunk by chunk; wav is one block, because its
    header holds the length; mp3 and opus go through one ffmpeg process, so there is no gap at the joins."""
    if form not in FORMATS:
        raise ValueError(f"unknown audio format {form!r}; known: {', '.join(FORMATS)}")
    if form == "pcm":
        for x in chunks:
            if len(x):
                yield pcm16(resample(x, RATE, rate))
        return
    if form == "wav":
        xs = list(chunks)
        yield wav(resample(np.concatenate(xs) if xs else silence(0), RATE, rate), rate)
        return
    if not (exe := ffmpeg()):
        raise ValueError(f"{form} needs ffmpeg, which is not installed")
    yield from _pipe([exe, "-v", "error", "-nostdin", "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-i", "pipe:0", "-ar", str(48000 if form == "opus" else rate),
                      "-b:a", f"{bitrate or (48 if form == 'opus' else 96)}k", "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact",
                      "-flush_packets", "1", *_CODEC[form], "pipe:1"], chunks)


def _pipe(command: list[str], chunks: Iterable[np.ndarray]) -> Iterator[bytes]:
    import threading

    p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    sink, source = p.stdin, p.stdout
    assert sink is not None and isinstance(source, io.BufferedReader)
    failed: list[BaseException] = []

    def feed() -> None:
        try:
            for x in chunks:
                sink.write(pcm16(x))
                sink.flush()
        except BrokenPipeError:
            pass
        except BaseException as e:                                       # noqa: BLE001 - raised again below
            failed.append(e)
        finally:
            try:
                sink.close()
            except OSError:
                pass

    t = threading.Thread(target=feed, daemon=True)
    t.start()
    try:
        while data := source.read1(65536):
            yield data
        t.join()
        if failed:
            raise failed[0]
        if p.wait():
            raise RuntimeError("ffmpeg failed")
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


__all__ = ["CEILING", "FORMATS", "RATE", "bounds", "decode", "encode", "encode_stream", "fade", "ffmpeg", "limit", "loudness", "pcm16", "read_wav", "resample", "silence",
           "tilt", "wav"]
