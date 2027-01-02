"""What music.py and sound.py share: levels, spectra and names for sounds."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from . import models
from .media import room

RATE = 48000
CED = ("mispeech/ced-small", "06bb40c5ec089e96867ebc5246be02441f4a71e4")


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of every stretch where `mask` is true."""
    edge = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edge == 1).tolist(), np.flatnonzero(edge == -1).tolist()))


def bridged(mask: np.ndarray, gap: int) -> np.ndarray:
    """`mask` with every break of up to `gap` steps between two true stretches filled."""
    out = mask.copy()
    for (_, a), (b, _) in pairwise(runs(mask)):
        if b - a <= gap:
            out[a:b] = True
    return out


def db(power: np.ndarray | float) -> np.ndarray:
    return 10 * np.log10(np.maximum(power, 1e-12))


def levels(sound: np.ndarray, ms: int = 10) -> np.ndarray:
    """RMS level in dBFS per `ms`, over all channels."""
    step, minute = RATE * ms // 1000, 60_000 // ms
    power = np.zeros(len(sound) // step)
    for i in range(0, len(power), minute):
        part = sound[i * step : min(i + minute, len(power)) * step]
        power[i : i + minute] = np.square(part, dtype=np.float64).reshape(len(part) // step, -1).mean(1)
    return db(power)


# ---- the neighbours of every value, with cv2 because importing scipy.ndimage costs seconds on every run


def highest_near(rows: np.ndarray, count: int, axis: int = 0, before: int | None = None) -> np.ndarray:
    """The highest of the `count` values around each one, `before` of them ahead of it (half). The ends are mirrored."""
    at = count // 2 if before is None else before
    reach, at = (np.ones((1, count), np.uint8), (at, 0)) if axis else (np.ones((count, 1), np.uint8), (0, at))
    return cv2.dilate(rows.reshape(len(rows), -1), reach, anchor=at, borderType=cv2.BORDER_REFLECT).reshape(rows.shape)


def mean_near(rows: np.ndarray, count: int, border: int = cv2.BORDER_REFLECT) -> np.ndarray:
    """The mean of the `count` values around each one, down the rows."""
    return cv2.blur(rows.reshape(len(rows), -1), (1, count), borderType=border).reshape(rows.shape)


def rank_near(line: np.ndarray, rank: int, count: int, mode: str = "symmetric", every: int = 1) -> np.ndarray:
    """For every step, or one in `every`: the value at place `rank` when the `count` around it are put in order."""
    around = np.lib.stride_tricks.sliding_window_view(np.pad(line, (count // 2, (count - 1) // 2), mode), count)[::every]
    return np.partition(around, rank, axis=1)[:, rank]


# ---- filters, written out because importing scipy.signal costs seconds on every run


def filtered(sound: np.ndarray, answer, rate: int = RATE, mirrored: bool = False) -> np.ndarray:
    """Mono sound through a filter given as `answer(Hz)`, half a minute at a time. `mirrored` keeps the ends calm for filters that look both ways."""
    margin, size = rate, 1 << 20
    while size // 2 >= len(sound) + 2 * margin:
        size //= 2
    gain = answer(np.fft.rfftfreq(size, 1 / rate))
    ends = {"mode": "reflect", "reflect_type": "odd"} if mirrored and len(sound) > 1 else {}
    padded = np.pad(sound, margin, **ends)
    out = np.empty(len(sound))
    for at in range(0, len(sound), size - 2 * margin):
        part = np.fft.irfft(np.fft.rfft(padded[at : at + size].astype(np.float64), size) * gain, size)
        kept = min(size - 2 * margin, len(sound) - at)
        out[at : at + kept] = part[margin : margin + kept]
    return out


def butterworth(low: float | None, high: float | None, order: int, rate: int = RATE, twice: bool = False):
    """A digital Butterworth band as `answer(Hz)`. `twice` runs it forwards and backwards: no delay, double the slope."""

    def answer(f: np.ndarray) -> np.ndarray:
        w = np.tan(np.pi * np.minimum(f / rate, 0.499999)) + 1e-12
        a, b = (np.tan(np.pi * e / rate) if e else None for e in (low, high))
        s = 1j * ((w * w - a * b) / (w * (b - a)) if a and b else w / b if b else -a / w)
        poles = np.exp(1j * np.pi * (2 * np.arange(1, order + 1) + order - 1) / (2 * order))
        through = 1 / np.prod(s[:, None] - poles, axis=1)
        return np.abs(through) ** 2 if twice else through

    return answer


def biquads(rows: np.ndarray, rate: int = RATE):
    """Second-order sections (b0 b1 b2 a0 a1 a2) as `answer(Hz)`."""

    def answer(f: np.ndarray) -> np.ndarray:
        z = np.exp(-2j * np.pi * f[:, None] / rate) ** np.arange(3)
        return np.prod([(z @ r[:3]) / (z @ r[3:]) for r in rows], axis=0)

    return answer


def resample(sound: np.ndarray, up: int, down: int) -> np.ndarray:
    """`up / down` times the rate, through a windowed sinc ten zero crossings long on each side."""
    widest = max(up, down)
    half = 10 * widest
    t = np.arange(-half, half + 1)
    sinc = np.sinc(t / widest) * np.kaiser(2 * half + 1, 5.0)
    sinc = np.append(sinc * up / sinc.sum(), np.zeros(up))
    reach = half // up + 1
    padded = np.pad(sound, (reach, reach + down))
    out = np.empty(-(-len(sound) * up // down), sound.dtype)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1)
    for phase in range(min(up, len(out))):  # every `up`-th output sample uses the same taps
        first, left = divmod(phase * down, up)
        at = left - (np.arange(2 * reach + 1) - reach) * up + half
        taps = np.where((at >= 0) & (at <= 2 * half), sinc[np.clip(at, 0, 2 * half)], 0).astype(sound.dtype)
        count = len(out[phase::up])
        out[phase::up] = windows[first::down][:count] @ taps
    return out


def true_peak(sound: np.ndarray) -> float:
    """The highest level of one channel, between its samples too. Half a minute at a time: four times the samples of half an hour fill the memory."""
    size, more, found = 30 * RATE, 32, 0.0
    for at in range(0, len(sound), size):
        before = min(at, more)
        fine = resample(sound[at - before : at + size + more], 4, 1)[4 * before :][: 4 * size]
        found = max(found, float(np.abs(fine).max()))
    return found


def peaks(line: np.ndarray, least: float, apart: int) -> np.ndarray:
    """Places of the peaks of at least `least`. Of two closer than `apart` the taller stays."""
    at = np.flatnonzero((line[1:-1] > line[:-2]) & (line[1:-1] >= line[2:]) & (line[1:-1] >= least)) + 1
    keep = np.ones(len(at), bool)
    for i in np.argsort(line[at], kind="stable")[::-1]:
        if keep[i]:
            keep[np.abs(at - at[i]) < apart] = False
            keep[i] = True
    return at[keep]


def mel_bank(rate: int, size: int, bands: int, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    """Triangular bands, equal steps in mel, and their centres in Hz."""
    edges = 700 * (10 ** (np.linspace(*(2595 * np.log10(1 + np.array([low, high]) / 700)), bands + 2) / 2595) - 1)
    f = np.fft.rfftfreq(size, 1 / rate)
    a, b, c = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    return np.maximum(0, np.minimum((f - a) / (b - a), (c - f) / (c - b))).astype(np.float32), edges[1:-1]


def mel(mono: np.ndarray, size: int = 1024, hop: int = 240, bands: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Power per band, 40 Hz to 16 kHz. Row i is centred on sample i * hop."""
    bank, centres = mel_bank(RATE, size, bands, 40, 16000)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(mono, size // 2), size)[::hop]
    window = np.hanning(size).astype(np.float32)
    scale = 1 / np.square(window).sum()
    parts = [np.square(np.abs(np.fft.rfft(frames[i : i + 1024] * window))) @ bank.T * scale for i in range(0, len(frames), 1024)]
    return np.concatenate(parts).astype(np.float32), centres


@cache
def _tagger():
    repo, revision = CED
    names = json.loads(models.fetch(repo, "config.json", revision).read_text(encoding="utf-8"))["id2label"]
    return models.session(models.fetch(repo, "model.onnx", revision), 4), [names[str(i)] for i in range(len(names))]


def names() -> list[str]:
    return _tagger()[1]


def name_sounds(clips: list[np.ndarray]) -> np.ndarray:
    """Scores 0 to 1 of the 527 AudioSet names, for mono 16 kHz clips of one length."""
    run = _tagger()[0].run
    return np.concatenate([run(None, {"waveform": np.stack(clips[i : i + 8]).astype(np.float32)})[0] for i in range(0, len(clips), 8)])


def over_time(job) -> tuple[np.ndarray, np.ndarray]:
    """Start in seconds and the scores of every sound name, for 3 s of sound from every second on, or every third in long videos. For `job.once`."""
    sound, size = job.mono16, 3 * 16000
    total = len(sound) / 16000
    starts = np.arange(0, max(total - 3, 0) + 0.99, 1 if total < 120 else 3)
    clips = [sound[int(a * 16000) :][:size] for a in starts]
    return starts, name_sounds([c if len(c) == size else np.pad(c, (0, size - len(c))) for c in clips])  # not copied: hours of sound would be there twice


# ---- the voice on its own

SIZE, HOP = 1536, 768  # windows of 32 ms, every 16 ms


def voice(job) -> np.ndarray:
    """The voice in the whole sound, for `job.once`: music and effects are both heard without it."""
    return voice_alone(job.audio, job.of("word"))


def voice_alone(sound: np.ndarray, words: list) -> np.ndarray:
    """An estimate of the voice in all channels added, sample for sample, zero away from the words."""
    out = room((len(sound),), np.float32)
    parts: list[list[int]] = []
    for w in sorted(words, key=lambda w: w.start):  # half a second to settle, and no more than 12 s in one go
        a, b = max(0, int(w.start * 48) - RATE // 2), min(len(sound), int(w.end * 48) + RATE // 4)
        if parts and a < parts[-1][1] and b - parts[-1][0] < 12 * RATE:
            parts[-1][1] = max(b, parts[-1][1])
        else:
            parts.append([a, b])
    if not parts:
        return out
    run = models.session(Path(__file__).parent / "weights" / "voice.onnx", 1)
    with ThreadPoolExecutor(4) as pool:
        for (a, b), voice in zip(parts, pool.map(lambda p: _enhance(run, sound[p[0] : p[1]].reshape(p[1] - p[0], -1).mean(1)), parts)):
            fade = np.minimum(1, np.arange(b - a) / (RATE // 4))  # over the start-up of this part, and out of the one before
            out[a:b] = out[a:b] * (1 - fade) + voice * fade
    return out


def _enhance(run, mono: np.ndarray) -> np.ndarray:
    """The voice in mono sound. The model hears it at 16 kHz and says what of each band is voice: that share is taken of the same windows at 48 kHz.
    Above 8 kHz it is the share from 6 to 8."""

    def spectra(sound: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
        window = np.sqrt(np.hanning(size + 1)[:-1]).astype(np.float32)
        return np.fft.rfft(np.lib.stride_tricks.sliding_window_view(np.pad(sound, (size // 2, size)), size)[:: size // 2] * window, axis=1), window

    low, _ = spectra(resample(mono, 1, 3), SIZE // 3)
    kept = run.run(None, {"spec": np.stack([low.real, low.imag], -1).transpose(1, 0, 2)[None].astype(np.float32)})[0][0]
    share = (kept[..., 0] + 1j * kept[..., 1]).T * low.conj() / (np.square(np.abs(low)) + 1e-9)
    share /= np.maximum(np.abs(share), 1)
    rows, window = spectra(mono, SIZE)
    count = min(len(rows), len(share))
    top = np.abs(share[:count, 190:250]).mean(1, keepdims=True)
    parts = np.fft.irfft(rows[:count] * np.concatenate([share[:count], np.repeat(top, rows.shape[1] - share.shape[1], 1)], 1), SIZE) * window
    out = np.zeros((count + 1, HOP), np.float32)
    out[:count] += parts[:, :HOP]
    out[1:] += parts[:, HOP:]
    return out.ravel()[HOP : HOP + len(mono)]
