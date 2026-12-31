"""What music.py and sound.py share: levels, spectra and names for sounds."""

from __future__ import annotations

import json
from functools import cache

import numpy as np

from . import models

RATE = 48000
CED = ("mispeech/ced-small", "06bb40c5ec089e96867ebc5246be02441f4a71e4")


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of every stretch where `mask` is true."""
    edge = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edge == 1).tolist(), np.flatnonzero(edge == -1).tolist()))


def db(power: np.ndarray | float) -> np.ndarray:
    return 10 * np.log10(np.maximum(power, 1e-12))


def levels(sound: np.ndarray, ms: int = 10) -> np.ndarray:
    """RMS level in dBFS per `ms`, over all channels."""
    step = RATE * ms // 1000
    count = len(sound) // step
    return db(np.square(sound[: count * step], dtype=np.float64).reshape(count, -1).mean(1))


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
