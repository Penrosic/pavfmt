from types import SimpleNamespace

import numpy as np
from scipy import signal

from pavfmt import sound

RATE = 48000


def both(x):
    return np.stack([x, x], 1).astype(np.float32)


def job(x, words=()):
    spoken = [SimpleNamespace(kind="word", start=a, end=b) for a, b in words]
    return SimpleNamespace(audio=both(x), of=lambda *kinds: spoken if "word" in kinds else [])


def whoosh(rng, seconds=0.5):
    p = np.linspace(0, 1, int(seconds * RATE))
    noise = signal.sosfilt(signal.butter(2, [600, 6000], "band", fs=RATE, output="sos"), rng.standard_normal(len(p)))
    return noise * np.sin(np.pi * p) ** 3


def test_loudness_of_the_standard_tone():
    tone = 0.1 * np.sin(2 * np.pi * 997 * np.arange(5 * RATE) / RATE)
    facts = sound.loudness(both(tone))
    assert abs(facts["lufs"] + 20) < 0.1 and abs(facts["peak"] + 20) < 0.1


def test_silence_and_fades():
    rng = np.random.default_rng(0)
    x = 0.2 * rng.standard_normal(10 * RATE)
    x[: 2 * RATE] *= np.linspace(0, 1, 2 * RATE)
    x[7 * RATE : 9 * RATE] *= np.linspace(1, 0, 2 * RATE)
    x[9 * RATE :] = 0
    level = sound.levels(both(x))
    ((a, b),) = [s for s in sound.silences(level) if s[1] - s[0] > 500]
    assert abs(a - 9000) < 30 and b == 10000
    found = {kind: (a, b) for kind, a, b in sound.fades(level)}
    assert abs(found["fade_in"][1] - 2000) < 500 and abs(found["fade_out"][0] - 7000) < 500


def test_the_same_whoosh_used_often_is_heard_every_time():
    rng = np.random.default_rng(2)
    x = 0.002 * rng.standard_normal(16 * RATE)
    one, starts = 0.4 * whoosh(rng), [1.0, 3.3, 5.1, 7.7, 9.6, 12.4]
    for at in starts:
        x[int(at * RATE) : int(at * RATE) + len(one)] += one
    found = sound.find_effects(job(x), both(x))
    assert [f["shape"] for f in found] == ["whoosh"] * 6
    assert max(abs(f["peak"] - 1000 * at - 250) for f, at in zip(found, starts)) < 40


def test_a_click_is_timed_to_the_millisecond():
    rng = np.random.default_rng(3)
    x = 0.001 * rng.standard_normal(6 * RATE)
    n = np.arange(int(0.02 * RATE))
    x[3 * RATE : 3 * RATE + len(n)] += 0.5 * rng.standard_normal(len(n)) * np.exp(-n / 200)
    (one,) = sound.find_effects(job(x), both(x))
    assert one["shape"] == "click" and abs(one["start"] - 3000) <= 3


def music_with_voice(quiet_from, quiet_to, talk):
    t = np.arange(16 * RATE) / RATE
    bass = 0.3 * np.sin(2 * np.pi * 55 * t) * np.exp(-(t % 0.5) * 3)
    bass[int(quiet_from * RATE) : int(quiet_to * RATE)] *= 10 ** (-12 / 20)
    events = {
        "word": [SimpleNamespace(start=a, end=a + 400) for a in range(talk[0], talk[1], 450)],
        "beat": [SimpleNamespace(start=500 * i) for i in range(32)],
        "music": [SimpleNamespace(start=0, end=16000)],
    }
    return sound.ducks(SimpleNamespace(of=lambda kind: events[kind]), bass)


def test_a_duck_follows_the_voice():
    ((start, end, depth),) = music_with_voice(5, 9, (5100, 8800))
    assert abs(start - 5000) < 300 and abs(end - 9000) < 300 and abs(depth - 12) < 2


def test_a_quiet_opening_under_a_long_voice_is_no_duck():
    assert music_with_voice(0, 12, (100, 11800)) == []
