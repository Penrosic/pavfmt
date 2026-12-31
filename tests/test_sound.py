from types import SimpleNamespace

import numpy as np

from pavfmt import hearing, sound

RATE = 48000


def both(x):
    return np.stack([x, x], 1).astype(np.float32)


def job(x, words=()):
    spoken = [SimpleNamespace(kind="word", start=a, end=b) for a, b in words]
    return SimpleNamespace(audio=both(x), of=lambda *kinds: spoken if "word" in kinds else [])


def whoosh(rng, seconds=0.5):
    p = np.linspace(0, 1, int(seconds * RATE))
    noise = hearing.filtered(rng.standard_normal(len(p)), hearing.butterworth(600, 6000, 2))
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


class Echo:
    """Stands in for the enhancer: gives back what it is given, four windows later."""

    def __init__(self):
        self.held = [np.zeros((1, 1, 481, 2), np.float32)] * 4

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map={"state_size": "8", "erb_norm_init": "0,0", "spec_norm_init": "0,0"})

    def run(self, _, given):
        self.held.append(given["spec"])
        return self.held.pop(0), given["state_in"]


def test_the_voice_estimate_stays_on_the_clock(monkeypatch):
    monkeypatch.setattr(hearing.models, "fetch", lambda *_: None)
    monkeypatch.setattr(hearing.models, "session", lambda *_: None)
    enhance = hearing._enhance
    monkeypatch.setattr(hearing, "_enhance", lambda _, part: enhance(Echo(), part))
    x = np.random.default_rng(5).standard_normal(6 * RATE).astype(np.float32)
    voice = hearing.voice_alone(x, [SimpleNamespace(start=2000, end=2400), SimpleNamespace(start=4000, end=4500)])
    for a, b in ((1.9, 2.5), (3.9, 4.6)):
        part = slice(int(a * RATE), int(b * RATE))
        assert np.abs(voice[part] - x[part]).max() < 1e-3
    assert not voice[: RATE].any() and not voice[int(5.5 * RATE) :].any()


def test_a_chime_under_a_voice_is_found(monkeypatch):
    rng, t = np.random.default_rng(6), np.arange(8 * RATE) / RATE
    voice = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 30)) * np.clip(np.sin(2 * np.pi * 2.5 * t), 0, 1) * 0.1
    chime = np.zeros(len(t))
    ring = np.arange(int(0.9 * RATE)) / RATE
    chime[4 * RATE : 4 * RATE + len(ring)] = 0.04 * sum(np.sin(2 * np.pi * f * ring) for f in (1050, 1575, 2100)) * np.exp(-3 * ring)
    monkeypatch.setattr(sound.hearing, "voice_alone", lambda *_: (0.9 * voice).astype(np.float32))
    words = [(400 * i, 400 * i + 200) for i in range(20)]
    x = voice + chime + 0.0005 * rng.standard_normal(len(t))
    sure = [f for f in sound.find_effects(job(x, words), both(x)) if f["sure"] >= sound.SURE]
    assert [f["shape"] for f in sure] == ["tone"] and abs(sure[0]["start"] - 4000) < 10


def test_a_track_that_starts_and_stops_hard_has_no_effects():
    tone = np.zeros(5 * RATE)
    tone[: 4 * RATE] = 0.2 * np.sin(2 * np.pi * 440 * np.arange(4 * RATE) / RATE)
    assert sound.find_effects(job(tone), both(tone)) == []


def test_a_steady_tone_is_told_from_noise():
    t = np.arange(4 * 16000) / 16000
    noise = np.random.default_rng(7).standard_normal(len(t))
    hum = sum(np.sin(2 * np.pi * 50 * k * t) / k for k in (1, 2, 3))
    assert sound.steady_pitch(np.sin(2 * np.pi * 440 * t) + 0.02 * noise) == 440
    assert sound.steady_pitch(hum) == 50
    assert sound.steady_pitch(noise) is None


def level(x):
    return 20 * np.log10(np.sqrt(np.mean(np.square(x))))


def test_filters_pass_what_they_should():
    t = np.arange(4 * RATE) / RATE
    inside, edge, outside = (np.sin(2 * np.pi * f * t) for f in (1000, 3000, 12000))
    band = hearing.butterworth(300, 3000, 4)
    middle = slice(RATE, 3 * RATE)
    assert abs(level(hearing.filtered(inside, band)[middle]) - level(inside)) < 0.05
    assert abs(level(hearing.filtered(edge, band)[middle]) - level(edge) + 3.01) < 0.05  # half the power at the edge
    assert level(hearing.filtered(outside, band)[middle]) < level(outside) - 45
    both_ways = hearing.filtered(inside, hearing.butterworth(300, 3000, 4, twice=True), mirrored=True)
    assert np.abs(both_ways - inside)[middle].max() < 0.01  # and no delay


def test_a_long_sound_is_filtered_without_seams():
    x = np.random.default_rng(8).standard_normal(45 * RATE)
    band = hearing.butterworth(100, 2000, 2)
    apart = np.concatenate([hearing.filtered(x[: 30 * RATE], band)[: 20 * RATE], hearing.filtered(x[15 * RATE :], band)[5 * RATE :]])
    assert np.abs(hearing.filtered(x, band) - apart).max() < 1e-6


def test_resampling_keeps_the_wave():
    n = np.arange(2 * RATE)
    for up, down in ((147, 320), (1, 4), (4, 1)):
        rate = RATE * up / down
        low = hearing.resample(np.sin(2 * np.pi * 1000 * n / RATE), up, down)
        assert len(low) == int(np.ceil(len(n) * up / down))
        inner = np.arange(int(0.1 * rate), int(1.9 * rate))
        assert np.abs(low[inner] - np.sin(2 * np.pi * 1000 * inner / rate)).max() < 3e-3  # the window's own ripple


def test_a_panned_chime_in_a_ducked_stereo_bed(monkeypatch):
    words = [SimpleNamespace(start=3000, end=5500)]
    beats = [SimpleNamespace(start=500 * i) for i in range(16)]
    events = {"word": words, "beat": beats, "music": [SimpleNamespace(start=0, end=8000)]}
    t = np.arange(8 * RATE) / RATE
    music = both(0.09 * np.sin(2 * np.pi * 111 * t) * np.exp(-4 * (t % 0.5)))
    music[:, 0] += 0.02 * np.sin(2 * np.pi * 440 * t)
    music[3 * RATE : 11 * RATE // 2] *= 0.3
    voice = np.sin(2 * np.pi * 187 * t) * 0.2 * ((t > 3) & (t < 5.5))
    x = music + both(voice)
    x[:, 1] += 0.013 * np.sin(2 * np.pi * 1650 * t) * np.exp(-6 * np.maximum(0, t - 4)) * (t >= 4)
    monkeypatch.setattr(hearing, "voice_alone", lambda *_: voice.astype(np.float32))
    found = sound.find_effects(SimpleNamespace(of=events.get), x)
    hits = [f for f in found if f["sure"] >= sound.SURE and 3000 < f["start"] < 5500]
    assert len(hits) == 1 and abs(hits[0]["start"] - 4000) < 30


def test_short_fade_over_a_drum_pattern():
    t = np.arange(8 * RATE) / RATE
    x = 0.2 * np.sin(2 * np.pi * 187 * t) * (0.3 + np.exp(-12 * (t % 0.5)))
    x *= np.clip((8 - t) / 0.9, 0, 1)
    assert any(k == "fade_out" and abs(a - 7100) < 500 for k, a, b in sound.fades(hearing.levels(x)))


def test_no_tagger_still_measures_levels_and_silence(monkeypatch):
    from pavfmt import models

    def missing(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(models, "hf_hub_download", missing)
    x = np.zeros(RATE * 4, np.float32)
    x[RATE:] = 0.1 * np.sin(2 * np.pi * 275 * np.arange(3 * RATE) / RATE)
    clip = job(x)
    clip.events, clip.warnings, clip.absent, clip.mono16 = [], [], [], x[::3]
    sound.run(clip)
    assert {"loudness", "silence"} <= {e.kind for e in clip.events}
    assert any("offline" in w for w in clip.warnings)


def test_duck_without_a_bass_line():
    t = np.arange(9 * RATE) / RATE
    music = 0.1 * np.sin(2 * np.pi * 733 * t) * np.where((t > 2) & (t < 5), 0.3, 1)
    x = np.stack([music, music * 0.4], 1)
    x += (0.2 * np.sin(2 * np.pi * 170 * t) * ((t > 2.1) & (t < 4.8)))[:, None]
    events = {"word": [SimpleNamespace(start=2100, end=4800)], "music": [SimpleNamespace(start=0, end=9000)],
              "beat": [SimpleNamespace(start=i * 500) for i in range(18)]}
    found = sound.ducks(SimpleNamespace(of=events.get, audio=x), x.mean(1))
    assert len(found) == 1 and abs(found[0][0] - 2000) < 150 and abs(found[0][2] - 10.46) < 1
