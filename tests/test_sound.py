from types import SimpleNamespace

import numpy as np
import pytest

from pavfmt import hearing, sound
from pavfmt.core import Event

RATE = 48000


def both(x):
    return np.stack([x, x], 1).astype(np.float32)


def job(x, words=()):
    spoken = [SimpleNamespace(kind="word", start=a, end=b, data={}) for a, b in words]
    return SimpleNamespace(audio=both(x), of=lambda *kinds: spoken if "word" in kinds else [])


def effects(x, words=()):
    asked = job(x, words)
    return sound.find_effects(asked, both(x), sound.without_voice(both(x), hearing.voice_alone(both(x), asked.of("word"))))


def whoosh(rng, seconds=0.5):
    p = np.linspace(0, 1, int(seconds * RATE))
    noise = hearing.filtered(rng.standard_normal(len(p)), hearing.butterworth(600, 6000, 2))
    return noise * np.sin(np.pi * p) ** 3


def test_loudness_of_the_standard_tone():
    tone = 0.1 * np.sin(2 * np.pi * 997 * np.arange(5 * RATE) / RATE)
    facts = sound.loudness(both(tone))
    assert abs(facts["lufs"] + 20) < 0.1 and abs(facts["peak"] + 20) < 0.1


def test_loudness_is_the_same_when_long_sound_is_taken_in_parts(monkeypatch):
    rng = np.random.default_rng(3)
    song = (rng.standard_normal((40 * RATE, 2)) * np.repeat(rng.uniform(0.01, 0.3, 80), RATE // 2)[:, None]).astype(np.float32)
    whole, at_once = sound.loudness(song), []
    monkeypatch.setattr(sound, "PART", 4 * RATE, raising=False)
    work = hearing.filtered
    monkeypatch.setattr(hearing, "filtered", lambda x, answer: (at_once.append(len(x)), work(x, answer))[1])
    assert sound.loudness(song) == whole and {"peak", "lufs", "range"} <= set(whole)
    assert max(at_once) <= 6 * RATE  # a part and a second on each side


def test_the_loudest_moment_is_told_and_by_how_much():
    x = 0.05 * np.random.default_rng(20).standard_normal(12 * RATE)
    x[7 * RATE : 7 * RATE + RATE // 2] *= 4  # 12 dB
    x[3 * RATE : 3 * RATE + RATE // 2] *= 2
    facts = sound.loudness(both(x))
    start, end = facts["loudest"]
    assert 6950 <= start and end <= 7550 and abs(facts["loudest_lead"] - 6) < 0.7
    assert "loudest" not in sound.loudness(both(x[int(6.2 * RATE) : int(8.3 * RATE)]))  # nothing is a second away from its middle


def test_the_quiet_tail_of_a_fade_is_no_silence():
    fade = ("fade_out", 8000.0, 9800.0)
    assert sound.rests([(3000, 3400), (9770, 10000)], [fade], 10000) == [(3000, 3400)]
    assert sound.rests([(9000, 10000)], [("fade_out", 7000.0, 8980.0)], 10000) == [(9000, 10000)]  # the music is over and the video goes on
    assert sound.rests([(9770, 10000)], [], 10000) == [(9770, 10000)]


def test_silence_and_fades():
    rng = np.random.default_rng(0)
    x = 0.2 * rng.standard_normal(10 * RATE)
    x[: 2 * RATE] *= np.linspace(0, 1, 2 * RATE)
    x[7 * RATE : 9 * RATE] *= np.linspace(1, 0, 2 * RATE)
    x[9 * RATE :] = 0
    level = sound.levels(both(x))
    ((a, b),) = [s for s in sound.silences(level) if s[1] - s[0] > 500]
    assert abs(a - 9000) < 30 and b == 10000
    found = {kind: (a, b) for kind, a, b in sound.fades(level, job(x), None)}
    assert abs(found["fade_in"][1] - 2000) < 500 and abs(found["fade_out"][0] - 7000) < 500


def test_a_fade_is_looked_for_only_where_the_sound_ends(monkeypatch):
    rng, asked, found = np.random.default_rng(5), [], 0
    near = sound.rank_near
    monkeypatch.setattr(sound, "rank_near", lambda line, *more, **rest: (asked.append(len(line)), near(line, *more, **rest))[1])
    for _ in range(20):
        level = rng.normal(-20, rng.uniform(0.5, 3), 6000)
        length, end = rng.integers(60, 500), rng.integers(4000, 5500)
        level[end - length : end] += 20 * np.log10(np.linspace(1, 0.003, length))
        level[end:], level[end - 1000] = -90, 0
        whole, last = ([f for f in sound.level_fades(x) if f[0] == "fade_out"] for x in (level, level[2000:]))
        assert whole == [(kind, a + 20_000, b + 20_000, off) for kind, a, b, off in last]
        found += len(whole)
    assert found > 10 and max(asked) < 800


def test_every_song_has_its_own_fades_though_a_room_is_heard_between_them():
    x = 0.004 * np.random.default_rng(26).standard_normal(36 * RATE)
    first, second = song(), song()
    first[-3 * RATE :] *= np.linspace(1, 0, 3 * RATE)
    x[: 16 * RATE] += first
    x[20 * RATE :] += second  # this one stops at once
    songs = [Event("music", "music", a, b, data={"beats_per_bar": 4}) for a, b in ((0, 16000), (20000, 36000))]
    beats = [Event("music", "beat", e.start, e.start) for e in playing(36).of("beat")]
    events = SimpleNamespace(of=lambda kind: {"music": songs, "beat": beats}[kind])
    ((kind, start, end),) = sound.fades(sound.levels(both(x)), events, hearing.mel(x)[0])
    assert kind == "fade_out" and abs(start - 13000) < 500 and abs(end - 16000) < 500


def test_a_quiet_opening_that_ends_at_once_is_no_fade():
    x = song() + 0.02 * np.random.default_rng(3).standard_normal(16 * RATE)
    quiet = np.append(np.zeros(RATE), x)  # out of silence
    quiet[RATE : 5 * RATE] *= 10 ** (np.linspace(-26, -15, 4 * RATE) / 20)
    beats = [SimpleNamespace(start=1000 + 500 * i) for i in range(32)]
    events = {"word": [], "beat": beats, "music": [SimpleNamespace(start=1000, end=17000, data={"beats_per_bar": 4})]}
    told = lambda y: [f[0] for f in sound.fades(sound.levels(both(y)), SimpleNamespace(of=lambda kind: events[kind]), hearing.mel(y)[0])]
    assert told(quiet) == []
    rising = np.append(np.zeros(RATE), x)
    rising[RATE : 5 * RATE] *= np.linspace(0, 1, 4 * RATE)
    assert told(rising) == ["fade_in"]


def test_a_song_that_fades_before_a_last_sound_is_told():
    x = np.zeros(20 * RATE)
    x[: 16 * RATE] = song()
    x[13 * RATE : 16 * RATE] *= np.linspace(1, 0, 3 * RATE)
    ring = np.arange(RATE) / RATE
    x[18 * RATE : 19 * RATE] = 0.3 * np.sin(2 * np.pi * 900 * ring) * np.exp(-3 * ring)
    ((kind, start, end),) = [f for f in sound.fades(sound.levels(both(x)), playing(19), hearing.mel(x)[0]) if f[2] < 17000]
    assert kind == "fade_out" and abs(start - 13000) < 300 and abs(end - 16000) < 300


def test_a_sweep_that_climbs_to_its_end_is_a_riser_not_a_chime():
    p = np.linspace(0, 1, 2 * RATE)
    x = 0.0005 * np.random.default_rng(14).standard_normal(6 * RATE)
    x[2 * RATE : 4 * RATE] += 0.4 * np.sin(2 * np.pi * np.cumsum(180 * 8**p) / RATE) * p**2.2
    ((shape, start),) = [(f["shape"], f["start"]) for f in effects(x)]
    assert shape == "riser" and abs(start - 2300) < 150  # its first tenth is 44 dB under its end


@pytest.mark.parametrize("climb", (lambda p: p**2.2, lambda p: p**4, lambda p: 10 ** (3 * p - 3)))
def test_a_riser_that_music_covers_says_how_much_earlier_it_may_begin(monkeypatch, climb):
    x, loud = song(), climb(np.linspace(0, 1, 2 * RATE))
    x[6 * RATE : 8 * RATE] += 0.4 * hearing.filtered(np.random.default_rng(19).standard_normal(2 * RATE), hearing.butterworth(1500, None, 2)) * loud
    begins = 6000 + np.argmax(loud > 10**-1.8) / RATE * 1000  # 36 dB under its peak
    (one,) = [f for f in over_music(monkeypatch, x) if f["shape"] == "riser"]
    assert one["start"] > begins + 200 and one["start"] - one["earlier"] < begins


def test_the_same_whoosh_used_often_is_heard_every_time():
    rng = np.random.default_rng(2)
    x = 0.002 * rng.standard_normal(16 * RATE)
    one, starts = 0.4 * whoosh(rng), [1.0, 3.3, 5.1, 7.7, 9.6, 12.4]
    for at in starts:
        x[int(at * RATE) : int(at * RATE) + len(one)] += one
    found = effects(x)
    assert [f["shape"] for f in found] == ["whoosh"] * 6
    assert max(abs(f["peak"] - 1000 * at - 250) for f, at in zip(found, starts)) < 40


def test_a_click_is_timed_to_the_millisecond():
    rng = np.random.default_rng(3)
    x = 0.001 * rng.standard_normal(6 * RATE)
    n = np.arange(int(0.02 * RATE))
    x[3 * RATE : 3 * RATE + len(n)] += 0.5 * rng.standard_normal(len(n)) * np.exp(-n / 200)
    (one,) = effects(x)
    assert one["shape"] == "click" and abs(one["start"] - 3000) <= 3


def song(seconds=16):
    """One pluck on every beat, 120 a minute."""
    t = np.arange(seconds * RATE) / RATE
    hit = np.exp(-(t % 0.5) * 6)
    return 0.2 * hit * sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((55, 220, 660, 1980, 5940), 1))


def playing(seconds=16, talk=(0, 0)):
    events = {
        "word": [SimpleNamespace(start=a, end=a + 400, data={}) for a in range(talk[0], talk[1], 450)],
        "beat": [SimpleNamespace(start=500 * i) for i in range(2 * seconds)],
        "music": [SimpleNamespace(start=0, end=1000 * seconds, data={"beats_per_bar": 4})],
    }
    return SimpleNamespace(of=lambda kind: events[kind])


def turned_down(x, start, end, by=12):
    x[int(start * RATE) : int(end * RATE)] *= 10 ** (-by / 20)
    return x


def test_a_duck_is_timed_and_measured_through_an_effect():
    x = turned_down(song(), 5, 9)
    x[int(5.3 * RATE) : int(5.8 * RATE)] += 0.2 * whoosh(np.random.default_rng(1))
    ((start, end, depth),) = sound.ducks(playing(talk=(5100, 8800)), hearing.mel(x)[0])
    assert abs(start - 5000) < 100 and abs(end - 9000) < 100 and abs(depth - 12) < 1


def test_a_quiet_opening_under_a_long_voice_is_no_duck():
    assert sound.ducks(playing(talk=(100, 11800)), hearing.mel(turned_down(song(), 0, 12))[0]) == []


def test_a_softer_verse_that_is_sung_is_no_duck():
    asked = playing(talk=(5100, 8800))
    for word in asked.of("word"):
        word.data["sung"] = True
    assert sound.ducks(asked, hearing.mel(turned_down(song(), 5, 9, by=5))[0]) == []


def test_a_dip_is_told_when_nobody_speaks():
    ((start, end, depth),) = sound.ducks(playing(), hearing.mel(turned_down(song(), 6, 7.5))[0])
    assert abs(start - 6000) < 100 and abs(end - 7500) < 100 and abs(depth - 12) < 2


def test_players_who_rest_for_a_bar_are_no_dip():
    t = np.arange(16 * RATE) / RATE
    full, resting = song(), 0.2 * np.exp(-(t % 0.5) * 6) * np.sin(2 * np.pi * 5940 * t)
    part = slice(6 * RATE, 8 * RATE)
    full[part] = resting[part]
    assert sound.ducks(playing(), hearing.mel(full)[0]) == []


def test_music_that_is_hardly_ever_free_of_talk_has_no_ducks():
    events = playing(12)
    said = [SimpleNamespace(start=t, end=t + 250, data={}) for t in (*range(0, 4000, 300), *range(5700, 12000, 300))]
    beats = [SimpleNamespace(start=t) for t in np.arange(0, 12000, 60000 / 90)]
    job = SimpleNamespace(of=lambda kind: {"word": said, "beat": beats}.get(kind) or events.of(kind))
    assert sound.ducks(job, hearing.mel(song(12))[0]) == []


def test_a_bar_of_two_beats_does_not_hide_a_fade():
    x = song()
    x[13 * RATE :] *= np.linspace(1, 0, 3 * RATE)
    asked = playing()
    asked.of("music")[0].data["beats_per_bar"] = 2
    x[(np.arange(len(x)) // (RATE // 2) % 4) == 0] *= 0.3  # every fourth beat is softer
    ((kind, start, _),) = sound.fades(sound.levels(both(x)), asked, hearing.mel(x)[0])
    assert kind == "fade_out" and abs(start - 13000) < 300


def test_a_song_that_fades_under_an_effect_is_heard_from_where_it_starts():
    x = song()
    x[13 * RATE :] *= np.linspace(1, 0, 3 * RATE)
    ring = np.arange(RATE) / RATE
    x[int(12.7 * RATE) : int(13.7 * RATE)] += 0.3 * np.sin(2 * np.pi * 900 * ring) * np.exp(-3 * ring)
    ((kind, start, end),) = sound.fades(sound.levels(both(x)), playing(), hearing.mel(x)[0])
    assert kind == "fade_out" and abs(start - 13000) < 300 and abs(end - 16000) < 300


class Echo:
    """Stands in for the enhancer: takes everything for the voice."""

    def run(self, _, given):
        return [given["spec"]]


def test_the_voice_estimate_stays_on_the_clock(monkeypatch):
    monkeypatch.setattr(hearing.models, "session", lambda *_: Echo())
    x = np.random.default_rng(5).standard_normal(6 * RATE).astype(np.float32)
    voice = hearing.voice_alone(x, [SimpleNamespace(start=2000, end=2400), SimpleNamespace(start=4000, end=4500)])
    for a, b in ((1.9, 2.5), (3.9, 4.6)):
        part = slice(int(a * RATE), int(b * RATE))
        assert np.abs(voice[part] - x[part]).max() < 1e-3
    assert not voice[: RATE].any() and not voice[int(5.5 * RATE) :].any()


def test_the_model_for_the_voice_comes_with_the_package_and_leaves_a_tone_alone():
    t = np.arange(4 * RATE) / RATE
    tone = (0.1 * np.sin(2 * np.pi * 3000 * t)).astype(np.float32)
    voice = hearing.voice_alone(tone, [SimpleNamespace(start=1000, end=3000)])
    assert np.square(voice[RATE : 3 * RATE]).mean() < 0.1 * np.square(tone).mean()


def test_a_chime_under_a_voice_is_found(monkeypatch):
    rng, t = np.random.default_rng(6), np.arange(8 * RATE) / RATE
    voice = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 30)) * np.clip(np.sin(2 * np.pi * 2.5 * t), 0, 1) * 0.1
    chime = np.zeros(len(t))
    ring = np.arange(int(0.9 * RATE)) / RATE
    chime[4 * RATE : 4 * RATE + len(ring)] = 0.04 * sum(np.sin(2 * np.pi * f * ring) for f in (1050, 1575, 2100)) * np.exp(-3 * ring)
    monkeypatch.setattr(sound.hearing, "voice_alone", lambda *_: (0.9 * voice).astype(np.float32))
    words = [(400 * i, 400 * i + 200) for i in range(20)]
    x = voice + chime + 0.0005 * rng.standard_normal(len(t))
    sure = [f for f in effects(x, words) if f["sure"] >= sound.SURE]
    assert [f["shape"] for f in sure] == ["tone"] and abs(sure[0]["start"] - 4000) < 10


def over_music(monkeypatch, x, words=(), voice=None):
    """The sure effects in `x`, a song with something on top."""
    monkeypatch.setattr(sound.hearing, "voice_alone", lambda *_: np.zeros(len(x), np.float32) if voice is None else voice.astype(np.float32))
    events = playing(len(x) // RATE)
    said = [SimpleNamespace(start=a, end=b, data={}) for a, b in words]
    asked = SimpleNamespace(of=lambda kind: said if kind == "word" else events.of(kind))
    return [f for f in sound.find_effects(asked, both(x), sound.without_voice(both(x), hearing.voice_alone(both(x), said))) if f["sure"] >= sound.SURE]


def pop(seconds=0.11):
    t = np.arange(int(seconds * RATE)) / RATE
    return np.sin(2 * np.pi * np.cumsum(320 + 900 * t / seconds) / RATE) * np.exp(-t * 38)


def test_a_pop_that_fills_one_octave_is_heard_where_a_chord_rests(monkeypatch):
    rng, at = np.random.default_rng(3), int(10.7 * RATE)
    chord = hearing.filtered(rng.standard_normal(16 * RATE), hearing.butterworth(170, 420, 4))
    x = song() + 0.3 * chord * (np.arange(16 * RATE) // (2 * RATE) != 5)  # so the other bars are louder than this one
    x[at : at + len(pop())] += 0.18 * pop()
    assert [round(f["start"], -1) for f in over_music(monkeypatch, x)] == [10700]


def test_a_quiet_sound_under_a_voice_in_a_soft_part_is_heard_and_what_is_left_of_the_voice_is_not(monkeypatch):
    t = np.arange(16 * RATE) / RATE
    voice = 0.1 * sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 20)) * np.clip(np.sin(2 * np.pi * 2.5 * t), 0, 1) * (t > 8)
    words = [(400 * i, 400 * i + 200) for i in range(20, 40)]
    x, part = turned_down(song(), 8, 16, by=10) + voice, slice(10 * RATE, 10 * RATE + RATE // 5)
    left = np.zeros(len(t))
    left[part] = 0.6 * voice[part]
    assert over_music(monkeypatch, x, words, voice - left) == []
    for loud, heard in ((0.02, []), (0.08, [10000])):  # a soft one nobody can tell from a syllable
        noise, y = loud * np.random.default_rng(4).standard_normal(RATE // 5), x.copy()
        y[10 * RATE : 10 * RATE + len(noise)] += noise
        assert [round(f["start"], -2) for f in over_music(monkeypatch, y, words, voice)] == heard


def test_tones_that_change_every_moment_are_a_glitch_though_no_gap_parts_them():
    rng, step = np.random.default_rng(11), np.arange(int(0.022 * RATE)) / RATE
    x = 0.001 * rng.standard_normal(4 * RATE)
    grains = np.concatenate([np.sign(np.sin(2 * np.pi * f * step)) for f in (900, 3100, 500, 2300, 1300, 3700, 700, 2900, 400, 1900, 3300, 600)])
    x[2 * RATE : 2 * RATE + len(grains)] += 0.2 * grains
    assert [f["shape"] for f in effects(x)] == ["glitch"]


def test_faint_sounds_that_never_stop_are_the_place_and_a_clear_one_is_an_effect():
    rng = np.random.default_rng(15)
    x = 0.01 * rng.standard_normal(14 * RATE)
    for at in np.arange(0.5, 13.5, 0.8) + rng.uniform(0, 0.3, 17):  # somebody works in a kitchen
        part = slice(int(at * RATE), int(at * RATE) + RATE // 8)
        low = rng.uniform(300, 3000)
        x[part] += 0.04 * hearing.filtered(rng.standard_normal(RATE // 8), hearing.butterworth(low, 2 * low, 2)) * np.hanning(RATE // 8)
    assert [f for f in effects(x) if f["sure"] >= sound.SURE] == []
    x[7 * RATE : 7 * RATE + len(pop())] += 0.5 * pop()
    assert [round(f["start"], -2) for f in effects(x) if f["sure"] >= sound.SURE] == [7000]


def test_in_a_restless_place_only_what_rises_over_its_bustle_is_an_effect():
    rng, length = np.random.default_rng(27), 20
    x = 0.01 * rng.standard_normal(length * RATE)
    for at in np.sort(rng.uniform(0.3, length - 1, 200)):  # calls, steps and carts, loud and soft
        n, low = int(rng.uniform(0.1, 0.5) * RATE), rng.uniform(300, 2500)
        x[int(at * RATE) : int(at * RATE) + n] += rng.uniform(0.05, 0.4) * hearing.filtered(rng.standard_normal(n), hearing.butterworth(low, 2 * low, 2)) * np.hanning(n)
    told = lambda y: [round(f["start"], -2) for f in effects(y) if f["sure"] >= sound.SURE and not f["doubt"]]
    assert told(x) == []
    x[10 * RATE : 10 * RATE + len(pop())] += 3 * pop()
    assert told(x) == [10000]


def test_a_knock_in_a_restless_place_is_told_with_doubt_from_its_stroke_on():
    rng, length = np.random.default_rng(27), 20
    x = 0.01 * rng.standard_normal(length * RATE)
    for at in np.sort(rng.uniform(0.3, length - 1, 200)):
        n, low = int(rng.uniform(0.1, 0.5) * RATE), rng.uniform(300, 2500)
        x[int(at * RATE) : int(at * RATE) + n] += rng.uniform(0.05, 0.4) * hearing.filtered(rng.standard_normal(n), hearing.butterworth(low, 2 * low, 2)) * np.hanning(n)
    told = lambda y: [f for f in effects(y) if f["sure"] >= sound.SURE]
    before = [f["start"] for f in told(x)]
    knock = rng.standard_normal(RATE // 10) * np.exp(-np.arange(RATE // 10) / 900)
    x[10 * RATE : 10 * RATE + len(knock)] += 0.5 * knock
    (new,) = [f for f in told(x) if min((abs(f["start"] - b) for b in before), default=999) > 50]
    assert new["doubt"] and abs(new["start"] - 10000) <= 10 and new["end"] > new["start"]


@pytest.mark.parametrize(("row", "bands", "told"), [(200, 64, 1000), (200, 12, None), (4, 64, None)], ids=["a knock", "a call", "the sound sets in"])
def test_what_strikes_rises_in_many_bands_at_once(row, bands, told):
    power = np.full((400, 64), 1e-6, np.float32)
    power[row : row + 20, :bands] = 1e-3
    assert sound.struck(power, {"start": max(row * 5 - 100, 0), "end": row * 5 + 200}) == told


def test_a_motor_between_two_sentences_has_not_ended_when_it_gets_quieter(monkeypatch):
    rng = np.random.default_rng(30)
    x = 0.001 * rng.standard_normal(16 * RATE)
    motor = 0.1 * hearing.filtered(rng.standard_normal(3 * RATE), hearing.butterworth(600, 4000, 2))
    motor[int(1.5 * RATE) :] *= 0.35
    x[6 * RATE : 9 * RATE] += motor
    monkeypatch.setattr(sound.hearing, "voice_alone", lambda *_: np.zeros(len(x), np.float32))
    one = max((f for f in effects(x, [(2000, 5900), (9100, 13500)]) if f["sure"] >= sound.SURE), key=lambda f: f["end"] - f["start"])
    assert abs(one["start"] - 6000) < 60 and abs(one["end"] - 9000) < 60
    assert one["shape"] == "other" and one["steady"]  # air, but for three seconds on one level


def test_in_a_track_that_holds_only_a_voice_the_sounds_in_words_are_that_voice():
    words = [SimpleNamespace(start=a, end=a + 700) for a in (1000, 3000, 5000)]
    level = np.full(700, -85.0)
    for w in words:
        level[w.start // 10 : w.end // 10] = -20
    inside, beside, away = ({"start": a, "end": a + 80, "sure": 0.97} for a in (3200, 5800, 2300))
    assert sound.nothing_but_voice(level, words, [inside, beside])
    assert not sound.nothing_but_voice(level, words, [inside, away])  # somebody did put effects in
    assert not sound.nothing_but_voice(level, words, [inside, {"start": 5100, "end": 5600, "sure": 0.97}])  # longer than any syllable
    assert not sound.nothing_but_voice(np.maximum(level, -50), words, [inside])  # a room in which things happen
    assert not sound.nothing_but_voice(level, [], [away])


def test_one_unbroken_noise_is_one_sound():
    low, high = np.eye(64)[5] + 0.01, np.eye(64)[40] + 0.01
    piece = lambda a, b, bands, shape="glitch": {"start": a, "end": b, "peak": a + 10, "sure": 0.9, "over": 12.0, "shape": shape, "bands": bands, "level": 3.0}
    (one,) = sound.unbroken([piece(1000, 1220, low), piece(1230, 1600, low)])
    assert (one["start"], one["end"], one["shape"]) == (1000, 1600, "other")
    assert len(sound.unbroken([piece(1000, 1220, low), piece(1230, 1600, high)])) == 2
    assert len(sound.unbroken([piece(1000, 1220, low), piece(1500, 1600, low)])) == 2
    assert len(sound.unbroken([piece(1000, 1220, low, "riser"), piece(1230, 1600, low, "impact")])) == 2


def test_a_riser_rises():
    rng = np.random.default_rng(33)
    def name(line):
        x = 0.0005 * rng.standard_normal(4 * RATE + len(line))
        x[2 * RATE : 2 * RATE + len(line)] += hearing.filtered(rng.standard_normal(len(line)), hearing.butterworth(600, 3000, 2)) * line
        return max((f for f in effects(x) if f["sure"] >= sound.SURE), key=lambda f: f["end"] - f["start"])["shape"]
    p = np.linspace(0, 1, 2 * RATE)
    assert name(0.3 * p**2) == "riser"
    assert name(0.05 * 10 ** (0.8 * np.linspace(0, 1, 7 * RATE // 2))) == "riser"  # slowly, for 3.5 s: no steady noise
    assert name(0.1 + 0.03 * p) != "riser"  # its loudest moment is at the end, and that is all


def test_an_engine_behind_talk_is_a_stretch_of_its_own(monkeypatch):
    monkeypatch.setattr(hearing, "name_sounds", lambda parts: [np.zeros(len(hearing.names()))])
    rng = np.random.default_rng(32)
    rest = -50 + rng.normal(0, 1.5, 3030)
    rest[1000:1700] += 15
    for a in range(200, 2800, 60):  # what taking out the voice left behind, syllable by syllable
        rest[a : a + 40] = np.maximum(rest[a : a + 40], -30)
    words = [SimpleNamespace(start=10 * a, end=10 * a + 550) for a in range(200, 2800, 60)]
    asked = SimpleNamespace(of=lambda kind: words if kind == "word" else [], mono16=np.zeros(30 * 16000, np.float32))
    told = sound.ambience(asked, rest, [])
    assert [(a, b) for a, b, _ in told] == [(0, 10000), (10000, 17000), (17000, 30300)] and 13 < told[1][2]["step"] < 17
    assert len(sound.ambience(asked, rest, [{"start": 10100.0, "end": 16900.0, "sure": 0.9}])) == 2  # the engine is an effect already


def test_the_echo_of_a_clean_voice_is_no_background_that_comes_and_goes(monkeypatch):
    monkeypatch.setattr(sound.hearing, "name_sounds", lambda clips: np.zeros((len(clips), 527)))
    rest = -50 + np.random.default_rng(3).normal(0, 1, 2000)
    words = [SimpleNamespace(start=10.0 * a, end=10.0 * a + 700) for a in range(100, 900, 100)]
    for w in words:
        rest[int(w.start / 10) : int(w.end / 10) + 8] = -33
    asked = SimpleNamespace(of=lambda kind: words if kind == "word" else [], mono16=np.zeros(20 * 16000, np.float32))
    ((start, end, data),) = sound.ambience(asked, rest, [])
    assert (start, end) == (0, 20000) and abs(data["level"] + 50) < 2
    assert sound.ambience(asked, rest - 12, []) == []  # a room as quiet as that nobody hears
    rest[:] = -50 + 12 * (np.arange(2000) // 30 % 2)  # glass that keeps clattering is no steady noise
    assert sound.ambience(asked, rest, []) == []


def test_what_taking_out_a_voice_leaves_behind_is_no_background():
    rest = np.full(1000, -90.0)
    rest[100:900] = -58  # somebody talks nearly without a breath, and then the track is silent
    words = [SimpleNamespace(start=1000, end=5000), SimpleNamespace(start=5600, end=9000)]
    rest[510:550] = -90
    asked = SimpleNamespace(of=lambda kind: words if kind == "word" else [], mono16=np.zeros(10 * 16000, np.float32))
    assert sound.ambience(asked, rest, []) == []


def test_a_background_is_told_in_as_many_stretches_as_it_has_levels():
    rng = np.random.default_rng(31)
    level = -45 + rng.normal(0, 1.5, 3000)
    assert sound.levels_of(level) == [(0, 3000)]  # a room that hums
    level[800:1400] += 12  # an engine for 6 s
    level[2600:] += 20
    assert [(round(a, -2), round(b, -2)) for a, b in sound.levels_of(level)] == [(0, 800), (800, 1400), (1400, 2600), (2600, 3000)]
    level[1000:1200] = np.nan  # somebody speaks there
    assert len(sound.levels_of(level)) == 4
    bustle = -30 + 4 * np.sin(np.arange(3000) / 90) + rng.normal(0, 3, 3000)
    assert sound.levels_of(bustle) == [(0, 3000)]


def test_typing_is_no_restless_place():
    x = 0.0005 * np.random.default_rng(16).standard_normal(6 * RATE)
    n = np.arange(int(0.02 * RATE))
    for at in (2, 2.12, 2.21, 2.33, 2.46, 2.55, 2.7):
        x[int(at * RATE) : int(at * RATE) + len(n)] += 0.006 * np.random.default_rng(17).standard_normal(len(n)) * np.exp(-n / 200)
    assert len([f for f in effects(x) if f["sure"] >= sound.SURE]) == 7


def pads():
    """Chords that swell, without a beat."""
    t = np.arange(16 * RATE) / RATE
    parts = ((110, 0.3), (220, 0.7), (331, 1.1), (662, 0.5), (1320, 0.9), (2650, 0.4))
    return 0.1 * sum(np.sin(2 * np.pi * pitch * t + 2 * np.sin(2 * np.pi * swell * t)) for pitch, swell in parts)


def without_beats(talk=(0, 0)):
    events = playing(talk=talk)
    return SimpleNamespace(of=lambda kind: [] if kind == "beat" else events.of(kind))


@pytest.mark.parametrize("since, until, by, told", ((5, 9, 12, 1), (0, 4, 12, 0), (5, 9, 4, 0)))
def test_music_can_only_be_turned_down_after_it_was_heard_and_by_more_than_the_error(since, until, by, told):
    talk = (1000 * since + 100, 1000 * until - 200)
    assert len(sound.ducks(playing(16, talk=talk), hearing.mel(turned_down(song(), since, until, by=by))[0])) == told


def test_music_without_a_beat_has_ducks():
    ((start, end, depth),) = sound.ducks(without_beats((5100, 8800)), hearing.mel(turned_down(pads(), 5, 9))[0])
    assert abs(start - 5000) < 200 and abs(end - 9000) < 200 and abs(depth - 12) < 2


def test_a_drummer_who_keeps_no_time_makes_no_effects():
    rng, x = np.random.default_rng(18), pads()
    for at in np.arange(0.3, 15.4, 0.42) + rng.uniform(0, 0.25, 36):
        x[int(at * RATE) : int(at * RATE) + RATE // 4] += 0.1 * rng.standard_normal(RATE // 4) * np.exp(-np.arange(RATE // 4) / 4000)
    heard = sound.without_voice(both(x), np.zeros(len(x), np.float32))
    assert [f for f in sound.find_effects(without_beats(), both(x), heard) if f["sure"] >= sound.SURE] == []


@pytest.mark.parametrize("loud, said, told", ((0.25, True, [False]), (0.25, False, [False]), (0.08, True, [True]), (0.02, True, [])))
def test_a_sound_inside_a_word_is_told_by_how_far_it_stands_out(monkeypatch, loud, said, told):
    t = np.arange(16 * RATE) / RATE
    voice = 0.1 * sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 7)) * ((t > 6) & (t < 9))
    hiss = slice(int(7.4 * RATE), int(7.6 * RATE))
    x = song() + voice
    x[hiss] += loud * hearing.filtered(np.random.default_rng(21).standard_normal(RATE // 5), hearing.butterworth(4000, None, 2)) * np.hanning(RATE // 5)
    found = over_music(monkeypatch, x, ((6000, 9000),) if said else (), voice)
    assert [f["doubt"] for f in found if abs(f["peak"] - 7500) < 100] == told


@pytest.mark.parametrize("again", (False, True))
def test_a_boom_over_all_the_music_around_it_is_mentioned_and_the_first_of_many_is_not(again):
    rng = np.random.default_rng(22)
    power = hearing.mel(song())[0]
    boom = hearing.mel(np.pad(8 * hearing.filtered(rng.standard_normal(RATE // 2), hearing.butterworth(None, 200, 2)) * np.hanning(RATE // 2), (6 * RATE, 0)))[0]
    for late in (0, 400, 800) if again else (0,):
        power[1200 + late : 1300 + late] += boom[1200:1300]
    f = {"start": 6000.0, "end": 6500.0, "bands": boom[1200:1300].mean(0)}
    assert (sound.towers(power, f) > 2.5) != again


def test_a_name_needs_its_evidence_air_for_a_whoosh_and_pitch_for_a_tone():
    t, rng = np.arange(RATE // 2) / RATE, np.random.default_rng(23)
    swell, strike = np.hanning(len(t)), np.exp(-6 * t)
    air = hearing.filtered(rng.standard_normal(len(t)), hearing.butterworth(600, 3000, 2)) * swell
    call = sum(np.sin(2 * np.pi * k * (260 * t + 60 * t**2)) / k for k in range(1, 9)) * swell
    bell, clatter = np.sin(2 * np.pi * 900 * t) * strike, rng.standard_normal(len(t)) * strike

    def name(sound_):
        x = 0.0005 * rng.standard_normal(4 * RATE)
        x[2 * RATE : 2 * RATE + len(t)] += 0.3 * sound_ / np.abs(sound_).max()
        (one,) = effects(x)
        return one["shape"]

    assert [name(x) for x in (air, call, bell, clatter)] == ["whoosh", "other", "tone", "other"]


@pytest.mark.parametrize("down", (((3, 5), (5.5, 7), (7.6, 9), (9.6, 12)), ((0, 2), (2.6, 5), (5.5, 8), (8.6, 11))))  # the second: a voice from the first moment on, and nobody heard the music before it
def test_music_that_comes_back_in_every_pause_is_ducked_phrase_by_phrase(down):
    x, asked = song(), playing()
    for a, b in down:
        turned_down(x, a, b)
    said = [SimpleNamespace(start=1000 * a + 100, end=1000 * b - 100, data={}) for a, b in down]
    found = sound.ducks(SimpleNamespace(of=lambda kind: said if kind == "word" else asked.of(kind)), hearing.mel(x)[0])
    down = [(a, b) for a, b in down if a]
    assert len(found) == len(down)
    assert all(abs(a - 1000 * start) < 150 and abs(b - 1000 * end) < 150 for (a, b, _), (start, end) in zip(found, down))


def test_a_duck_that_holds_through_the_pauses_stays_one():
    asked = playing()
    said = [SimpleNamespace(start=1000 * a, end=1000 * b, data={}) for a, b in ((4.1, 5), (5.6, 7), (7.6, 9), (9.6, 10.9))]
    ((start, end, _),) = sound.ducks(SimpleNamespace(of=lambda kind: said if kind == "word" else asked.of(kind)), hearing.mel(turned_down(song(), 4, 11))[0])
    assert abs(start - 4000) < 150 and abs(end - 11000) < 150


def test_what_sounds_already_at_the_first_moment_is_doubted():
    bell = 0.3 * np.sin(2 * np.pi * 900 * np.arange(RATE) / RATE) * np.exp(-6 * np.arange(RATE) / RATE)
    x = 0.0005 * np.random.default_rng(25).standard_normal(5 * RATE)
    x[: RATE // 2] += bell[RATE // 4 : 3 * RATE // 4]  # it was struck before the video begins
    x[3 * RATE : 4 * RATE] += bell
    assert [f["doubt"] for f in effects(x) if f["sure"] >= sound.SURE] == [True, False]


def test_a_second_voice_over_the_first_is_no_effect(monkeypatch):
    t = np.arange(10 * RATE) / RATE
    first, second = (0.2 * sum(np.sin(2 * np.pi * pitch * k * t) / k for k in range(1, 25)) * np.clip(np.sin(2 * np.pi * beat * t), 0, 1) for pitch, beat in ((120, 2.5), (132, 3.1)))
    second *= 4 * (t > 5) * (t < 5.6)
    words = [(400 * i, 400 * i + 300) for i in range(25)]
    monkeypatch.setattr(sound.hearing, "voice_alone", lambda *_: first.astype(np.float32))  # which is all the enhancer gives back
    x = first + second + 0.0005 * np.random.default_rng(13).standard_normal(len(t))
    assert [f for f in effects(x, words) if f["sure"] >= sound.SURE] == []


def test_a_soft_sound_the_music_makes_all_along_is_no_effect(monkeypatch):
    names = ["Music", "Scary music", "Cymbal", "Speech", "Singing", "Rapping", "Laughter", "Whoosh"]
    monkeypatch.setattr(sound, "plain_names", lambda _: np.array([True] * 7 + [False]))
    monkeypatch.setattr(sound.hearing, "names", lambda: names)
    monkeypatch.setattr(sound.hearing, "name_sounds", lambda clips: np.array([[0.9, 0, 0.3, 0, 0, 0, 0, c.max()] for c in clips]))

    def heard(at_effect, **change):
        track = np.zeros(10 * 16000, np.float32)
        track[5 * 16000 : 5 * 16000 + 4000] = at_effect
        one = {"start": 5000, "end": 5250, "sure": 0.8, "music": True, "talk": 0, "hit": False, "shape": "whoosh"} | change
        sound.name_effects([one], track, [])
        return one["sure"] >= sound.SURE

    assert not heard(0) and heard(0.8) and heard(0, hit=True) and heard(0, sure=0.95)


@pytest.mark.parametrize("shape, heard, told", (
    ("whoosh", {"Whoosh": 0.09}, "whoosh"), ("whoosh", {"Typing": 0.1}, "other"), ("pop", {"Plop": 0.6}, "pop"), ("pop", {"Gunshot": 0.05}, "other"),
    ("impact", {}, "impact"), ("impact", {"Typing": 0.24}, "other"), ("impact", {"Boom": 0.3}, "impact"), ("click", {"Typing": 0.1}, "click"),
))  # fmt: skip
def test_a_shape_is_named_only_when_the_sound_names_bear_it_out(monkeypatch, shape, heard, told):
    names = ["Music", "Cymbal", "Scary music", "Speech", "Singing", "Rapping", "Laughter", "Whoosh", "Typing", "Plop", "Gunshot", "Boom"]
    monkeypatch.setattr(sound.hearing, "names", lambda: names)
    monkeypatch.setattr(sound.hearing, "name_sounds", lambda clips: np.array([[heard.get(n, 0) * (c.max() > 0) for n in names] for c in clips]))
    track = np.zeros(10 * 16000, np.float32)
    track[5 * 16000 :][:4000] = 1
    one = {"start": 5000, "end": 5250, "sure": 0.97, "music": False, "talk": 0, "hit": False, "shape": shape}
    sound.name_effects([one], track, [])
    assert one["shape"] == told and [name for name, _ in one["names"]] == list(heard) and "labels" not in one  # to be asked for, not to be told


def strokes(times, seconds=14, loud=0.3, seed=5):
    """Somebody hammers in a room that hums."""
    rng, n = np.random.default_rng(seed), RATE // 8
    x, one = 0.002 * rng.standard_normal(seconds * RATE), rng.standard_normal(n) * np.exp(-40 * np.arange(n) / RATE)
    for t in times:
        x[int(t * RATE) : int(t * RATE) + n] += loud * rng.uniform(0.8, 1.2) * one
    return x


def test_strokes_in_a_row_are_one_sound_with_its_times():
    when = [*np.arange(2, 5, 0.37), *np.arange(7, 11, 0.37)]
    x = strokes(when)
    x[int(5.9 * RATE) : int(5.9 * RATE) + len(pop())] += 0.5 * pop()  # something else in the break
    found = [f for f in effects(x) if f["sure"] >= sound.SURE]
    (row,) = (f for f in found if "times" in f)
    assert len(row["times"]) == len(when) and np.abs(np.array(row["times"]) / 1000 - when).max() < 0.02
    assert abs(row["start"] - 2000) < 20 and 0 < row["end"] - 1000 * when[-1] < 300
    assert [round(f["start"], -2) for f in found if "times" not in f] == [5900]


@pytest.mark.parametrize("x", (strokes(np.arange(2, 3.6, 0.37)), 0.05 * np.random.default_rng(8).standard_normal(14 * RATE)), ids=["five are no row yet", "rain"])
def test_what_is_no_row(x):
    assert [f for f in effects(x) if "times" in f] == []


def test_a_stroke_that_is_half_covered_is_found_where_the_beat_of_the_row_expects_it():
    power, when = np.full((2400, 64), 1e-7) * np.random.default_rng(6).uniform(0.5, 2, (2400, 64)), np.arange(100, 2100, 80)
    for n, t in enumerate(when):
        if n not in (11, 12, 13, 14):  # here the hammer rests
            power[t : t + 20, : 64 if n not in (4, 8, 18) else 40] += 1e-3 * np.geomspace(1, 1e-3, 20)[:, None]
    ((_, row),) = sound.rows_of(power, np.ones(2400, bool))
    assert np.abs(row - np.delete(when, (11, 12, 13, 14))).max() <= 3


def test_a_clock_ticks_in_a_row_and_knocks_now_and_then_do_not():
    rows = lambda when: [len(f["times"]) for f in effects(strokes(when)) if "times" in f]
    assert rows(np.arange(1, 13, 1.0)) == [12]
    assert rows((1, 2.3, 3.1, 5, 6.1, 8, 9.9, 10.6, 12.5)) == []


def test_what_sets_in_again_and_again_on_the_beat_is_a_drum_of_the_music():
    rng, power = np.random.default_rng(5), np.full((4800, 64), 1e-7)  # 24 s, a row every 5 ms
    power *= rng.uniform(0.5, 2, power.shape)
    kick, click = np.zeros(64), np.zeros(64)
    kick[:12], click[40:60] = 1e-3, 1e-4
    for i in range(40, 4800, 100):
        power[i : i + 30] += kick * rng.uniform(0.6, 1.6) * np.geomspace(1, 1e-3, 30)[:, None][: len(power) - i]
    for i in (460, 1310, 2290, 3070, 3390, 4460):  # the same click at six texts
        power[i : i + 6] += click
    beats = 200 + 500.0 * np.arange(48)
    assert sound.comes_back(power, [5.0 * 1540, 5.0 * 2290], beats) == [True, False]
    assert sound.comes_back(power, [5.0 * 1540], beats[:4]) == [False]  # music in which no beat is known
    blows = np.full((4800, 64), 1e-7) * rng.uniform(0.5, 2, power.shape)
    for i in np.cumsum(rng.integers(60, 200, 34)):  # somebody works to music
        blows[i : i + 30] += kick * np.geomspace(1, 1e-3, 30)[:, None]
    assert sound.comes_back(blows, [5.0 * int(np.argmax(blows.sum(1)))], beats) == [False]


@pytest.mark.parametrize("beside", (False, True))
def test_sounds_that_may_be_syllables_are_told_as_one_gap(monkeypatch, beside):
    x, t = 0.001 * np.random.default_rng(12).standard_normal(8 * RATE), np.arange(RATE // 10) / RATE
    for at in (2.2, 4.2):  # as a p on the microphone
        x[int(at * RATE) : int(at * RATE) + len(t)] += 0.3 * np.sin(2 * np.pi * 90 * t) * np.exp(-25 * t)
    events = [Event("voice", "word", a + 3000 * beside, a + 400 + 3000 * beside) for a in ((1000, 2000, 3000, 4000) if not beside else (2500, 3400))]
    made = SimpleNamespace(audio=both(x), mono16=np.zeros(8 * 16000), media=SimpleNamespace(duration_ms=8000), events=[], absent=[], warnings=[], once=lambda f: {} if f is sound.ahead else np.zeros(len(x), np.float32))
    made.of = lambda *kinds: [e for e in events if e.kind in kinds]
    for name in ("name_effects", "ambience", "overheard"):
        monkeypatch.setattr(sound, name, lambda *_: [])
    sound.run(made)
    gaps = [(round(e.start, -2), round(e.end, -2), e.data["what"]) for e in made.events if e.kind == "gap"]
    assert gaps == ([] if beside else [(2200, gaps[0][1], "2 short sounds under the words: effects or syllables, not told")])


@pytest.mark.parametrize(("words", "song", "told"), ((8, 0, "the words"), (1, 6000, "the music"), (8, 6000, "the words and the music"), (1, 0, None)))
def test_under_much_talk_or_music_no_sound_effects_found_is_a_gap_and_not_a_fact(monkeypatch, words, song, told):
    spoken = [Event("voice", "word", 900 * i + 300, 900 * i + 700) for i in range(words)] + [Event("music", "music", 0, song, data={})] * (song > 0)
    made = SimpleNamespace(audio=both(0.001 * np.random.default_rng(12).standard_normal(8 * RATE)), mono16=np.zeros(8 * 16000), media=SimpleNamespace(duration_ms=8000), events=[], absent=[], warnings=[], once=lambda f: {} if f is sound.ahead else np.zeros(8 * RATE, np.float32))
    made.of = lambda *kinds: [e for e in spoken if e.kind in kinds]
    for name in ("name_effects", "ambience", "overheard", "ducks"):
        monkeypatch.setattr(sound, name, lambda *_: [])
    for name in ("add_sections", "add_swaps"):
        monkeypatch.setattr(sound.music, name, lambda *_: None)
    sound.run(made)
    gaps = [(e.start, e.end, e.data["what"]) for e in made.events if e.kind == "gap" and e.track == "sound"]
    assert (gaps, "sound effects" in made.absent) == (([(0, 8000, f"sound effects under {told}: short and soft ones are missed")], False) if told else ([], True))


def test_what_is_heard_in_a_place_is_named_when_the_namer_is_sure(monkeypatch):
    names = ["Music", "Cymbal", "Scary music", "Speech", "Typing", "Computer keyboard", "Pump", "Whoosh", "Chatter", "Laughter", "Giggle", "Chuckle", "Snicker"]
    monkeypatch.setattr(sound.hearing, "names", lambda: names)
    scores = np.zeros((20, len(names)))
    hear = lambda name, a, b, score: scores.__setitem__((slice(a, b), names.index(name)), score)
    hear("Typing", 2, 6, 0.8), hear("Computer keyboard", 2, 6, 0.7), hear("Pump", 9, 10, 0.45), hear("Whoosh", 12, 14, 0.9), hear("Chatter", 15, 18, 0.7)
    words = [Event("voice", "word", 15000, 20000)]
    asked = SimpleNamespace(once=lambda _: (np.arange(20), scores), of=lambda *kinds: words)
    assert list(sound.overheard(asked)) == [(3000, 7000, "Typing", 0.8), (10000, 11000, "Pump", 0.45)]  # one name for one sound, and what an effect tells is left to it
    scores[:] = 0
    hear("Laughter", 5, 7, 0.3), hear("Giggle", 5, 7, 0.3), hear("Chuckle", 5, 7, 0.3)
    assert [(name, round(sure, 2)) for *_, name, sure in sound.overheard(asked)] == [("Laughter", 0.66)]  # three that say the same


def test_a_long_sound_is_worked_through_in_stretches_that_meet(monkeypatch):
    monkeypatch.setattr(sound, "overheard", lambda _: [])
    parts = sound.stretches(7_200_123)
    assert [p.first for p in parts[1:]] == [p.last for p in parts[:-1]] and (parts[0].first, parts[-1].last) == (0, 7_200_123)
    rng = np.random.default_rng(12)
    x = 0.001 * rng.standard_normal(24 * RATE) + np.concatenate([turned_down(song(16), 9.8, 11.6), np.zeros(8 * RATE)])
    for at in (4.2, 9.9, 13.1, 18):
        x[int(at * RATE) : int(at * RATE) + len(pop())] += 0.5 * pop()
    monkeypatch.setattr(sound, "name_effects", lambda *_: None)

    def told(cuts):
        monkeypatch.setattr(sound, "stretches", lambda _: [sound.Stretch(*c) for c in cuts])
        made = SimpleNamespace(audio=both(x), mono16=np.zeros(24 * 16000), media=SimpleNamespace(duration_ms=24000), events=[], absent=[], warnings=[], once=lambda f: {} if f is sound.ahead else f(made))
        events = [Event("music", "beat", 500.0 * i, 500.0 * i, data={"down": i % 4 == 0}) for i in range(32)] + [Event("music", "music", 0, 16000)]
        made.of = lambda *kinds: [e for e in events if e.kind in kinds]
        monkeypatch.setattr(sound, "ambience", lambda *_: [])
        sound.run(made)
        return [(e.kind, round(e.start, -1)) for e in sorted(made.events, key=lambda e: e.start) if e.kind in ("effect", "duck")]

    whole = told([(0, 24000, 0, 24000)])
    assert [kind for kind, _ in whole] == ["effect", "duck", "effect", "effect", "effect"]
    assert told([(0, 16000, 0, 10000), (4000, 24000, 10000, 24000)]) == whole


def test_a_sound_used_again_has_one_number(monkeypatch):
    rng = np.random.default_rng(9)
    x, one, bell = 0.001 * rng.standard_normal(20 * RATE), whoosh(rng), np.exp(-np.arange(RATE) / 9000) * np.sin(np.arange(RATE) * 0.15)
    for at, sound_, level in ((1, one, 0.4), (4, bell, 0.3), (7, one, 0.1), (10, bell, 0.2), (13, one, 0.3), (16, pop(), 0.4)):
        x[at * RATE : at * RATE + len(sound_)] += level * sound_
    found = effects(x)
    sound.used_again(found)
    assert [f.get("same") for f in found] == [1, 2, 1, 2, 1, None]


def test_a_track_that_starts_and_stops_hard_has_no_effects():
    tone = np.zeros(5 * RATE)
    tone[: 4 * RATE] = 0.2 * np.sin(2 * np.pi * 440 * np.arange(4 * RATE) / RATE)
    assert effects(tone) == []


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


def test_a_whoosh_and_a_bell_right_at_the_end_are_told_apart():
    rng, t = np.random.default_rng(0), np.arange(RATE) / RATE
    for left in (60, 100, 160):  # ms from its start to the end of the sound
        k = RATE - left * 48
        air, bell = rng.normal(0, 1e-4, RATE), rng.normal(0, 1e-4, RATE)
        air[k:] += 0.2 * hearing.filtered(rng.normal(0, 1, RATE - k), hearing.butterworth(600, 6000, 2)) * np.hanning(RATE - k)
        bell[k:] += sum(0.1 * np.sin(2 * np.pi * f * t[: RATE - k]) for f in (880, 2217, 3951)) * np.exp(-8 * t[: RATE - k])
        assert sound.pitched(air, 1000 - left, 1000) < 0.35 and sound.pitched(bell, 1000 - left, 1000) > 0.8, left
