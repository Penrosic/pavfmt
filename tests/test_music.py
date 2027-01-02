import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest

from pavfmt import hearing, models, music
from pavfmt.core import Event

RATE = 48000


def tone(notes, seconds):
    t = np.arange(int(seconds * RATE)) / RATE
    return sum(np.sin(2 * np.pi * 440 * 2 ** ((n - 69) / 12) * t) for n in notes) * np.minimum(1, t * 50) * np.exp(-t)


def song(tempo, bars, chords=((60, 64, 67), (65, 69, 72), (67, 71, 74), (60, 64, 67))):
    """Kick on every beat, noise on two and four, a chord with its bass on every bar."""
    beat, rng = 60 / tempo, np.random.default_rng(1)
    out = np.zeros(int((bars * 4 * beat + 1) * RATE))
    t = np.arange(int(0.2 * RATE)) / RATE
    kick = np.sin(2 * np.pi * np.cumsum(50 + 90 * np.exp(-t * 40)) / RATE) * np.exp(-t * 15)
    snare = rng.standard_normal(len(t)) * np.exp(-t * 25)
    for i in range(bars * 4):
        at = int(i * beat * RATE)
        out[at : at + len(t)] += 0.8 * kick + (0.4 * snare if i % 2 else 0)
        if i % 4 == 0:
            chord = chords[i // 4 % len(chords)]
            part = 0.15 * tone((*chord, chord[0] - 24), 4 * beat)
            out[at : at + len(part)] += part
    return out / np.abs(out).max(), np.arange(bars * 4) * beat


def test_beats_land_on_the_drums():
    sound, truth = song(118, 6)
    (part,) = music.track_beats(sound, [(0.0, truth[-1] + 0.4)])
    assert abs(part["tempo"] - 118) < 0.5
    times = np.array([b[0] for b in part["beats"]])
    assert np.abs(times[:, None] - truth).min(0).max() < 0.015
    assert [round(b[0] / (240 / 118)) for b in part["beats"] if b[1]] == list(range(len([b for b in part["beats"] if b[1]])))


def answers(beats, seconds, sure=5.0, half=-6.0, third=-6.0, size=4):
    """What the beat model says about these beats, raw. `half` is its answer between them, `third` how much beat three sounds like a first one."""
    out = np.full((2, int(seconds * music.FPS)), -7.0, np.float32)

    def put(row, at, value):
        place = (at + music.LATE) * music.FPS
        for i in range(max(0, round(place) - 1), min(out.shape[1], round(place) + 2)):
            out[row, i] = max(out[row, i], value - 2 * (i - place) ** 2)

    for i, at in enumerate(beats):
        put(0, at, sure)
        put(1, at, 6.0 if i % size == 0 else third if i % size == 2 else -6.0)
        if i + 1 < len(beats):
            put(0, (at + beats[i + 1]) / 2, half)
    return out


def even(tempo, start, end):
    return np.arange(start, end, 60 / tempo)


def told(parts):
    return [round(p["tempo"]) for p in parts], [[round(b[0], 1) for b in p["beats"] if b[1]] for p in parts]


def test_a_slow_song_stays_slow_when_beat_three_sounds_like_beat_one():
    (part,) = music.find_parts(answers(even(84, 0, 20), 20, third=3.0), 0, 20)
    assert told([part]) == ([84], [[round(4 * i * 60 / 84, 1) for i in range(7)]]) and part["size"] == 4


def test_loud_half_beats_are_no_beats():
    beats = even(92, 0, 20)
    (part,) = music.find_parts(answers(beats, 20, half=2.5, third=3.0), 0, 20)
    assert round(part["tempo"]) == 92 and round(part["tempo_or"]) == 184
    assert np.allclose([b[0] for b in part["beats"]], beats, atol=0.02)
    (fast,) = music.find_parts(answers(even(170, 0, 20), 20), 0, 20)
    assert round(fast["tempo"]) == 170


def test_a_stretch_without_drums_keeps_the_beat():
    beats, wrong = even(128, 0, 24), even(128, 0.234, 24)
    heard, off = answers(beats, 24), answers(wrong, 24, sure=0.8)
    heard[:, 400:650] = off[:, 400:650]
    (part,) = music.find_parts(heard, 0, 24)
    assert np.allclose([b[0] for b in part["beats"]], beats, atol=0.02)


def test_a_new_tempo_starts_where_it_starts():
    beats = np.concatenate([even(90, 0, 10.6), even(140, 10.67, 24)])
    first, then = music.find_parts(answers(beats, 24), 0, 24)
    assert told([first, then])[0] == [90, 140] and first["beats"][-1][0] < 10.5 < then["beats"][0][0] < 10.8


def test_music_cut_off_the_beat_is_two_runs_of_one_tempo():
    first, then = music.find_parts(answers(np.concatenate([even(122, 0, 10.6), even(122, 10.7, 21)]), 21), 0, 21)
    assert told([first, then])[0] == [122, 122] and abs(then["beats"][0][0] - 10.7) < 0.02


def test_a_change_of_tempo_lies_where_the_drums_make_it(monkeypatch):
    old, new, t = np.arange(0, 9.5, 0.6), np.arange(9.6, 19.8, 0.45), np.arange(int(0.1 * RATE)) / RATE
    sound = np.zeros(20 * RATE)
    for at in (*old, *new):
        pitch = 60 if at < 9.5 else 180  # and another song begins
        sound[int(at * RATE) : int(at * RATE) + len(t)] += np.sin(2 * np.pi * pitch * t) * np.exp(-t * 30)
    heard = np.maximum(answers(old[old < 7.5], 20), answers(np.arange(9.6 - 4 * 0.45, 20, 0.45), 20))  # the model listens ahead
    monkeypatch.setattr(music, "beat_logits", lambda mono: heard)
    before, after = music.track_beats(sound.astype(np.float32), [(0.0, 20.0)])
    assert abs(after["beats"][0][0] - 9.6) < 0.03 and after["beats"][0][1] and abs(before["beats"][-1][0] - 9.0) < 0.03
    assert np.allclose(np.diff([b[0] for b in before["beats"]]), 0.6, atol=0.01)


def test_a_drifting_band_is_one_run():
    beats, at = [], 0.0
    while at < 28:
        beats.append(at)
        at += 60 / (104 * (1 + 0.04 * np.sin(2 * np.pi * at / 11)))
    (part,) = music.find_parts(answers(beats, 28), 0, 28)
    assert not part["steady"] and abs(part["tempo"] - 104) < 1.5
    assert part["range"][0] < 102 and part["range"][1] > 106
    assert np.allclose([b[0] for b in part["beats"]], beats, atol=0.02)


def test_three_beats_a_bar():
    (waltz,) = music.find_parts(answers(even(96, 0, 20), 20, size=3), 0, 20)
    (jig,) = music.find_parts(answers(even(168, 0, 20), 20, size=3), 0, 20)
    (five,) = music.find_parts(answers(even(110, 0, 20), 20, size=5), 0, 20)
    assert (waltz["size"], "tempo_or" in waltz) == (3, False) and (jig["size"], round(jig["tempo_or"])) == (3, 56)
    assert five["bars_unsure"] and not waltz["bars_unsure"]


def test_beats_are_set_on_the_drums():
    sound, truth = song(118, 6)
    assert abs(music.late_by(sound, list(truth + 0.012)) + 0.012) < 0.003
    assert music.late_by(np.sin(np.arange(12 * RATE) / 50), list(truth)) is None


def test_many_beats_are_set_on_the_drums_in_little_memory(monkeypatch):
    rng, beats = np.random.default_rng(4), (np.arange(300) * 0.11 + 0.2).tolist()
    sound = rng.normal(0, 0.01, 34 * RATE).astype(np.float32)
    for at in beats:
        k = int((at + rng.normal(0.012, 0.002)) * RATE)
        sound[k : k + 1500] += rng.normal(0, 0.3, 1500).astype(np.float32) * np.exp(-np.arange(1500) / 300, dtype=np.float32)
    tracemalloc.start()
    late = music.late_by(sound, beats)
    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert abs(late - 0.012) < 0.004 and most < 60e6, (late, most)
    monkeypatch.setattr(music, "AT_ONCE", 1000)
    assert music.late_by(sound, beats) == late


def test_a_faint_half_beat_makes_no_fast_song():
    rng, beats = np.random.default_rng(2), even(84, 0, 22)
    heard = answers(beats, 22)
    heard[0] = np.maximum(heard[0], answers(beats[:-1] + 30 / 84, 22, sure=0.2)[0] + rng.normal(0, 0.3, heard.shape[1]))
    (part,) = music.find_parts(heard, 0, 22)
    assert round(part["tempo"]) == 84


def test_no_beat_in_what_the_model_is_not_sure_of():
    assert not music.find_parts(np.full((2, 1000), -6.0, np.float32), 0, 20)


def test_a_second_song_is_heard_alone(monkeypatch):
    first, second = even(124, 0, 11), even(88, 11, 24)
    both = answers(np.concatenate([first, second]), 24)
    both[0, 560:] = np.maximum(both[0, 560:] - 5.4, answers(even(131, 0, 24), 24, sure=0.3)[0, 560:])
    asked = []

    def model(mono):
        asked.append(len(mono) / RATE)
        start = 24 - asked[-1]
        return both.copy() if start == 0 else answers(second[second > start] - start, asked[-1])

    monkeypatch.setattr(music, "beat_logits", model)
    parts = music.track_beats(np.zeros(24 * RATE, np.float32), [(0.0, 24.0)])
    assert len(asked) == 2 and told(parts)[0] == [124, 88] and 10.5 < parts[1]["beats"][0][0] < 12.5
    assert parts[1]["beats"][0][2] > parts[0]["beats"][-1][2] - 1


def test_a_song_that_comes_back_is_known_again():
    rng, beat = np.random.default_rng(4), 50  # rows of 10 ms
    one, other = (np.repeat(10 ** rng.uniform(-6, -2, (32, 40)), beat // 2, 0) for _ in range(2))  # 16 beats each
    power = np.concatenate([one, other, one[4 * beat :]]) * 10 ** rng.normal(0, 0.1, (44 * beat, 40))
    beats = [np.arange(a, b) * beat / 100 for a, b in ((0, 16), (16, 32), (32, 44))]
    prints = [music.beat_prints(power, b) for b in beats]
    assert music.same_song(prints[0], prints[2]) and not music.same_song(prints[0], prints[1]) and not music.same_song(prints[1], prints[2])


def test_key_is_named_with_its_relative():
    sound, _ = song(120, 4)
    found = music.find_key(*music.chroma(sound))
    assert {found["key"], found["or_key"]} == {"C major", "A minor"}


def test_key_of_a_song_that_starts_away_from_home():
    chords = {"home": (49, 52, 56), "fifth": (44, 51, 54, 60), "third": (52, 56, 59), "seventh": (47, 51, 54)}
    played = np.concatenate([tone([*chords[c], chords[c][0] - 12], 2) for c in "fifth seventh third seventh home fifth home fifth home seventh third seventh".split()])
    assert music.find_key(*music.chroma(played))["key"] == "C# minor"


def loop_job(*known, more=0.0):
    """Four chords three times over drums, a bar of two seconds each, and the events already known. `more` is louder drums from 16 s on."""
    sound, beats = song(120, 12)
    sound[16 * RATE :] *= 1 + more
    events = [Event("music", "music", 0, 24000), *(Event("music", "beat", 1000 * t, 1000 * t, data={"down": i % 4 == 0}) for i, t in enumerate(beats)), *known]
    job = SimpleNamespace(audio=np.stack([sound, sound], 1).astype(np.float32), events=events, of=lambda *kinds: [e for e in events if e.kind in kinds])
    job.once = lambda work: np.zeros(len(sound), np.float32)  # nobody speaks
    return job


def test_bars_that_can_take_each_others_place():
    def told(*known, **more):
        job = loop_job(*known, **more)
        music.add_swaps(job)
        return job.events[0].data.get("swaps", [])

    assert [[round(t / 1000) for t in group] for group in told()] == [[0, 6, 8, 14, 16, 22], [2, 10, 18], [4, 12, 20]]  # the first chord is the last one too
    assert [round(t / 1000) for t in told(Event("voice", "word", 9800, 10300))[1]] == [4, 12, 20]  # no cut through a word
    assert all(max(group) < 15900 or min(group) > 15900 for group in told(more=0.5))  # a step in level would be heard
    assert told(*(Event("sound", "effect", 2000 * i - 50, 2000 * i + 100) for i in range(12))) == []


def test_a_cut_between_bars_that_can_be_swapped_is_not_heard():
    job = loop_job()
    music.add_swaps(job)
    a, b = (int(t * RATE / 1000) for t in job.events[0].data["swaps"][1][:2])
    sound = job.audio[:, 0]
    assert np.abs(sound[b : b + RATE] - sound[a : a + RATE]).mean() < 0.1 * np.abs(sound[a : a + RATE]).mean() + 0.05


def test_silence_has_no_beats():
    job = SimpleNamespace(audio=np.zeros((RATE * 5, 2), np.float32), mono16=np.zeros(80000, np.float32), events=[], absent=[], of=lambda *k: [])
    job.once = lambda work: work(job)
    music.run(job)
    assert not job.events and "music" in job.absent[0]


@pytest.mark.parametrize("bars, drums", [(6, True), (4, True), (6, False)])
def test_without_the_model_for_names_only_a_long_sure_beat_is_music(bars, drums):
    sound, truth = song(118, bars)
    if not drums:
        rng = np.random.default_rng(2)  # as uneven as talk
        sound = rng.normal(0, 0.1, len(sound)) * np.repeat(rng.random(len(sound) // 6000 + 1) > 0.4, 6000)[: len(sound)]

    def once(work):
        if work is hearing.over_time:
            raise models.Missing("the model could not be fetched")
        return work(job)

    job = SimpleNamespace(audio=np.stack([sound, sound], 1).astype(np.float32), mono16=sound[::3].astype(np.float32), of=lambda *_: [], once=once, events=[], absent=[], warnings=[])
    music.run(job)
    assert [(round(e.data["tempo"]), e.conf) for e in job.events if e.kind == "music"] == [(118, 0.5)] * (drums and bars == 6)
    assert job.warnings == ["Only music with a clear beat for 10 s was looked for: the model could not be fetched."]


def test_a_few_booms_are_not_music():
    t = np.arange(int(0.8 * RATE)) / RATE
    boom = np.sin(2 * np.pi * 45 * t) * np.exp(-t * 6)
    sound = np.zeros(6 * RATE)
    for at in (0.5, 2.0, 3.3, 4.9):
        sound[int(at * RATE) : int(at * RATE) + len(boom)] += boom
    beats = list(np.arange(0.5, 6, 0.45))
    assert not music.is_music(sound, beats) and not music.is_music(sound, [])
    loop, truth = song(120, 3)
    assert music.is_music(loop, list(truth))


def plays(plan, tempo=120):
    """A job with these bars of music and its spectrum: each part of the plan is (bars, what plays). Bass and pads are held, drums strike on every beat."""
    centres = hearing.mel_bank(RATE, 1024, 64, 40, 16000)[1]
    where = {"bass": centres < 130, "pad": (centres > 200) & (centres < 1000), "lead": (centres > 1000) & (centres < 3000), "drums": centres > 3000}
    beat = 12000 // tempo  # rows of 5 ms
    power = np.full((sum(bars for bars, _ in plan) * 4 * beat, 64), 1e-9)
    at = 0
    for bars, parts in plan:
        for i in range(at, at + bars * 4 * beat, beat):
            for part in parts.split():
                power[i : i + (beat // 2 if part == "drums" else beat), where[part]] = {"bass": 1e-3, "lead": 3e-5}.get(part, 1e-4)
        at += bars * 4 * beat
    beats = [Event("music", "beat", 5.0 * i, 5.0 * i, data={"down": i % (4 * beat) == 0}) for i in range(0, at, beat)]
    events = [Event("music", "music", 0, 5 * at), *beats]
    return SimpleNamespace(events=events, absent=[], media=SimpleNamespace(duration_ms=5.0 * len(power)), of=lambda *kinds: [e for e in events if e.kind in kinds]), power, centres


def sections(job, power, centres, *known):
    job.events += [Event("sound", kind, a, b) for kind, a, b in known]
    music.add_sections(job, power, np.zeros_like(power), centres)
    return [(e.data.get("label"), round(e.start / 1000, 2)) for e in job.of("section")]


def test_sections_start_where_the_instruments_change():
    song = plays([(2, "pad"), (6, "bass pad drums"), (2, "pad"), (4, "bass pad drums"), (1, "pad")])
    assert sections(*song) == [("intro", 0.0), ("steady", 4.0), ("break", 16.0), ("drop", 20.0), ("outro", 28.0)]


def test_what_lies_over_the_music_starts_no_section():
    job, power, centres = plays([(8, "bass pad drums")])
    power[900:1200, 20:] += 1e-3  # an effect of 1.5 s over the bar line
    power[2400:] *= np.geomspace(1, 1e-5, 800)[:, None]  # the last two bars fade out
    assert sections(job, power, centres, ("fade_out", 12000.0, 16000.0)) == [("steady", 0.0)]


def test_known_effects_and_a_wrong_dip_hide_no_section():
    job, power, centres = plays([(4, "bass pad drums"), (4, "pad drums"), (4, "bass pad drums")])
    effects = [("effect", float(t), t + 1300.0) for t in range(300, 23000, 2000)]  # over most of every bar
    for _, a, b in effects:
        power[int(a / 5) : int(b / 5), 10:] += 1e-2
    power[1600:3200] *= 10  # the part without bass was taken for a dip and lifted
    assert [at for _, at in sections(job, power, centres, ("duck", 8000.0, 16000.0), *effects)] == [0.0, 8.0, 16.0]


def test_a_build_rises_and_two_breaks_in_a_row_are_one():
    job, power, centres = plays([(4, "bass pad drums"), (4, "pad lead"), (4, "bass pad drums"), (3, "pad"), (3, "pad lead"), (4, "bass pad drums")])
    power[1600:3200, centres > 1000] *= np.geomspace(0.1, 3, 1600)[:, None]
    assert sections(job, power, centres) == [("steady", 0.0), ("build", 8.0), ("drop", 16.0), ("break", 24.0), ("drop", 36.0)]


def test_music_that_is_out_for_a_moment_stops_and_starts_no_section():
    job, power, centres = plays([(8, "bass pad drums")])
    power[1000:1120] = 1e-9  # 0.6 s
    voice = np.zeros_like(power)
    voice[900:1300, 20:30] = power[900:1300, 20:30] = 1e-3  # a word that was not taken out whole
    music.add_sections(job, power, voice, centres)
    assert [(e.kind, round(e.start, -2), round(e.end, -2)) for e in job.events if e.kind in ("section", "stop")] == [("section", 0, 16000), ("stop", 5000, 5600)]


def test_music_without_any_bass_is_only_louder_or_quieter():
    job, power, centres = plays([(4, "pad"), (4, "pad drums"), (4, "pad")])
    power[1600:3200] *= 3
    power[3200:] *= 2
    assert sections(job, power, centres) == [(None, 0.0), ("louder", 8.0), ("quieter", 16.0)]


def test_a_tone_after_the_music_does_not_hide_it(monkeypatch):
    t = np.arange(17 * RATE) / RATE
    sound = np.where(t < 8, 0.1, np.where((t > 14) & (t < 15), 0.1, 1e-4)) * np.sin(2 * np.pi * 220 * t)
    job = SimpleNamespace(audio=np.stack([sound, sound], 1).astype(np.float32), mono16=np.zeros(16000, np.float32), events=[], absent=[], of=lambda *k: [])
    job.once = lambda work: work(job)
    monkeypatch.setattr(music, "music_spans", lambda mono: ([(0.0, 17.0)], np.zeros(527)))
    monkeypatch.setattr(music, "beat_logits", lambda mono: answers(even(120, 0, 8), 17))
    monkeypatch.setattr(hearing, "names", lambda: [])
    music.run(job)
    (found,) = [e for e in job.events if e.kind == "music"]
    assert found.data["tempo"] == 120 and 7000 < found.end < 8500


def plucked(times, seconds=40):
    """Soft notes over a pad, without drums."""
    rng, t = np.random.default_rng(5), np.arange(int(0.6 * RATE)) / RATE
    sound = 0.02 * np.sin(2 * np.pi * 220 * np.arange(seconds * RATE) / RATE) + rng.normal(0, 1e-4, seconds * RATE)
    for at in times:
        f = 220 * 2 ** (rng.choice([0, 3, 5, 7, 10, 12]) / 12)
        note = 0.1 * np.exp(-6 * t) * (1 - t / 0.6) * sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3, 4))
        at = int(at * RATE)
        sound[at : at + len(note)] += note[: len(sound) - at]
    return sound.astype(np.float32)


@pytest.mark.parametrize(("under", "back", "end"), [(0.0, 9, 5.0), (0.15, 9, 9.0), (0.0, 7, 9.0)], ids=["it stops", "it makes way", "it comes back"])
def test_music_that_breaks_off_under_a_voice_ends_there(monkeypatch, under, back, end):
    rng, t = np.random.default_rng(2), np.arange(9 * RATE) / RATE
    chord = 0.1 * sum(np.sin(2 * np.pi * f * t) for f in (110, 220, 277, 330)) * np.where((t < 5) | (t > back), 1, under)
    voice = np.where(t > 4.9, 0.3, 0) * np.sin(2 * np.pi * 150 * t) * (1 + np.sin(2 * np.pi * 4 * t)) + np.where(t > 4.9, rng.normal(0, 0.02, len(t)), 0)
    words = [Event("voice", "word", a, a + 290) for a in range(4900, 8900, 300)]
    both = (chord + voice + rng.normal(0, 1e-5, len(t))).astype(np.float32)
    job = SimpleNamespace(audio=np.stack([both, both], 1), mono16=np.zeros(16000, np.float32), events=[], absent=[], of=lambda *kinds: words if "word" in kinds else [])
    job.once = lambda work: work(job)
    monkeypatch.setattr(music, "music_spans", lambda job: ([(0.0, 9.0)], np.zeros(527)))
    monkeypatch.setattr(music, "beat_logits", lambda mono: answers(even(120, 0, 9), 9))  # it goes on counting after the last beat
    monkeypatch.setattr(hearing, "voice_alone", lambda sound, words: 0.99 * voice.astype(np.float32))
    monkeypatch.setattr(hearing, "names", lambda: [])
    music.run(job)
    (found,) = [e for e in job.events if e.kind == "music"]
    assert abs(found.end / 1000 - end) < 0.1
    assert max(e.start for e in job.events if e.kind == "beat") <= found.end


def extent(*known, talk=(0, 30)):
    """What is left of music from 0 to 30 s when these other things are known and somebody talks all through `talk`."""
    events = [Event("music", "music", 0, 30000, data={}), *(Event("music", "beat", t, t) for t in range(0, 30000, 500)), Event("music", "section", 0, 12000), Event("music", "section", 12000, 30000)]
    events += [Event("voice", "word", t, t + 400) for t in range(1000 * talk[0], 1000 * talk[1], 500)] + [Event("sound" if kind == "duck" else "music", kind, 1000 * a, 1000 * b) for kind, a, b in known]
    job = SimpleNamespace(events=events, of=lambda *kinds: sorted((e for e in job.events if e.kind in kinds), key=lambda e: e.start))
    music.only_what_is_heard(job)
    (found,) = job.of("music")
    beats, gaps = [e.start for e in job.of("beat")], [(e.start / 1000, e.end / 1000) for e in job.of("gap")]
    assert min(beats) >= found.start and max(beats) <= found.end and job.of("section")[-1].end <= found.end
    return found.start / 1000, found.end / 1000, gaps


def test_music_ends_where_it_is_heard_last_and_not_where_only_somebody_talks():
    gone = [("bass_out", 14, 21), ("bass_out", 21.2, 25), ("bass_out", 25.3, 29)]
    assert extent(*gone) == (0, 14, [(14, 30)])
    assert extent(*gone, talk=(0, 14)) == (0, 30, [])  # nobody talks over it: it is heard to go on without its bass
    assert extent(gone[0], ("bass_out", 27, 29)) == (0, 30, [])  # the bass is back in between
    assert extent(("duck", 0.1, 4.2)) == (0, 30, [])


def test_notes_on_one_grid_are_a_pulse_without_drums():
    talk = [(a, a + 2.5) for a in np.arange(1, 38, 4)]  # only heard in the pauses
    grid = 0.2 + 0.4 * np.arange(99)
    gap, first = music.pulse(plucked(grid), talk, 0.0, 40.0)
    assert abs(gap - 0.4) < 0.001 and abs((first - 0.2 + 0.2) % 0.4 - 0.2) < 0.02
    free = np.cumsum(np.random.default_rng(1).uniform(0.25, 0.6, 90))
    assert music.pulse(plucked(free[free < 39]), talk, 0.0, 40.0) is None
    assert music.pulse(plucked([]), [], 0.0, 40.0) is None and music.pulse(plucked(grid), [(0.0, 40.0)], 0.0, 40.0) is None


def test_a_pulse_without_drums_is_told_as_a_maybe(monkeypatch):
    sound = plucked(0.2 + 0.4 * np.arange(99))
    job = SimpleNamespace(audio=np.stack([sound, sound], 1), mono16=np.zeros(16000, np.float32), events=[], absent=[], media=SimpleNamespace(offset=0), of=lambda *k: [])
    job.once = lambda work: work(job)
    monkeypatch.setattr(music, "music_spans", lambda job: ([(0.0, 40.0)], np.zeros(527)))
    monkeypatch.setattr(music, "beat_logits", lambda mono: np.full((2, 2000), -5.0, np.float32))
    monkeypatch.setattr(hearing, "names", lambda: [])
    music.run(job)
    (found,) = job.events  # no beats: nobody knows on which of the notes they lie
    assert found.conf < 0.6 and abs(found.data["tempo"] - 150) < 0.3
    assert job.absent[0].startswith("the beats of the music from 0 to 40 s: no drums, only notes on an even grid of 0.400 s, one at ")


def test_faint_likeness_to_music_is_no_music(monkeypatch):
    score = np.zeros((38, 1))
    score[10:22] = 0.35  # a busy street now and then sounds a little like it
    monkeypatch.setattr(hearing, "names", lambda: ["Music"])
    monkeypatch.setattr(hearing, "name_sounds", lambda clips: score)
    street = lambda: SimpleNamespace(mono16=np.zeros(40 * 16000, np.float32), once=lambda make: make(street()))
    assert music.music_spans(street())[0] == []
    score[14] = 0.6
    assert music.music_spans(street())[0] == [(10.0, 24.0)]


def test_music_with_a_beat_is_not_told_to_have_no_hits():
    power = np.full((1000, 40), 1e-3)
    centres = hearing.mel_bank(RATE, 2048, 40, 40, 16000)[1]
    heard = np.ones(1000, bool)
    assert "no clear hits" in music.describe(power, centres, False, heard) and "hits" not in music.describe(power, centres, True, heard)


def test_the_voice_is_not_the_bass_of_the_music():
    centres = hearing.mel_bank(RATE, 2048, 40, 40, 16000)[1]
    power = np.where(centres > 300, 1e-3, 1e-7) * np.ones((1000, 1))  # soft and without bass
    power[::30] *= 30  # three notes a second
    heard = np.arange(1000) % 500 > 250
    power[~heard] += np.where((centres > 80) & (centres < 130), 1.0, 1e-5) * (np.arange(1000)[~heard, None] % 10 < 5)  # a deep voice, ten syllables a second
    assert music.describe(power, centres, True, heard).startswith("3 hits a second, light bass")
    assert music.describe(power, centres, True, heard & (np.arange(1000) < 400)) is None  # too little is heard of it alone


def test_music_that_fades_ends_where_its_fade_ends():
    song = np.full((3000, 40), 1e-2)
    song[2700:] *= np.linspace(1, 0, 300)[:, None] ** 2  # three seconds down to nothing, as an editor draws it
    assert music.trim((0.0, 30.0), song)[1] == 30
    chime = np.concatenate([song, np.full((100, 40), 1e-12), np.full((200, 40), 1e-3)])
    assert 29.7 < music.trim((0.0, 33.0), chime)[1] <= 30


def test_music_ends_where_it_sinks_into_what_is_left():
    rng, rows = np.random.default_rng(3), 3600  # of 10 ms
    street = 10 ** rng.normal(-5, 0.3, (rows, 40))
    song = np.zeros((rows, 40))
    song[800:3000] = 1e-2
    song[2700:3000] *= np.geomspace(1, 1e-6, 300)[:, None]  # fades into the street noise
    low, high = music.trim((5.0, 32.0), street + song)
    assert abs(low - 8) < 0.3 and 27.8 < high < 29.2
    words = np.zeros((rows, 40))
    words[3000:3600, 5:25] = np.where(np.arange(600) % 60 < 40, 1e-2, 0)[:, None]  # talk goes on after it
    assert abs(music.trim((5.0, 32.0), street + song + words)[1] - high) < 0.7
    assert music.trim((5.0, 32.0), street) == (5.0, 32.0)
    alone = song + 1e-12
    alone[3000:3100], alone[3100:3200, 20] = 1e-12, 1e-2  # silence, then a chime
    assert 28 < music.trim((5.0, 32.0), alone)[1] <= 30
    song[300:800] = 1e-4  # quiet strokes lead into it
    assert abs(music.trim((6.0, 32.0), street + song)[0] - 8) < 0.3


def film(levels):
    """Music that never repeats: every bar other bands, at the level in dB given for each beat of half a second."""
    job, power, centres = plays([(len(levels) // 4, "pad")])
    for i, level in enumerate(levels):
        others = np.random.default_rng(i // 4).permutation(np.arange(58) < 16)
        power[100 * i : 100 * i + 100] = 10 ** (level / 10) * np.append(np.full(6, 0.5), others) + 1e-9
    return job, power, centres


def test_music_without_a_pattern_only_gets_louder_or_quieter():
    job, power, centres = film([-50] * 16 + [-30] * 14 + [-52] * 18)
    power[1500:1600] *= 100  # the hit comes half a second before the bar line
    assert sections(job, power, centres) == [("quiet", 0.0), ("louder", 7.5), ("quieter", 15.0)]
    assert [e.data["level"] < -15 for e in job.events if e.kind == "section"] == [True, False, True]
    under = [("effect", 2000.0 * bar, 2000.0 * bar + 2000) for bar in (2, 5, 9)]  # bars that no one can hear are not like the others
    assert [label for label, _ in sections(*film([-50] * 16 + [-30] * 14 + [-52] * 18), *under)] == ["quiet", "louder", "quieter"]
    assert sections(*film(list(np.linspace(-45, -30, 12)) + [-31] * 24))[0] == ("swells", 0.0)


def test_a_swell_is_told_once_and_what_follows_is_held_against_its_end():
    labels = [label for label, _ in sections(*film(list(np.linspace(-46, -30, 12)) + [-37] * 24))]  # louder than the swell was in its middle
    assert labels[0] == "swells" and "louder" not in labels
    assert [label for label, _ in sections(*film(list(np.linspace(-46, -30, 12)) + [-50] * 24))] == ["swells", "quieter"]


def test_music_that_breaks_off_under_a_word_is_no_dip():
    talk = [("word", 1000.0 * t, 1000.0 * t + 900) for t in range(8, 14)]
    dip = film([-30] * 16 + [-45] * 12 + [-30] * 20)  # makes way for the voice
    stop = film([-30] * 16 + [-75] * 12 + [-30] * 20)
    assert sections(*dip, *talk) == [] and ("quieter", 8.0) in sections(*stop, *talk)


def test_a_bar_nobody_can_hear_is_not_like_the_others():
    apart = np.full((12, 12), 0.8)
    apart[[2, 5, 9]] = apart[:, [2, 5, 9]] = np.nan  # under effects from end to end
    assert music.repeats(apart) == 0
    apart[6:, 6:] = np.where(np.isnan(apart[6:, 6:]), np.nan, 0.1)
    assert 0.4 < music.repeats(apart) < 0.7
    assert music.repeats(np.full((4, 4), np.nan)) == 0


def test_even_music_without_a_pattern_has_no_parts():
    job, power, centres = film([-40] * 40)
    assert sections(job, power, centres) == [] and "changes of section in the music" in job.absent


def test_parts_of_the_music_not_found_under_much_talk_are_a_gap_and_not_a_fact():
    job, power, centres = film([-40] * 40)
    assert sections(job, power, centres, *[("word", 1000.0 * t, 1000.0 * t + 500) for t in range(20)]) == []
    ((gap,), length) = job.of("gap"), job.media.duration_ms
    assert job.absent == [] and (gap.track, gap.start, gap.end) == ("music", 0, length) and "none found" in gap.data["what"]


def test_a_part_that_is_no_louder_is_no_drop():
    song = plays([(4, "bass pad drums"), (4, "pad lead"), (4, "bass pad")])
    song[1][3200:] *= 0.1
    assert "drop" not in [label for label, _ in sections(*song)]


@pytest.mark.parametrize("first, name", ((-20, "steady"), (0, "drop")))
def test_a_part_that_first_gets_quieter_is_no_drop(first, name):
    levels = np.array([-4.0] * 5 + [first] + [0.0] * 5)
    parts = music.name_sections(np.broadcast_to(levels[:, None, None], (11, 8, 4)) - 30, np.array([50, 100, 500, 2000]), [0, 5])
    assert [p["label"] for p in parts] == ["steady", name]


def test_a_border_is_told_where_the_sound_changes_and_not_where_only_the_bars_differ():
    job, power, centres = plays([(6, "bass pad drums"), (6, "bass pad drums")])
    other = np.roll(np.arange(64), 3)
    power[2400:, 20:40] = power[2400:, other][:, 20:40]  # other notes, nothing louder, quieter or brighter
    assert sections(job, power, centres) == [("steady", 0.0)]


def test_what_a_voice_leaves_behind_is_no_border():
    job, power, centres = plays([(12, "bass pad drums")])
    power[2400:, 20:45] *= 20  # somebody else speaks, and the enhancer leaves more of him
    talk = [("word", float(t), t + 480.0) for t in range(0, 24000, 500)]
    assert sections(job, power, centres, *talk) == [("steady", 0.0)]
    job, power, centres = plays([(6, "pad"), (6, "bass pad drums")])
    assert sections(job, power, centres, *[w for w in talk if abs(w[1] - 12000) > 1000])[1] == ("steady", 12.0)  # the voice pauses there


def test_a_border_that_is_hardly_heard_is_told_with_doubt():
    job, power, centres = plays([(6, "bass pad drums"), (6, "bass pad drums")])
    power[2400:] *= 2.3  # 3.6 dB
    assert sections(job, power, centres) == [("steady", 0.0), ("drop", 12.0)] and [e.conf < 0.6 for e in job.of("section")] == [False, True]


def test_where_the_bass_is_out_is_told_to_the_moment():
    job, power, centres = plays([(2, "pad"), (5, "bass pad drums"), (1, "pad"), (4, "bass pad drums")])
    sections(job, power, centres)
    assert [(e.start, e.end) for e in job.of("bass_out")] == [(0, 4000), (14000, 16000)]
    for plan in ([(6, "pad drums")], [(6, "bass pad drums")]):  # never any, never away
        job, power, centres = plays(plan)
        sections(job, power, centres)
        assert job.of("bass_out") == []


@pytest.mark.parametrize("low, told", ((1e-3, False), (1e-5, True)))
def test_nothing_is_out_where_the_voice_that_was_taken_out_was_as_loud_as_the_strokes(low, told):
    job, power, centres = plays([(2, "bass pad drums"), (1, "pad"), (3, "bass pad drums")])
    power[1900:1990] = 1e-9
    voice = np.zeros_like(power)
    voice[850:1150, centres < 160] = voice[1890:2000] = low  # a deep voice: with it goes what sounds in the same bands
    music.add_sections(job, power, voice, centres)
    assert bool(job.of("bass_out")) == told and bool([e for e in job.of("stop") if e.start > 9000]) == told


def test_music_that_sinks_away_and_strikes_again_is_out_for_that_moment():
    _, power, _ = plays([(4, "bass pad drums")])
    power[700:860] *= np.geomspace(1, 1e-4, 160)[:, None]
    ((start, end),) = music.sunk(power, 0, 8)
    assert 3.8 < start < 4 and abs(end - 4.3) < 0.02
    power[860:1100] *= np.geomspace(1e-4, 1, 240)[:, None]  # it swells again: nothing strikes
    assert music.sunk(power, 0, 8) == []
    for i in range(50, 1600, 100):
        power[i : i + 50] = 1e-9  # its rhythm is made of gaps
    assert music.sunk(power, 0, 8) == []


def test_a_stop_whose_last_hit_rings_on_is_told_and_the_next_part_begins_after_it():
    job, power, centres = plays([(6, "pad drums"), (6, "bass pad lead drums")])
    power[2400:2640] = power[2300:2540] * np.geomspace(0.05, 0.0007, 240)[:, None] + 1e-9  # 1.2 s
    told = sections(job, power, centres)
    (stop,) = job.of("stop")
    assert abs(stop.start - 12000) < 300 and abs(stop.end - 13200) < 300 and abs(told[1][1] - stop.end / 1000) < 0.02


def test_a_song_that_opens_without_its_bass_for_less_than_a_bar():
    job, power, centres = plays([(12, "bass pad drums")])
    power[:140, centres < 130] = 1e-9
    assert sections(job, power, centres) == [("intro", 0.0), ("steady", 0.7)]
    first = job.of("section")[0].data
    assert not first["bass"] and first["level"] <= 0
    job, power, centres = plays([(12, "bass pad drums")])
    power[:140, centres < 130] = 1e-9
    assert sections(job, power, centres, ("effect", 690, 900)) == [("steady", 0.0)]  # the boom of an effect is not the bass


@pytest.mark.filterwarnings("error")
def test_bars_that_lie_wholly_under_effects_raise_no_warning():
    assert [label for label, _ in sections(*plays([(4, "pad"), (8, "bass pad drums")]), ("effect", 7900, 12100), ("effect", 15900, 18100))][0] == "intro"


def test_a_slow_drift_is_no_border_and_not_steady():
    job, power, centres = plays([(16, "bass pad drums")])
    assert sections(job, power * np.geomspace(1, 0.02, len(power))[:, None], centres) == [("fades", 0.0)]
    job, power, centres = plays([(16, "bass pad drums")])
    assert sections(job, power * np.geomspace(1, 0.4, len(power))[:, None], centres) == [("steady", 0.0)]


@pytest.mark.parametrize("click", [0, 2])
def test_a_jingle_after_silence_keeps_its_length(click):
    power = np.full((500, 40), 1e-12)
    power[:click * 5] = power[300:] = 1e-2
    start, end = music.trim((0.0, 5.0), power)
    assert start < 3.1 and end > 4.9


def test_what_the_model_rules_out_is_no_warning():
    with np.errstate(all="raise"):
        assert music.chance(np.array([-99, 0, 99], np.float32)).round(3).tolist() == [0, 0.5, 1]
