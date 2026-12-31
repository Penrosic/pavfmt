from types import SimpleNamespace

import numpy as np

from pavfmt import music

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


def test_beats_are_carried_over_a_gap():
    sure = np.zeros(500)
    sure[[20, 45, 70, 170, 195, 220, 245]] = 1
    assert set(np.diff(music.follow_beats(sure))) == {25}


def test_tempo_change_is_one_split():
    times = np.concatenate([np.arange(16) * 0.6, 16 * 0.6 + np.arange(16) * 0.45])
    parts = music.tempo_parts(np.arange(32), times)
    assert len(parts) == 2 and abs(parts[0][1] - 16) <= 1
    assert music.tempo_parts(np.arange(32), np.arange(32) * 0.5) == [(0, 32)]


def test_key_is_named_with_its_relative():
    sound, _ = song(120, 4)
    found = music.find_key(*music.chroma(sound), music.first_note(sound))
    assert (found["key"], found["or_key"]) == ("C major", "A minor")


def test_silence_has_no_beats():
    job = SimpleNamespace(audio=np.zeros((RATE * 5, 2), np.float32), mono16=np.zeros(80000, np.float32), events=[], absent=[], of=lambda *k: [])
    music.run(job)
    assert not job.events and "music" in job.absent[0]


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
