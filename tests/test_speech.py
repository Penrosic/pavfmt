from types import SimpleNamespace

import numpy as np
import pytest

from pavfmt import languages, prosody, speech, voices
from pavfmt.speech import Word

RATE = 16000


def words(*rows):
    return [Word(text, start, end, prob) for text, start, end, prob in rows]


def test_lines_follow_punctuation_speakers_and_silence():
    line = words(("Dr.", 0, 0.2, 1), ("Lee", 0.2, 0.5, 1), ("left.", 0.5, 0.9, 1), ("Then", 1.0, 1.2, 1), ("quiet", 2.4, 2.8, 1), ("Yes", 2.9, 3.1, 1))
    line[-1].speaker = 1
    assert [" ".join(w.text for w in s) for s in speech.sentences(line)] == ["Dr. Lee left.", "Then", "quiet", "Yes"]


def test_words_without_a_voice_are_dropped_or_doubted():
    chance = np.ones(200)
    chance[31:] = 0.05  # the voice stops at about 1 s
    heard = words(("really", 0.2, 0.6, 0.9), ("um,", 0.6, 0.8, 0.9), *[("quick,", 1.2 + i / 4, 1.4 + i / 4, 0.9) for i in range(6)])
    kept = speech.backed(heard, chance)
    assert [w.text for w in kept] == ["really", "um,"] and kept[1].data == {"filler": True}
    lone = speech.backed(words(("yes", 0.2, 0.6, 0.9), ("maybe", 3, 3.3, 0.8)), chance)
    assert [w.data for w in lone] == [{}, {"doubt": True}]


def test_real_repeats_are_kept():
    assert speech.stuck("no no no we said no".split()) == set()
    assert speech.stuck("go to go to go to go to sleep".split()) == set(range(8))
    chance = np.ones(200)
    assert len(speech.backed(words(*[("go", i / 2, i / 2 + 0.3, 0.9) for i in range(6)]), chance)) == 6


def test_long_sound_is_cut_where_nobody_speaks():
    chance = np.ones(round(100 * RATE / speech.STEP))
    for quiet in (20, 47, 71):
        chance[round(quiet * 31.25) : round((quiet + 1) * 31.25)] = 0
    parts = speech.chunks(chance, 100)
    assert [round(a) for a, _ in parts[1:]] == [20, 48, 72] and parts[0][0] == 0 and parts[-1][1] == 100
    assert speech.chunks(chance[:900], 28.8) == [(0, 28.8)]


def test_voice_like_sound_without_words_is_reported():
    chance = np.zeros(200)
    chance[10:40] = chance[100:130] = 0.9
    found = speech.unworded(words(("hello", 0.3, 1.3, 1)), chance, [])
    assert len(found) == 1 and abs(found[0][0] - 3.2) < 0.05


def test_voices_group_by_likeness_and_length():
    alike = np.array([[1, 0.86, 0.2], [0.86, 1, 0.15], [0.2, 0.15, 1]])
    same = lambda local: voices.group(voices.same_voice(alike, np.array([3.0, 3, 3]), np.zeros(3), np.array(local), np.full(3, 0.9)))
    a, b, c = same([0, 0, 1])
    assert a == b != c
    a, b, c = same([0, 0, 0])
    assert a == b != c


def test_stress_is_measured_against_the_speaker():
    t = np.arange(4 * RATE) / RATE
    said = [Word("word", i * 0.4, i * 0.4 + 0.35, 1) for i in range(9)]
    loud = (t >= 1.6) & (t < 1.95)
    pitch = np.where(loud, 260, 180) * (1 + 0.01 * np.sin(2 * np.pi * 3 * t))
    phase = 2 * np.pi * np.cumsum(pitch) / RATE
    sound = sum(np.sin(k * phase) / k for k in range(1, 9)) * np.where(loud, 0.16, 0.06)
    prosody.describe(said, prosody.Curve(sound.astype(np.float32), [(0, 4)]))
    assert [i for i, w in enumerate(said) if w.data.get("stressed")] == [4]
    assert abs(said[4].data["pitch"] - 6.4) < 0.7 and abs(said[4].data["level"] - 8.5) < 1


@pytest.mark.parametrize("word, count", [("literally", 4), ("cake", 1), ("table", 2), ("wanted", 2), ("moved", 1), ("I'm", 1), ("नमस्ते", 1)])
def test_syllables(word, count):
    assert prosody.syllables(word) == count


@pytest.mark.parametrize(
    "text, read",
    [("$900.", "nine hundred dollars"), ("2026", "twenty twenty six"), ("2005,", "two thousand five"), ("1,250", "one thousand two hundred fifty"), ("3.5%", "three point five percent"), ("B2B", None)],
)
def test_numbers_as_read(text, read):
    assert prosody.said(text) == read


def test_the_coin_is_said_after_the_million():
    line = words(("$100", 0, 0.3, 1), ("million,", 0.3, 0.6, 1), ("50", 0.7, 0.9, 1), ("each", 0.9, 1.1, 1))
    prosody.read_numbers(line)
    assert [w.data.get("said") for w in line] == ["a hundred", "million dollars", "fifty", None]


def test_words_without_times_take_them_from_the_guide():
    voice = np.arange(0, 4, 0.032)
    guide = [("हमने", 0.5, 0.8), ("फाइल", 1.0, 1.3), ("को", 1.4, 1.5), ("बनाया", 1.6, 2.0)]
    at = languages.spread(["हमने", "file", "को", "बनाया।"], guide, voice)
    assert [round(a, 2) for a, *_ in at][::2] == [0.5, 1.4] and 0.6 < at[1][0] < 1.4 and at[1][2] > at[0][2]
    assert all(a < b for a, b, _ in at)


def test_words_without_a_guide_fill_the_voiced_time():
    voice = np.concatenate([np.arange(1, 2, 0.032), np.arange(5, 6, 0.032)])
    at = languages.spread(["один", "двое", "трое", "пять"], [], voice)
    assert at[0][0] == 1 and at[1][0] < 2 and at[2][0] >= 5 and at[-1][1] <= 6


def test_chinese_tokens_are_words_and_keep_their_stops():
    heard = SimpleNamespace(tokens=["今天", "很", "好", "。", "走"], timestamps=[0, 0.4, 0.6, 0.6, 1], end_timestamps=[0.4, 0.6, 0.9, 0.9, 1.3], logprobs=[0.0] * 5)
    assert [w.text for w in speech.timed(heard, 0, 2, "zh")] == ["今天", "很", "好。", "走"]
    heard.tokens = [" Good", " mor", "ning", "."," Go"]
    assert [w.text for w in speech.timed(heard, 0, 2, "en")] == ["Good", "morning.", "Go"]


def test_hum_and_octave_slips_are_not_the_voice():
    curve = prosody.Curve(np.zeros(4 * RATE, np.float32), [])
    curve.pitch[:] = 65  # an engine runs all the time
    curve.pitch[60:120], curve.pitch[80:90] = 200, 100
    curve.clear[60:120] = True
    said = [Word("one", 0.96, 1.4, 1), Word("two", 1.4, 1.9, 1)]
    curve.keep(said)
    assert set(curve.pitches(0, 4)) == {200}
    assert not curve.sure(0, 4)


def test_only_sure_plain_english_skips_the_language_check():
    heard = lambda text, sure: SimpleNamespace(text=text, logprobs=[sure])
    assert languages.plainly_english(heard("The new camera is in the box that you gave me.", -0.01))
    assert not languages.plainly_english(heard("If you have a file document, important mark here.", -0.4))
    assert not languages.plainly_english(heard("Agla page memory size hai, yaha virtual machine ke liye", -0.05))
    assert not languages.plainly_english(heard("Yes, of course.", -0.01))


def test_sound_too_short_to_judge_is_said_to_be():
    job = SimpleNamespace(media=SimpleNamespace(has_audio=True), mono16=np.zeros(4800, np.float32), absent=[], events=[], warnings=[])
    speech.run(job)
    assert job.absent == ["Voice: 0.3 s of sound is too short to tell."] and not job.events


def test_long_stretches_without_a_voice_are_not_read():
    chance = np.zeros(round(60 * RATE / speech.STEP))
    for a, b in ((300, 400), (460, 500), (1500, 1600)):  # 9.6 to 12.8, 14.7 to 16 and 48 to 51.2 s
        chance[a:b] = 1
    sound = np.repeat(np.arange(len(chance), dtype=np.float32), speech.STEP)
    talk = speech.Talk(sound, chance)
    assert len(talk.sound) == (16 + 200 + 32 + 100 + 16) * speech.STEP and len(talk.parts) == 1
    for at in (1, 5, 8.5, 11):  # each step of this sound holds its own number
        assert talk.sound[int(at * RATE)] == int(talk.when(at) * RATE / speech.STEP)
    assert [(round(a, 2), round(b, 2)) for a, b in talk.spans(*talk.parts[0])] == [(9.09, 16.51), (47.49, 51.71)]
    assert speech.Talk(sound, np.zeros(len(chance))).parts == []
    chance[:] = 0.45  # nothing here is surely a voice
    assert speech.Talk(sound, chance).parts == []


def test_a_comma_does_not_make_a_word_doubtful():
    heard = SimpleNamespace(tokens=[" well", ",", " yes"], timestamps=[0, 0.4, 0.5], end_timestamps=[0.4, 0.4, 0.9], logprobs=[-0.01, -2.0, -0.5])
    assert [round(w.prob, 2) for w in speech.timed(heard, 0, 1, "en")] == [0.99, 0.61]
